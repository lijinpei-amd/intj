"""Compiles a launcher's kernel on cache misses and returns the record C launches.

`KernelCompiler` turns a miss into a record. Triton reaches it through one
port, `triton_load`: tests replace it to count or fake compiles, and intj's own
refusals still apply to whatever it returns.
"""

from __future__ import annotations

import dataclasses
import operator
import sys
import threading
import weakref
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _imports
from . import backend as backends
from . import compile_options
from .annotation import CanonicalAnnotation, Spec, canonical_value
from .compile_options import CompileOptionsPlan
from .errors import UnsupportedKernel
from .render.key import (
    BakedKernelParam,
    LauncherParamDynamicOption,
    LauncherParamVariableArgument,
)
from .scalar_types import fact_applies, is_integer

if TYPE_CHECKING:
    from .launcher import Launcher
    from .options import MakeLauncherOptions
    from .render.plan import RenderPlan

# triton ships no type information
JitFunction = Any
CompiledKernel = Any


def triton_load(
    jit_func: JitFunction,
    source: CompilerInput,
    target: Any,
    canonical_options: Any,
) -> CompiledKernel:
    """Compiles with Triton and loads the binary on the current device."""
    _imports.ensure_triton_imported()
    # through the module, so a patched `triton.compiler.compile` is the one called
    kernel = _imports.triton.compiler.compile(
        source.ast_source(jit_func),
        target=target,
        options=canonical_options.__dict__,
    )
    kernel._init_handles()
    return kernel


def _refuse_unlaunchable(kernel: CompiledKernel) -> None:
    """Refuses a compiled kernel intj cannot launch."""
    md = kernel.metadata
    if md.num_ctas != 1:
        raise UnsupportedKernel("intj: num_ctas > 1 is not supported")
    if md.launch_cooperative_grid:
        raise UnsupportedKernel("intj: launch_cooperative_grid is not supported")
    if getattr(md, "launch_pdl", False):  # nvidia only
        raise UnsupportedKernel("intj: launch_pdl is not supported")
    if getattr(md, "global_scratch_size", 0) or md.profile_scratch_size:
        raise UnsupportedKernel(
            "intj: kernels requiring scratch memory are not supported"
        )


def _split_dynamic(
    names: Sequence[str], values: Sequence[object]
) -> tuple[dict[str, object], dict[str, object]]:
    """Splits one call's dynamic values into (compile options, knob paths)."""
    pairs = list(zip(names, values))
    return (
        {n: v for n, v in pairs if not n.startswith("knobs.")},
        {n: v for n, v in pairs if n.startswith("knobs.")},
    )


def _check_live_knobs(values: Mapping[str, object]) -> None:
    """Checks that each declared knob's passed value is its live one.

    A declared knob only keys: the miss compiles under the live knobs, and
    intj never sets one.

    Raises:
        ValueError: A passed value differs from the knob's current value.
    """
    _imports.ensure_triton_imported()
    for path, passed in values.items():
        _, group, name = path.split(".")
        live = getattr(getattr(_imports.knobs, group), name)
        if passed != live:
            raise ValueError(
                f"intj: dynamic knob {path!r} passed {passed!r} but the current "
                f"value is {live!r}"
            )


def _check_device(device: int) -> None:
    # _init_handles() loads the binary on the *current* device; launching that
    # function on another device's stream is a wrong-context launch
    current = backends.current_device()
    if device != current:
        raise UnsupportedKernel(
            f"intj: launching on device {device} while device {current} is current; "
            "make the target device current before the first launch"
        )


@dataclasses.dataclass(frozen=True)
class _Identity:
    """What one compile is cached and self-checked by.

    Knobs change the binary even where they feed no option.
    """

    compiler_input: CompilerInput
    options_hash: str
    knobs: tuple[tuple[str, object], ...]


def record(kernel: CompiledKernel, nparams: int) -> tuple[int, int, int, int]:
    """Returns `kernel`'s record for C: function, block_dim, shared, nparams.

    Raises:
        RuntimeError: Triton compiled another argument count than C packed.
    """
    md = kernel.metadata
    expected = sum(1 for ty in kernel.src.signature.values() if ty != "constexpr")
    if expected != nparams:
        raise RuntimeError(
            f"intj: packed {nparams} kernel arguments but triton compiled {expected}; "
            "this is an intj bug"
        )
    return (kernel.function, md.warp_size * md.num_warps, md.shared, nparams)


class KernelCompiler:
    """Compiles `jit_func` for cache misses, once per identity and device.

    A launcher stores one in `_compile_state` (`for_build`). It holds the
    compiled kernels, their lock, the identity each key compiled, and the
    launcher's compile override.
    """

    def __init__(
        self,
        jit_func: JitFunction,
        compile_options_plan: CompileOptionsPlan | None = None,
        *,
        return_compiled: bool = False,
        variable_args: Sequence[LauncherParamVariableArgument] = (),
        dynamic_options: Sequence[LauncherParamDynamicOption] = (),
        baked_params: Sequence[BakedKernelParam] = (),
    ) -> None:
        self.jit_func = jit_func
        self.target = backends.current_target() if jit_func is not None else None
        self.backend = (
            _imports.make_backend(self.target)
            if self.target is not None
            else backends.HOST
        )
        self._compile_options = compile_options_plan or CompileOptionsPlan({}, {})
        # weak where the records own their CompiledKernel (return_compiled):
        # the cache must not keep it alive past them
        self._compiled: MutableMapping[tuple[object, ...], CompiledKernel] = (
            weakref.WeakValueDictionary() if return_compiled else {}
        )
        # Reentrant: a compile can launch this kernel again (a nested miss on
        # the same thread).
        self._lock = threading.RLock()
        self.seen: dict[bytes, object] = {}
        self.override: Callable[..., Any] | None = None
        self._variable_args = variable_args
        self._baked_params = baked_params
        self._return_compiled = return_compiled
        self._dynamic = tuple(opt.name for opt in dynamic_options)
        fed = (
            set(
                compile_options.parameter_options(
                    self.backend, (*variable_args, *baked_params)
                )
            )
            if self.target is not None
            else set()
        )
        # a dynamic option parameter's value comes with each miss's dynamic values
        self._dynamic_params = {
            opt.name: opt.kernel_param_index
            for opt in dynamic_options
            if opt.kernel_param_index is not None
        }
        self._fixed = {p.name: p.value for p in baked_params if p.name in fed}
        self._per_call = {p.name: p.call_index for p in variable_args if p.name in fed}
        # Without per-call values every record has the same options.
        self._fixed_options = (
            self._compile_options.resolve_miss(
                self.target, self.jit_func, self._fixed, {}
            )
            if self.target is not None and not (self._dynamic or self._per_call)
            else None
        )

    @classmethod
    def host(cls) -> KernelCompiler:
        """Returns a compiler that compiles nothing: a host build's."""
        return cls(None)

    @classmethod
    def for_build(cls, option: MakeLauncherOptions, b: RenderPlan) -> KernelCompiler:
        """Returns the compiler of a launcher's misses, for its checked build."""
        _, target = backends.select(option.no_gpu)
        if target is None:
            return cls.host()
        return cls(
            option.jit_func,
            b.compile_options,
            return_compiled=option.return_compiled,
            variable_args=b.variable_args,
            dynamic_options=b.dynamic_options,
            baked_params=b.baked_params,
        )

    def _compile(self, identity: _Identity, canonical: Any) -> CompiledKernel:
        """Returns the kernel for `identity` on the current device, compiled once."""
        key = (identity, backends.current_device())
        with self._lock:
            kernel = self._compiled.get(key)
            if kernel is None:
                compile_options.refuse_compile_hooks()  # set since the build
                # looked up on each compile, so a test can replace it
                fresh = triton_load(
                    self.jit_func, identity.compiler_input, self.target, canonical
                )
                _refuse_unlaunchable(fresh)
                # a nested miss may have stored one meanwhile; its record may
                # already be cached, so its kernel is the one that must stay
                kernel = self._compiled.setdefault(key, fresh)
        return kernel

    def miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        *args: Any,
        ranges: Mapping[int, bool] | None = None,
    ) -> Any:
        """Returns the record for one miss: the override's, else `compile_miss`'s.

        An override may call `compile_miss` itself.
        """
        if self.override is not None:
            return self.override(keyblob, nparams, device, *args)
        return self.compile_miss(keyblob, nparams, device, *args, ranges=ranges)

    def compile_miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        *args: Any,
        ranges: Mapping[int, bool] | None = None,
    ) -> Any:
        """Compiles or reuses the kernel for one miss and returns its record.

        `args` are the dynamic values, then the public kernel arguments.
        `ranges` are the pointer ranges the key measured; see `compiler_input`.

        Raises:
            UnsupportedKernel: `device` is not the current device.
            ValueError: A declared knob was passed other than its live value.
        """
        if self.target is None:
            return 0, 1, 0, nparams
        _check_device(device)
        dynamic = self._dynamic
        dyn_options, dyn_knobs = _split_dynamic(dynamic, args[: len(dynamic)])
        _check_live_knobs(dyn_knobs)
        args = args[len(dynamic) :]
        canonical = (
            self._fixed_options
            if self._fixed_options is not None
            else self._compile_options.resolve_miss(
                self.target,
                self.jit_func,
                {
                    **self._fixed,
                    **dyn_options,
                    **{n: args[i] for n, i in self._per_call.items()},
                },
                dyn_knobs,
            )
        )
        dynamic_params = {i: dyn_options[n] for n, i in self._dynamic_params.items()}
        source = compiler_input(
            self.jit_func,
            self._variable_args,
            args,
            self.backend,
            baked_params=self._baked_params,
            dynamic_params=dynamic_params,
            ranges=ranges,
        )
        identity = _Identity(source, canonical.hash(), tuple(sorted(dyn_knobs.items())))
        # seen is per launcher.
        if self.seen.setdefault(keyblob, identity) != identity:
            raise RuntimeError(
                "intj: one spec key maps to two annotated ASTSource inputs; this is an intj bug"
            )
        kernel = self._compile(identity, canonical)
        result = record(kernel, nparams)
        return (*result, kernel) if self._return_compiled else result


def override_compile(launcher: Launcher, fn: Callable[..., Any]) -> Callable[[], None]:
    """Overrides one launcher's misses and returns a restore function.

    For tests and benchmarks. Builds `launcher` if needed. `fn` is called as
    `fn(keyblob, nparams, device, *args)` on subsequent cache misses. Sibling
    launchers are unaffected. The original compiler remains alive so its
    cached kernels' function handles stay valid.

    Returns:
        A function taking no arguments that restores the previous override.
    """
    holder = launcher.__self__
    holder.build()
    state = holder._compile_state  # pyright: ignore[reportPrivateUsage]  # launcher internals
    previous = state.override
    state.override = fn

    def restore() -> None:
        state.override = previous

    return restore


@dataclasses.dataclass(frozen=True)
class CompilerInput:
    """The final annotated ASTSource identity, with its original Python constants.

    `attrs` holds each parameter's facts; `bare` the parameters Triton's launch
    lists in its attrs with no facts (`(i,): []`). Both enter
    `ASTSource.hash()`, so the source hashes as Triton's own does, but an empty
    entry never changes the binary: only `attrs` is compared. A Triton-typed
    integer is listed for 3 and not for 1, under one intj key.
    """

    signature: tuple[tuple[str, str], ...]
    constants: tuple[tuple[tuple[int, ...], tuple[object, ...]], ...]
    attrs: tuple[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], ...]
    values: tuple[tuple[tuple[int, ...], object], ...] = dataclasses.field(
        compare=False, hash=False, repr=False
    )
    bare: tuple[tuple[int, ...], ...] = dataclasses.field(
        default=(), compare=False, hash=False
    )

    def ast_source(self, jit_func: JitFunction) -> Any:
        """Returns the triton `ASTSource` (`GluonASTSource` for Gluon) to compile.

        Its attrs list parameters in Triton's order, empty entries included.
        """
        _imports.ensure_triton_imported()
        source_type = _imports.ASTSource
        if jit_func.is_gluon():
            # not cached with the rest: importing gluon costs ~35 ms
            from triton.experimental.gluon._runtime import GluonASTSource

            source_type = GluonASTSource
        entries = [
            *((path, [list(attr) for attr in attrs]) for path, attrs in self.attrs),
            *((path, []) for path in self.bare),
        ]
        return source_type(
            jit_func,
            dict(self.signature),
            dict(self.values),
            dict(sorted(entries, key=lambda entry: entry[0])),
        )


class _TensorRange:
    """An exact tensor as Triton sees it, but with the range intj measures.

    `ptr_range()` reads only what the C launcher reads for the same tensor:
    nothing unless the parameter's pointer-range fact is `RUNTIME` (any other
    behavior discards Triton's answer), and then the tensor's own `ptr_range()`
    under `PTR_RANGE` when it has one, else the storage size.
    Off, the tensor's `ptr_range` attribute is never looked up.
    """

    def __init__(
        self, tensor: Any, annotation: CanonicalAnnotation, observed: bool | None
    ) -> None:
        self.dtype = tensor.dtype
        self._tensor = tensor
        self._pointer: int = tensor.data_ptr()
        self._measured = annotation.pointer_range_32 is Spec.RUNTIME
        self._override = annotation.ptr_range
        self._observed = observed

    def data_ptr(self) -> int:
        return self._pointer

    def ptr_range(self) -> object:
        if not self._measured:
            return 0
        if self._observed is not None:
            return 0 if self._observed else 2**31
        if self._override and hasattr(self._tensor, "ptr_range"):
            return self._tensor.ptr_range()  # looked up again, as Triton does
        return self._tensor.untyped_storage().nbytes()


def _is_tensor(value: object) -> bool:
    """Whether the C launcher decodes `value` as a tensor: exact types only."""
    torch = sys.modules.get("torch")  # a tensor's module is loaded
    return torch is not None and type(value) in (torch.Tensor, torch.nn.Parameter)


def _triton_specialize(
    value: object, *, backend: Any, is_const: bool, specialize: bool, align: bool
) -> tuple[str, Any]:
    _imports.ensure_triton_imported()
    return _imports.native_specialize_impl(backend, value, is_const, specialize, align)


def compiler_input(
    jit_func: JitFunction,
    variable_args: Sequence[LauncherParamVariableArgument],
    public_args: Sequence[object],
    backend: Any,
    *,
    baked_params: Sequence[BakedKernelParam] = (),
    dynamic_params: Mapping[int, object] | None = None,
    ranges: Mapping[int, bool] | None = None,
) -> CompilerInput:
    """Returns the annotated compiler input triton would build for one call.

    `public_args` are the call's variable arguments; baked ones come from
    `baked_params` and dynamic `tl.constexpr` parameters from `dynamic_params`.
    Annotated facts apply as declared; `RUNTIME` ones are specialized the way
    triton does. `ranges` holds, by parameter index, whether a tensor's range
    is within 2 GiB as the spec key already measured it; Triton is told that
    rather than measuring again.
    """
    signature: list[tuple[str, str]] = []
    constants: list[tuple[tuple[int, ...], tuple[object, ...]]] = []
    attrs: list[tuple[tuple[int, ...], tuple[tuple[str, int], ...]]] = []
    values: list[tuple[tuple[int, ...], object]] = []
    bare: list[tuple[int, ...]] = []
    by_index: dict[int, tuple[str, CanonicalAnnotation | None, object]] = {
        p.index: (p.name, p.annotation, public_args[p.call_index])
        for p in variable_args
    }
    for p in baked_params:
        by_index[p.index] = (p.name, p.annotation, p.value)
    for index, value in (dynamic_params or {}).items():
        by_index[index] = (jit_func.arg_names[index], None, value)
    for index in sorted(by_index):
        name, annotation, value = by_index[index]
        ty = "constexpr"
        desc = ""
        if annotation is not None and annotation.kind == "argument":
            fixed_type = annotation.types is not None and len(annotation.types) == 1
            effective = annotation.types[0] if fixed_type and annotation.types else None
            modes = annotation.fact_modes()
            runtime = any(mode is Spec.RUNTIME for _, mode in modes)
            if annotation.triton_typed and is_integer(effective):
                value = _launched_int(value)
            assumed_one = fixed_type and annotation.equal_to_one is Spec.ASSUME
            inferred_desc = None
            if not assumed_one and (not fixed_type or runtime):
                # A typed value keeps the facts Triton gives the value itself, as
                # its binder does: `("*fp32",) + specialize_impl(value)[1:]`. An
                # int address is divisible or not but has no pointer range; None
                # and a bool have neither.
                inference_value = value
                if _is_tensor(value):
                    inference_value = _TensorRange(
                        value,
                        annotation,
                        None if ranges is None else ranges.get(index),
                    )
                inferred, inferred_desc = _triton_specialize(
                    inference_value,
                    backend=backend,
                    is_const=jit_func.params[index].is_const,
                    specialize=runtime,
                    align=annotation.aligned_16 is Spec.RUNTIME,
                )
                if not fixed_type:
                    # The native primitive folds only None and integer 1.
                    effective = (
                        (None if value is None else "i32")
                        if inferred == "constexpr"
                        else inferred
                    )
            ty = effective or "constexpr"
            if fact_applies(effective, "equal_to_one") and (
                annotation.equal_to_one is Spec.ASSUME
                or annotation.equal_to_one is Spec.RUNTIME
                and value == 1
            ):
                ty = "constexpr"
                if annotation.equal_to_one is Spec.ASSUME:
                    value = 1
            if ty != "constexpr":
                desc = "".join(
                    char
                    # aligned_16 and pointer_range_32
                    for (field, mode), char in zip(modes[1:], "DS")
                    if fact_applies(effective, field)
                    and (
                        mode is Spec.ASSUME
                        or mode is Spec.RUNTIME
                        and isinstance(inferred_desc, str)
                        and char in inferred_desc
                    )
                )
        path = (index,)
        signature.append((name, ty))
        parsed: tuple[tuple[str, int], ...] = ()
        if ty == "constexpr":
            constants.append((path, canonical_value(value)))
            values.append((path, value))
        elif desc:
            parsed = tuple((attr, amount) for attr, amount in backend.parse_attr(desc))
        if parsed:
            attrs.append((path, parsed))
        elif ty == "constexpr" or (
            annotation is not None
            and _lists_attrs(jit_func.params[index], annotation, ty, value)
        ):
            bare.append(path)
    return CompilerInput(
        tuple(signature), tuple(constants), tuple(attrs), tuple(values), tuple(bare)
    )


def _lists_attrs(
    jit_param: Any, annotation: CanonicalAnnotation, ty: str, value: object
) -> bool:
    # Triton lists a runtime parameter whose specialize_impl key is a str: not
    # under do_not_specialize, nor a bool or a float. A Triton-typed one keeps
    # the key of its value, which is the int 1 for 1 and None for a bool, a
    # float or None.
    if jit_param.do_not_specialize or not fact_applies(ty, "aligned_16"):
        return False
    if annotation.triton_typed:
        return not (
            value is None
            or type(value) in (bool, float)
            or type(value) is int
            and value == 1
        )
    return True


def _launched_int(value: object) -> object:
    # What a Triton-typed integer launches, which its C decode converts with
    # PyLong_AsLongLong (or PyLong_AsUnsignedLongLong, which takes ints only):
    # an int's own value, else `__index__`'s. A bool stays a bool: neither
    # Triton nor the key derives a fact from it.
    if value is None or type(value) is bool or type(value) is int:
        return value
    if isinstance(value, int):
        return int.__index__(value)
    return operator.index(cast(Any, value))
