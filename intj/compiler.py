from __future__ import annotations

import dataclasses
import operator
import sys
import threading
import types
import weakref
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from . import _imports
from . import backend as backends
from .annotation import CanonicalAnnotation, Spec, canonical_value
from .errors import UnsupportedKernel
from .render.key import (
    BakedKernelParam,
    CacheKeyField,
    LauncherParamDynamicOption,
    LauncherParamVariableArgument,
)
from .scalar_types import fact_applies, is_integer

if TYPE_CHECKING:
    from .launcher import Launcher
    from .options import MakeLauncherOptions
    from .render.plan import RenderPlan

JitFunction = Any
CompiledKernel = Any


@dataclasses.dataclass(frozen=True)
class Knob:
    path: str
    option: str
    combine: Literal["or", "overwrite"]
    default: object


KNOBS = (
    Knob("knobs.runtime.debug", "debug", "or", False),
    Knob(
        "knobs.compilation.instrumentation_mode",
        "instrumentation_mode",
        "overwrite",
        "",
    ),
    Knob(
        "knobs.compilation.fpsan_homomorphic_casts",
        "fpsan_homomorphic_casts",
        "overwrite",
        None,
    ),
)

KNOB_OVERWRITES = {k.option: k.path for k in KNOBS if k.combine == "overwrite"}

FORBIDDEN_OPTIONS = ("device", "stream", "device_type", "warp_size")

COMPILE_HOOKS = (
    "add_stages_inspection_hook",
    "jit_cache_hook",
    "jit_post_compile_hook",
)


def refuse_compile_hooks() -> None:
    _imports.ensure_triton_imported()
    runtime = _imports.knobs.runtime
    active = [
        f"knobs.runtime.{n}"
        for n in COMPILE_HOOKS
        if getattr(runtime, n, None) is not None
    ]
    if active:
        raise UnsupportedKernel(
            f"intj: Triton compile hook(s) {', '.join(active)} are not "
            "supported: intj neither keys its kernels on them nor calls them"
        )


def resolve(
    target: Any,
    jit_func: Any,
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
    knob_values: Mapping[str, object],
) -> Any:
    options = {**base, **overlay}
    for knob in KNOBS:
        value = knob_values.get(knob.path, knob.default)
        if knob.combine == "or":
            passed = options.get(knob.option, getattr(jit_func, knob.option))
            options[knob.option] = passed or value
        elif value is not None:
            options[knob.option] = value
    _imports.ensure_triton_imported()
    parsed: Any = _imports.make_backend(target).parse_options(dict(options))
    refuse_unknown_options(parsed, options)
    return parsed


def refuse_unknown_options(parsed: Any, names: Iterable[str]) -> None:
    unknown = set(names) - {f.name for f in dataclasses.fields(parsed)}
    if unknown:
        raise UnsupportedKernel(f"intj: unknown compile option(s) {sorted(unknown)}")


@dataclasses.dataclass(frozen=True)
class CompileOptionsPlan:
    fixed_options: Mapping[str, Any]
    knobs: Mapping[str, object] | None
    dynamic_options: tuple[str, ...] = ()

    def validate(self, target: Any, jit_func: Any) -> None:
        assert self.knobs is not None, "GPU builds read knobs at the first call"
        canonical = resolve(target, jit_func, self.fixed_options, {}, self.knobs)
        refuse_unknown_options(canonical, self.dynamic_options)

    def resolve_miss(
        self,
        target: Any,
        jit_func: Any,
        overlay: Mapping[str, Any],
        dyn_knobs: Mapping[str, object],
    ) -> Any:
        assert self.knobs is not None, "GPU misses have build-time knobs"
        return resolve(
            target, jit_func, self.fixed_options, overlay, {**self.knobs, **dyn_knobs}
        )


def build_compile_options(option: MakeLauncherOptions) -> CompileOptionsPlan:
    dynamic = option.dynamic_options
    knobs: Mapping[str, object] | None = None
    if not option.no_gpu:
        _imports.ensure_triton_imported()
        values: dict[str, object] = {}
        for knob in KNOBS:
            if knob.path in dynamic:
                continue
            _, group, name = knob.path.split(".")
            values[knob.path] = getattr(getattr(_imports.knobs, group), name, None)
        knobs = types.MappingProxyType(values)

    return CompileOptionsPlan(
        fixed_options=types.MappingProxyType(
            dict(sorted((option.options or {}).items()))
        ),
        knobs=knobs,
        dynamic_options=tuple(
            name for name in dynamic if not name.startswith("knobs.")
        ),
    )


@dataclasses.dataclass(frozen=True)
class _Identity:
    compiler_input: CompilerInput
    options_hash: str
    knobs: tuple[tuple[str, object], ...]


_AUTO: Any = object()


class KernelCompiler:
    def __init__(
        self,
        jit_func: JitFunction,
        compile_options_plan: CompileOptionsPlan | None = None,
        *,
        return_compiled: bool = False,
        variable_args: Sequence[LauncherParamVariableArgument] = (),
        dynamic_options: Sequence[LauncherParamDynamicOption] = (),
        baked_params: Sequence[BakedKernelParam] = (),
        key_fields: Sequence[CacheKeyField] = (),
        target: Any = _AUTO,
    ) -> None:
        self.jit_func = jit_func
        self.seen: dict[bytes, object] = {}
        self.override: Callable[..., Any] | None = None
        if jit_func is None:
            self.target: Any = None
            self.backend: Any = backends.HOST
            return
        self.target = backends.current_target() if target is _AUTO else target
        self.backend = _imports.make_backend(self.target)
        self._compile_options = compile_options_plan or CompileOptionsPlan({}, {})
        self._compiled: MutableMapping[tuple[object, ...], CompiledKernel] = (
            weakref.WeakValueDictionary() if return_compiled else {}
        )
        self._lock = threading.RLock()
        self._variable_args = variable_args
        self._baked_params = baked_params
        self._return_compiled = return_compiled
        self._dynamic = tuple(opt.name for opt in dynamic_options)
        option_names = {
            f.name for f in dataclasses.fields(self.backend.parse_options({}))
        }
        fed = {
            p.name
            for p in (*variable_args, *baked_params)
            if p.annotation.kind == "constexpr"
            and p.name in option_names
            and p.name not in FORBIDDEN_OPTIONS
        }
        self._dynamic_params = {
            opt.name: opt.kernel_param_index
            for opt in dynamic_options
            if opt.kernel_param_index is not None
        }
        self._fixed = {p.name: p.value for p in baked_params if p.name in fed}
        self._per_call = {p.name: p.call_index for p in variable_args if p.name in fed}
        self._fixed_options = (
            self._compile_options.resolve_miss(
                self.target, self.jit_func, self._fixed, {}
            )
            if not (self._dynamic or self._per_call)
            else None
        )
        range_owners = {
            p.index
            for p in variable_args
            if p.annotation.ptr_range and p.annotation.pointer_range_32 is Spec.RUNTIME
        }
        self._range_offsets = {
            field.owner: field.offset
            for field in key_fields
            if field.kind == "descriptor" and field.owner in range_owners
        }

    @classmethod
    def host(cls) -> KernelCompiler:
        return cls(None)

    @classmethod
    def for_build(
        cls,
        option: MakeLauncherOptions,
        b: RenderPlan,
        compile_options_plan: CompileOptionsPlan,
    ) -> KernelCompiler:
        backend, target = backends.select(option.no_gpu)
        if target is None:
            return cls.host()
        compile_options_plan.validate(target, option.jit_func)
        return cls(
            option.jit_func,
            compile_options_plan,
            return_compiled=option.return_compiled,
            variable_args=b.variable_args,
            dynamic_options=b.dynamic_options,
            baked_params=b.baked_params,
            key_fields=b.key_fields if backend.pointer_range else (),
            target=target,
        )

    def _compile(self, identity: _Identity, canonical: Any) -> CompiledKernel:
        key = (identity, backends.current_device())
        with self._lock:
            kernel = self._compiled.get(key)
            if kernel is None:
                refuse_compile_hooks()
                fresh = _imports.triton.compiler.compile(
                    identity.compiler_input.ast_source(self.jit_func),
                    target=self.target,
                    options=canonical.__dict__,
                )
                fresh._init_handles()
                md = fresh.metadata
                if md.num_ctas != 1:
                    raise UnsupportedKernel("intj: num_ctas > 1 is not supported")
                if md.launch_cooperative_grid:
                    raise UnsupportedKernel(
                        "intj: launch_cooperative_grid is not supported"
                    )
                if getattr(md, "launch_pdl", False):
                    raise UnsupportedKernel("intj: launch_pdl is not supported")
                if getattr(md, "global_scratch_size", 0) or md.profile_scratch_size:
                    raise UnsupportedKernel(
                        "intj: kernels requiring scratch memory are not supported"
                    )
                kernel = self._compiled.setdefault(key, fresh)
        return kernel

    def miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        *args: Any,
    ) -> Any:
        override = self.override
        if override is not None:
            return override(keyblob, nparams, device, *args)
        return self.compile_miss(keyblob, nparams, device, *args)

    def compile_miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        *args: Any,
    ) -> Any:
        if self.target is None:
            return 0, 1, 0, nparams

        current = backends.current_device()
        if device != current:
            raise UnsupportedKernel(
                f"intj: launching on device {device} while device {current} is current; "
                "make the target device current before the first launch"
            )

        dynamic = self._dynamic
        dyn_options: dict[str, object] = {}
        dyn_knobs: dict[str, object] = {}
        for name, value in zip(dynamic, args):
            (dyn_knobs if name.startswith("knobs.") else dyn_options)[name] = value
        _imports.ensure_triton_imported()
        for path, passed in dyn_knobs.items():
            _, group, name = path.split(".")
            live = getattr(getattr(_imports.knobs, group), name)
            if passed != live:
                raise ValueError(
                    f"intj: dynamic knob {path!r} passed {passed!r} but the current "
                    f"value is {live!r}"
                )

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
        ranges = (
            {
                index: bool(keyblob[offset] & 1)
                for index, offset in self._range_offsets.items()
            }
            if self._range_offsets
            else None
        )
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
        if self.seen.setdefault(keyblob, identity) != identity:
            raise RuntimeError(
                "intj: one spec key maps to two annotated ASTSource inputs; this is an intj bug"
            )
        kernel = self._compile(identity, canonical)
        md = kernel.metadata
        expected = sum(1 for ty in kernel.src.signature.values() if ty != "constexpr")
        if expected != nparams:
            raise RuntimeError(
                f"intj: packed {nparams} kernel arguments but triton compiled {expected}; "
                "this is an intj bug"
            )
        result = (kernel.function, md.warp_size * md.num_warps, md.shared, nparams)
        return (*result, kernel) if self._return_compiled else result


def override_compile(launcher: Launcher, fn: Callable[..., Any]) -> Callable[[], None]:
    holder = launcher.__self__
    holder.build()
    state = holder._compile_state  # pyright: ignore[reportPrivateUsage]
    previous = state.override
    state.override = fn

    def restore() -> None:
        state.override = previous

    return restore


@dataclasses.dataclass(frozen=True)
class CompilerInput:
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
        _imports.ensure_triton_imported()
        source_type = _imports.ASTSource
        if jit_func.is_gluon():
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
            return self._tensor.ptr_range()
        return self._tensor.untyped_storage().nbytes()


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
            if (
                annotation.triton_typed
                and is_integer(effective)
                and value is not None
                and type(value) is not bool
                and type(value) is not int
            ):
                value = (
                    int.__index__(value)
                    if isinstance(value, int)
                    else operator.index(cast(Any, value))
                )
            assumed_one = fixed_type and annotation.equal_to_one is Spec.ASSUME
            inferred_desc = None
            if not assumed_one and (not fixed_type or runtime):
                inference_value = value
                torch = sys.modules.get("torch")
                if torch is not None and type(value) in (
                    torch.Tensor,
                    torch.nn.Parameter,
                ):
                    inference_value = _TensorRange(
                        value,
                        annotation,
                        None if ranges is None else ranges.get(index),
                    )
                _imports.ensure_triton_imported()
                inferred, inferred_desc = _imports.native_specialize_impl(
                    backend,
                    inference_value,
                    jit_func.params[index].is_const,
                    runtime,
                    annotation.aligned_16 is Spec.RUNTIME,
                )
                if not fixed_type:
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
        elif ty == "constexpr":
            bare.append(path)
        elif (
            annotation is not None
            and not jit_func.params[index].do_not_specialize
            and fact_applies(ty, "aligned_16")
        ):
            if not annotation.triton_typed or (
                value is not None
                and type(value) not in (bool, float)
                and not (type(value) is int and value == 1)
            ):
                bare.append(path)
    return CompilerInput(
        tuple(signature), tuple(constants), tuple(attrs), tuple(values), tuple(bare)
    )
