"""What a launcher would build: every GPU-free check, and the plan they yield.

`build_plan` runs on `check()` and at the start of every build, before the
target is read. Its stages run in a fixed order, so the first refusal is the
cheapest one that applies.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
import types
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from .. import _imports
from ..annotation import (
    Param,
    ResolvedParam,
    Spec,
    resolve_annotations,
)
from ..compile_options import (
    FORBIDDEN_OPTIONS,
    KNOB_OVERWRITES,
    KNOBS,
    CompileOptionsPlan,
    live_knobs,
    refuse_compile_hooks,
)
from ..errors import UnsupportedKernel
from ..options import MakeLauncherOptions
from ..scalar_types import key_bytes
from .build import require_cxx_toolchain
from .key import (
    BakedKernelParam,
    CacheKeyField,
    KernelSpecKey,
    LauncherParamDynamicOption,
    LauncherParamVariableArgument,
)

if TYPE_CHECKING:
    from ..grid import GridCode

# triton ships no type information
JitFunction = Any


@dataclasses.dataclass(frozen=True)
class Grid:
    """How a launcher's calls give the grid.

    Attributes:
        mode: `"object"` (one grid argument), `"dims"` (`grid_arg_num` ints),
            `"cpp"` (`grid_cpp`) or `"py"` (`grid_py`).
        dims: `grid_arg_num`, in `"dims"` mode.
        code: `grid_cpp` compiled, in `"cpp"` mode.
        fn: The `grid_py` callable, in `"py"` mode.
    """

    mode: Literal["object", "dims", "cpp", "py"]
    dims: int | None = None
    code: GridCode | None = None
    fn: Any = None


@dataclasses.dataclass(frozen=True)
class RenderPlan:
    """The data derived for a build from resolved `MakeLauncherOptions`.

    `build_plan` returns it; nothing stores it beyond one build or `check()`.
    The target is not here: reading it is a GPU query, made by the build.
    """

    variable_args: tuple[LauncherParamVariableArgument, ...]
    dynamic_options: tuple[LauncherParamDynamicOption, ...]
    baked_params: tuple[BakedKernelParam, ...]
    spec_key: KernelSpecKey
    compile_options: CompileOptionsPlan
    grid: Grid

    @property
    def doc(self) -> bytes:
        """The arguments and delimiter for the launcher's C doc string.

        C prepends the callable's name before publishing this.
        """
        return _launch_doc(self.variable_args, self.dynamic_options, self.grid)


def build_plan(option: MakeLauncherOptions) -> RenderPlan:
    """Runs every GPU-free check on `option` and returns what the build needs.

    In order: the option's own values; `TRITON_INTERPRET=1`, tuner wrappers
    and the kernel; its annotations; `dynamic_options` and `options=`; the
    grid; the C++ toolchain.

    Raises:
        UnsupportedKernel: The kernel or an option is outside intj's scope,
            a Triton compile hook is set, or there is no C++ compiler or
            no torch C++ headers to build with.
        TypeError: A malformed option.
        ValueError: A malformed grid option.
    """
    dynamic = _check_values(option)
    kernel = _checked_kernel(option)
    options = dict(sorted((option.options or {}).items()))
    _check_kernel(kernel, options)
    if not option.no_gpu:  # a host build compiles nothing
        refuse_compile_hooks()
    resolved, base_options = _resolve_options(option, kernel, options, dynamic)
    variable_args, dynamic_options, baked_params = _launcher_params(resolved, dynamic)
    grid = _grid(option, variable_args, dynamic_options, baked_params)
    require_cxx_toolchain()
    spec_key = _spec_key(variable_args, dynamic_options)
    # a declared knob is per call: leaving its live value out keeps it out
    # of the RenderKey, so it cannot build a module per value
    compile_options = CompileOptionsPlan(
        base=types.MappingProxyType(base_options),
        knobs=None
        if option.no_gpu
        else types.MappingProxyType(
            {k: v for k, v in live_knobs().items() if k not in dynamic}
        ),
        deferred_names=(
            *(opt.name for opt in dynamic_options if not opt.name.startswith("knobs.")),
            *(name for name in options if name not in base_options),
        ),
    )
    return RenderPlan(
        variable_args=variable_args,
        dynamic_options=dynamic_options,
        baked_params=baked_params,
        spec_key=spec_key,
        compile_options=compile_options,
        grid=grid,
    )


def _check_values(option: MakeLauncherOptions) -> tuple[str, ...]:
    """Checks the option's own values, with no imports, and returns `dynamic_options`."""
    dynamic_options = option.dynamic_options
    grid_arg_num, grid_cpp, grid_py = (
        option.grid_arg_num,
        option.grid_cpp,
        option.grid_py,
    )
    no_gpu = option.no_gpu
    flags: dict[str, object] = {
        "no_gpu": no_gpu,
        "verify_annotation": option.verify_annotation,
        "return_compiled": option.return_compiled,
        "ndebug": option.ndebug,
    }
    for name, flag in flags.items():
        if type(flag) is not bool:
            raise TypeError(f"intj: {name} must be a bool, got {flag!r}")
    mappings: dict[str, object] = {
        "annotations": option.annotations,
        "options": option.options,
    }
    for name, mapping in mappings.items():
        if mapping is not None and not (
            isinstance(mapping, Mapping) and all(type(k) is str for k in mapping)
        ):
            raise TypeError(f"intj: {name} must be None or a mapping keyed by str")
    if isinstance(option.annotations, Mapping):
        for name, arg in cast("Mapping[str, object]", option.annotations).items():
            if type(arg) is not Param:
                raise TypeError(
                    f"intj: annotations[{name!r}] must be a Param, got {arg!r}"
                )
    spec_default: object = option.spec_default
    if type(spec_default) is not Spec:
        raise TypeError(
            f"intj: spec_default must be RUNTIME or NEVER, got {spec_default!r}"
        )
    if spec_default is Spec.ASSUME:
        raise ValueError(
            "intj: spec_default=ASSUME is refused: it would compile every integer "
            "argument as the constant 1; use RUNTIME or NEVER"
        )
    if isinstance(dynamic_options, str):
        raise TypeError("intj: dynamic_options is a sequence of names, not one string")
    try:
        declared = tuple(dynamic_options)
    except TypeError:
        raise TypeError(
            "intj: dynamic_options must be a sequence of names, "
            f"got {dynamic_options!r}"
        ) from None
    for name in declared:
        if type(name) is not str:
            raise TypeError(f"intj: dynamic_options names must be str, got {name!r}")
    if grid_arg_num is not None and (
        type(grid_arg_num) is not int or grid_arg_num not in (1, 2, 3)
    ):
        raise ValueError("intj: grid_arg_num must be 1, 2, or 3")
    if sum(value is not None for value in (grid_arg_num, grid_cpp, grid_py)) > 1:
        raise ValueError("intj: choose only one of grid_arg_num, grid_cpp and grid_py")
    if grid_py is not None and not callable(grid_py):
        raise TypeError("intj: grid_py must be callable")
    if no_gpu and declared:
        raise UnsupportedKernel(
            "intj: dynamic_options needs GPU mode; no_gpu=True compiles nothing"
        )
    if no_gpu and option.options:
        raise UnsupportedKernel(
            "intj: no_gpu=True supports only default compile options"
        )
    if no_gpu and option.return_compiled:
        raise UnsupportedKernel("intj: return_compiled=True requires GPU mode")
    return declared


#: The CPython minors `runtime/cpython_abi.h` is tested on; another is refused
#: rather than read with a neighbour's int layout.
_PYTHONS = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))


def _checked_kernel(option: MakeLauncherOptions) -> JitFunction:
    """Returns `option.jit_func` unless it is interpreted, a tuner wrapper, or
    annotated by intj in its signature."""
    _imports.ensure_triton_imported()
    # Decoration never gets here, so a module-level `@make_launcher` still
    # imports under the interpreter; check() and the first call refuse.
    if _imports.knobs.runtime.interpret:
        raise UnsupportedKernel("intj: TRITON_INTERPRET=1 is not supported")
    if sys.version_info[:2] not in _PYTHONS:
        raise UnsupportedKernel(
            f"intj: python {'%d.%d.%d' % sys.version_info[:3]} is not supported "
            "(CPython 3.10 to 3.14); add it to `_PYTHONS` in intj/render/plan.py once "
            "tests/test_python_compat.py and tests/test_runtime.py pass on it"
        )
    kernel = option.jit_func
    if isinstance(kernel, (_imports.Autotuner, _imports.Heuristics)):
        raise UnsupportedKernel(
            "intj: @triton.autotune and @triton.heuristics are not supported, got "
            f"{type(kernel).__name__}; make the launcher for the @triton.jit "
            "function inside, with every value they would choose given"
        )
    interpreted = _imports.interpreted_function()
    if interpreted is not None and isinstance(kernel, interpreted):
        # decorated under `TRITON_INTERPRET=1` and called with it off:
        # `@triton.jit` returned an InterpretedFunction, not a JITFunction,
        # with none of the attributes the analysis below needs
        raise UnsupportedKernel("intj: TRITON_INTERPRET=1 is not supported")
    if isinstance(kernel, _imports.JITFunction):
        for param in kernel.signature.parameters.values():
            if issubclass(type(param.annotation), Param):
                raise UnsupportedKernel(
                    f"intj: parameter {param.name!r} has a Param in the kernel "
                    f"signature. Use make_launcher(annotations={{{param.name!r}: Param(...)}})"
                )
    return kernel


def _resolve_options(
    option: MakeLauncherOptions,
    kernel: JitFunction,
    options: Mapping[str, Any],
    dynamic: tuple[str, ...],
) -> tuple[tuple[ResolvedParam, ...], dict[str, Any]]:
    """Returns resolved parameters and non-parameter base compile options.

    Keep the full `options` mapping through dynamic validation so a baked
    option still conflicts with a dynamic declaration. Module building checks
    compile option names once the target is known.
    """
    annotations = option.annotations
    constexprs = {p.name for p in kernel.params if p.is_constexpr}
    baked = {name: value for name, value in options.items() if name in constexprs}
    duplicates = sorted(set(baked).intersection(annotations or {}))
    if duplicates:
        raise UnsupportedKernel(
            f"intj: options {duplicates} also named in annotations; give a "
            "tl.constexpr parameter's value in one of them"
        )
    if baked:
        annotations = {
            **(annotations or {}),
            **{name: Param(value=value) for name, value in baked.items()},
        }
    resolved = resolve_annotations(kernel, annotations, option.spec_default)
    for p in kernel.params:
        kind = p._param.kind
        if kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise UnsupportedKernel(
                f"intj: parameter {p.name!r} is {kind}; only positional parameters are supported"
            )

    if len(set(dynamic)) != len(dynamic):
        raise UnsupportedKernel(
            f"intj: dynamic_options repeats a name: {list(dynamic)}"
        )
    for name in dynamic:
        if name.startswith("knobs."):
            parts = name.split(".")
            group = getattr(_imports.knobs, parts[1], None) if len(parts) == 3 else None
            attr = (
                type(group).__dict__.get(parts[2])
                if isinstance(group, _imports.knobs.base_knobs)
                else None
            )
            if not (
                isinstance(attr, _imports.knobs.env_base)
                or type(attr) in (bool, int, float, str)
            ):
                raise UnsupportedKernel(
                    f"intj: unknown knob {name!r}; expected knobs.<group>.<name>, "
                    "e.g. knobs.runtime.debug"
                )
        elif name in FORBIDDEN_OPTIONS:
            raise UnsupportedKernel(f"intj: option {name!r} is not allowed")
        elif name in KNOB_OVERWRITES:
            raise UnsupportedKernel(
                f"intj: dynamic option {name!r} is overwritten by "
                f"{KNOB_OVERWRITES[name]!r}; declare that knob path instead"
            )
        elif name in kernel.arg_names and name not in constexprs:
            raise UnsupportedKernel(
                f"intj: dynamic option {name!r} is a runtime kernel parameter; "
                "only a tl.constexpr parameter named like a compile option "
                "can be one"
            )
    derived = {k.path: k.option for k in KNOBS}
    both = sorted(n for n in dynamic if n in options or derived.get(n) in options)
    if both:
        raise UnsupportedKernel(
            f"intj: {both} given both in options= and dynamic_options; "
            "a value is fixed or per call, not both"
        )

    marked: list[ResolvedParam] = []
    for p in resolved:
        a = p.annotation
        if p.name in dynamic:
            if a.baked_value:
                raise UnsupportedKernel(
                    f"intj: dynamic option {p.name!r} is also baked by annotations"
                )
            if a.types is not None or a.power_of_two_or_zero:
                raise UnsupportedKernel(
                    f"intj: dynamic option {p.name!r} takes no annotation but "
                    "tl.constexpr: its value is keyed exactly"
                )
            p = dataclasses.replace(p, annotation=dataclasses.replace(a, dynamic=True))
        marked.append(p)
    base = {name: value for name, value in options.items() if name not in baked}
    return tuple(marked), base


def _grid(
    option: MakeLauncherOptions,
    variable_args: tuple[LauncherParamVariableArgument, ...],
    dynamic_options: tuple[LauncherParamDynamicOption, ...],
    baked_params: tuple[BakedKernelParam, ...],
) -> Grid:
    """Returns the launcher's grid, `grid_cpp` compiled."""
    if option.grid_py is not None:
        return Grid("py", fn=option.grid_py)
    if option.grid_cpp is None:
        if option.grid_arg_num is None:
            return Grid("object")
        return Grid("dims", dims=option.grid_arg_num)
    from ..grid import compile_grid

    arg_offsets = {
        **{
            opt.name: i
            for i, opt in enumerate(dynamic_options)
            if opt.kernel_param_index is not None
        },
        **{p.name: len(dynamic_options) + p.call_index for p in variable_args},
    }
    baked_by_name = {p.name: p.value for p in baked_params}
    return Grid("cpp", code=compile_grid(option.grid_cpp, arg_offsets, baked_by_name))


def _launch_doc(
    variable_args: Sequence[LauncherParamVariableArgument],
    dynamic_options: Sequence[LauncherParamDynamicOption],
    grid: Grid,
) -> bytes:
    """Returns the arguments and delimiter for the launcher's C doc string.

    Its controls (`device`, `stream`, grid) are renamed away from kernel names.
    """
    public = [p.name for p in variable_args]
    extras = list(grid.code.extras) if grid.code else []
    values = [opt.name.replace(".", "_") for opt in dynamic_options]
    grid_names = {
        "object": ["grid"],
        "dims": ["grid_x", "grid_y", "grid_z"][: grid.dims or 0],
    }.get(grid.mode, [])
    occupied = set(public) | set(extras) | set(values)
    controls: list[str] = []
    for name in ["device", "stream"] + grid_names:
        while name in occupied or name in controls:
            name += "_"
        controls.append(name)
    return f"({', '.join(controls + extras + values + public)}, /)\n--\n\n".encode()


def _check_kernel(jit_func: JitFunction, options: Mapping[str, Any]) -> None:
    """Refuses a kernel intj cannot launch.

    Raises:
        UnsupportedKernel: Not a JITFunction, has pre-run hooks, failed
            dependency walk, or `options` names an option a launch fixes itself.
    """
    _imports.ensure_triton_imported()
    if not isinstance(jit_func, _imports.JITFunction):
        raise UnsupportedKernel(
            f"intj: expected a @triton.jit function, got {type(jit_func).__name__}"
        )
    if jit_func.pre_run_hooks:
        raise UnsupportedKernel("intj: kernels with pre-run hooks are not supported")
    # Triton leaves its recursion placeholder behind if the dependency walk raises.
    if jit_func.cache_key.startswith("recursion:"):
        raise UnsupportedKernel(
            f"intj: Triton dependency walk did not complete for {jit_func.__qualname__!r}"
        )
    for key in FORBIDDEN_OPTIONS:
        if key in options:
            raise UnsupportedKernel(f"intj: option {key!r} is not allowed")


def _launcher_params(
    resolved: Sequence[ResolvedParam],
    dynamic: Sequence[str] = (),
) -> tuple[
    tuple[LauncherParamVariableArgument, ...],
    tuple[LauncherParamDynamicOption, ...],
    tuple[BakedKernelParam, ...],
]:
    """Splits `resolved` into launcher variable arguments, dynamic options, and baked params."""
    variable_args: list[LauncherParamVariableArgument] = []
    baked_params: list[BakedKernelParam] = []
    dynamic_indices: dict[str, int] = {}
    memo = 0
    for p in resolved:
        a = p.annotation
        if a.dynamic:
            dynamic_indices[p.name] = p.index
        elif a.baked_value:
            baked_params.append(BakedKernelParam(p.name, p.index, a, p.baked))
        else:
            slot = None
            # Unconstrained constexprs can take objects (str, tl.dtype, JITFunction)
            if a.kind == "constexpr" and a.types is None and not a.power_of_two_or_zero:
                slot, memo = memo, memo + 1
            variable_args.append(
                LauncherParamVariableArgument(
                    p.name, p.index, len(variable_args), a, slot
                )
            )
    dynamic_options = tuple(
        LauncherParamDynamicOption(name, memo + j, dynamic_indices.get(name))
        for j, name in enumerate(dynamic)
    )
    return tuple(variable_args), dynamic_options, tuple(baked_params)


def _spec_key(
    variable_args: Sequence[LauncherParamVariableArgument],
    dynamic_options: Sequence[LauncherParamDynamicOption] = (),
) -> KernelSpecKey:
    """Places the key fields of `variable_args` and `dynamic_options`, widest first, then the device slot."""
    fields: list[tuple[int, CacheKeyField]] = []
    for p in variable_args:
        a = p.annotation
        types = a.types
        if a.kind == "constexpr":
            if a.power_of_two_or_zero:
                fields.append((p.index, CacheKeyField("payload", 1)))
            else:
                if types is None or len(types) > 1:
                    fields.append((p.index, CacheKeyField("descriptor", 1)))
                width = 8 if types is None else max(key_bytes(ty) for ty in types)
                if width:
                    fields.append((p.index, CacheKeyField("payload", width)))
        elif (
            types is None
            or len(types) > 1
            # A RUNTIME fact applies to at least one allowed type.
            or any(mode is Spec.RUNTIME for _, mode in a.fact_modes())
        ):
            fields.append((p.index, CacheKeyField("descriptor", 1)))
    for j, _ in enumerate(dynamic_options):
        fields.append((-1 - j, CacheKeyField("exact_kind", 1)))
        fields.append((-1 - j, CacheKeyField("exact", 8)))
    ordered = sorted(enumerate(fields), key=lambda item: -item[1][1].width)
    offsets: dict[int, int] = {}
    offset = 0
    for source_index, (_, field) in ordered:
        offsets[source_index] = offset
        offset += field.width
    device_offset = offset
    offset += 1
    placed = tuple(
        (param_index, dataclasses.replace(field, offset=offsets[source_index]))
        for source_index, (param_index, field) in enumerate(fields)
    )
    return KernelSpecKey(placed, device_offset, (offset + 7) // 8)
