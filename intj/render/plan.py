"""What a launcher would build: every GPU-free check, and the plan they yield.

`build_plan` runs on `check()` and at the start of every build, before the
target is read. Its stages run in a fixed order, so the first refusal is the
cheapest one that applies.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import sys
import warnings
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from .. import _imports
from ..annotation import (
    CanonicalAnnotation,
    Param,
    ResolvedParam,
    Spec,
    canonical_value,
    resolve_annotations,
)
from ..compile_options import (
    FORBIDDEN_OPTIONS,
    KNOB_OVERWRITES,
    KNOBS,
    live_knobs,
    refuse_compile_hooks,
)
from ..errors import UnsupportedKernel
from ..options import MakeLauncherOptions
from ..scalar_types import key_bytes
from .build import require_cxx_toolchain
from .key import CacheKeyField, DynamicSlot
from .key import Param as RenderParam

if TYPE_CHECKING:
    from ..grid import GridCode

# triton ships no type information
JitFunction = Any


class ClassGlobalWarning(RuntimeWarning):
    """A class global that the caller promises to keep constant.

    Issued by `make_launcher(..., assume_constant_globals=True)`. Silence with
    `warnings.filterwarnings("ignore", category=ClassGlobalWarning)`.
    """


@dataclasses.dataclass(frozen=True)
class Grid:
    """How a launcher's calls give the grid.

    Attributes:
        mode: `"object"` (one grid argument), `"dims"` (`grid_arg_num` ints),
            `"cpp"` (`grid_cpp`) or `"py"` (`grid_py`).
        dims: `grid_arg_num`, in `"dims"` mode.
        code: `grid_cpp` compiled, in `"cpp"` mode.
        fn: The `grid_cpp` def or the `grid_py` callable.
        hidden: `grid_py`'s fixed values: the baked parameters', in signature order.
    """

    mode: Literal["object", "dims", "cpp", "py"]
    dims: int | None = None
    code: GridCode | None = None
    fn: Any = None
    hidden: tuple[object, ...] = ()


@dataclasses.dataclass(frozen=True)
class RenderPlan:
    """The data derived for a build from resolved `MakeLauncherOptions`.

    `build_plan` returns it; nothing stores it beyond one build or `check()`.
    The target is not here: reading it is a GPU query, made by the build.
    """

    params: tuple[ResolvedParam, ...]  # merged, dynamic ones marked
    layout: KeyLayout  # `params` numbered in the call, key fields placed
    compile_options: tuple[tuple[str, Any], ...]  # `options=`, checked and sorted
    #: `options=` naming a tl.constexpr parameter: baked, and only checked to
    #: be a compile option once the target is known
    baked_options: tuple[str, ...]
    #: the live knobs but the declared ones; None under no_gpu
    knob_values: Mapping[str, object] | None
    grid: Grid
    doc: bytes  # C prepends the callable's name before publishing this


def build_plan(option: MakeLauncherOptions) -> RenderPlan:
    """Runs every GPU-free check on `option` and returns what the build needs.

    In order: the option's own values; `TRITON_INTERPRET=1`, tuner wrappers
    and the kernel; its annotations; `dynamic_options` and `options=`; the
    grid; the C++ toolchain; warnings.

    Raises:
        UnsupportedKernel: The kernel or an option is outside intj's scope,
            a Triton compile hook is set, or there is no C++ compiler or
            no torch C++ headers to build with.
        TypeError: A malformed option.
        ValueError: A malformed grid option.
        RuntimeError: A recorded global differs from Triton's saved value.

    Warns:
        ClassGlobalWarning: `assume_constant_globals=True` allows a class global.
    """
    dynamic = _check_values(option)
    kernel = _checked_kernel(option)
    options = dict(sorted((option.options or {}).items()))
    _check_kernel(kernel, options, option.assume_constant_globals)
    if not option.no_gpu:  # a host build compiles nothing
        refuse_compile_hooks()
    global_values = _global_values(kernel) if option.assume_constant_globals else ()
    baked_options = _baked_options(options, kernel, option.annotations)
    resolved = _annotate(option, kernel, baked_options)
    _check_dynamic(dynamic, options, kernel)
    resolved = _mark_dynamic(resolved, dynamic)
    options = {n: v for n, v in options.items() if n not in baked_options}
    numbered = call_layout(resolved)
    grid = _grid(option, resolved, numbered, dynamic)
    require_cxx_toolchain()
    _warn_unverifiable(kernel, global_values)
    layout = key_layout(numbered, dynamic=dynamic)
    doc = _launch_doc(layout.params, grid, dynamic)
    # a declared knob is per call: leaving its live value out keeps it out
    # of the RenderKey, so it cannot build a module per value
    knob_values = (
        None
        if option.no_gpu
        else {k: v for k, v in live_knobs().items() if k not in dynamic}
    )
    return RenderPlan(
        params=resolved,
        layout=layout,
        compile_options=tuple(options.items()),
        baked_options=tuple(baked_options),
        knob_values=knob_values,
        grid=grid,
        doc=doc,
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
        "assume_constant_globals": option.assume_constant_globals,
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


def _annotate(
    option: MakeLauncherOptions,
    kernel: JitFunction,
    baked_options: Mapping[str, Any],
) -> tuple[ResolvedParam, ...]:
    """Returns the kernel's merged annotations.

    `baked_options` bake their parameters as `Param(value=...)` would.
    """
    annotations = option.annotations
    if baked_options:
        annotations = {
            **(annotations or {}),
            **{n: Param(value=v) for n, v in baked_options.items()},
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
    return resolved


def _baked_options(
    options: Mapping[str, Any], kernel: JitFunction, annotations: object
) -> dict[str, Any]:
    """Returns the `options` naming a tl.constexpr parameter, which bakes it.

    As Triton's keyword call makes it, such a parameter's value is also that
    compile option.  Whether the name is a compile option waits for the target.

    Raises:
        UnsupportedKernel: `annotations` names one of them too.
    """
    constexprs = {p.name for p in kernel.params if p.is_constexpr}
    baked = {n: v for n, v in options.items() if n in constexprs}
    # `_check_values` refused anything but a mapping or None
    twice = sorted(set(baked) & set(cast("Mapping[str, object]", annotations or {})))
    if twice:
        raise UnsupportedKernel(
            f"intj: options {twice} also named in annotations; give a "
            "tl.constexpr parameter's value in one of them"
        )
    return baked


def _mark_dynamic(
    resolved: tuple[ResolvedParam, ...], dynamic: Sequence[str]
) -> tuple[ResolvedParam, ...]:
    """Marks the tl.constexpr parameters named in `dynamic`: passed as dynamic values.

    Raises:
        UnsupportedKernel: One is also baked, or annotated beyond `tl.constexpr`:
            a dynamic value is keyed exactly and passed to Triton as given.
    """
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
    return tuple(marked)


def _grid(
    option: MakeLauncherOptions,
    resolved: tuple[ResolvedParam, ...],
    numbered: tuple[RenderParam, ...],
    dynamic: tuple[str, ...],
) -> Grid:
    """Returns the launcher's grid, `grid_cpp` compiled."""
    if option.grid_py is not None:
        baked = tuple(p.baked for p in resolved if p.annotation.baked_value)
        return Grid("py", fn=option.grid_py, hidden=baked)
    if option.grid_cpp is None:
        if option.grid_arg_num is None:
            return Grid("object")
        return Grid("dims", dims=option.grid_arg_num)
    from ..grid import compile_grid

    code = compile_grid(
        option.grid_cpp,
        numbered,
        {p.index: p.baked for p in resolved if p.annotation.baked_value},
        dynamic,
    )
    return Grid("cpp", code=code, fn=option.grid_cpp)


def _warn_unverifiable(
    kernel: JitFunction,
    global_values: tuple[tuple[object, ...], ...],
) -> None:
    classes = sorted(
        {".".join(c[1:]) for value in global_values for c in _class_globals(value)}
    )
    if classes:
        _warn(
            f"intj: {kernel.fn.__qualname__} reads class global(s) {classes}. "
            "The caller promises they stay constant (assume_constant_globals=True)",
            ClassGlobalWarning,
        )


def _launch_doc(
    params: Sequence[RenderParam], grid: Grid, dynamic: Sequence[str]
) -> bytes:
    """Returns the arguments and delimiter for the launcher's C doc string.

    Its controls (`device`, `stream`, grid) are renamed away from kernel names.
    """
    public = [p.name for p in params if p.call_index is not None]
    extras = list(grid.code.extras) if grid.code else []
    values = [name.replace(".", "_") for name in dynamic]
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


_PACKAGE = os.path.dirname(os.path.dirname(__file__)) + os.sep


def _warn(message: str, category: type[Warning]) -> None:
    # check() is reached from C, so no fixed stacklevel finds the caller:
    # point at the first frame outside intj instead
    frame, level = inspect.currentframe(), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def _check_dynamic(
    dynamic: tuple[str, ...],
    options: Mapping[str, Any],
    kernel: JitFunction,
) -> None:
    """Refuses bad `dynamic_options` without touching a GPU.

    Unknown compile-option names wait for the target, in
    `render.module._build_module`.

    Raises:
        UnsupportedKernel: A repeated, unknown, forbidden or overwritten name,
            a runtime parameter, or a name also in `options`.
    """
    _imports.ensure_triton_imported()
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
        elif name in kernel.arg_names:
            if not kernel.params[kernel.arg_names.index(name)].is_constexpr:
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


def _check_kernel(
    jit_func: JitFunction,
    options: Mapping[str, Any],
    assume_constant_globals: bool,
) -> None:
    """Refuses a kernel intj cannot launch.

    Raises:
        UnsupportedKernel: Not a JITFunction, has pre-run hooks, reads globals
            without `assume_constant_globals`, or `options` names an option a
            launch fixes itself.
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
    if jit_func.used_global_vals and not assume_constant_globals:
        names = sorted({name for name, _ in jit_func.used_global_vals})
        raise UnsupportedKernel(
            f"intj: kernel reads global variable(s) {names}, which intj cannot revalidate; "
            "pass them as arguments instead, or promise they never change with "
            "assume_constant_globals=True"
        )
    for key in FORBIDDEN_OPTIONS:
        if key in options:
            raise UnsupportedKernel(f"intj: option {key!r} is not allowed")


def _canonical_global(value: object) -> tuple[object, ...]:
    """Canonicalizes one global value for validation and class warnings.

    Beyond `canonical_value`: tl.constexpr wrappers, tuples, enum members (by
    name) and classes (by qualified name).

    Raises:
        ValueError: The value, or one inside it, cannot be canonicalized.
    """
    _imports.ensure_triton_imported()
    if isinstance(value, _imports.tl.constexpr):
        return ("constexpr", _canonical_global(cast(Any, value).value))
    if type(value) is tuple:
        return ("tuple", *(_canonical_global(item) for item in value))
    # a Python or pybind11 enum member (Gluon's `PropagateNan.ALL`), by name
    kind = type(value)
    members = getattr(kind, "__members__", None)
    name = getattr(value, "name", None)
    if isinstance(members, Mapping) and type(name) is str:
        member = cast(Mapping[str, object], members).get(name)
        # `is` covers Python's enum.Enum (members are singletons); `==` also
        # accepts a pybind11 enum member that Triton recorded as a deepcopy,
        # which is `==` but not `is` its live member (deepcopy makes a new
        # object; a pybind11 enum has no `__deepcopy__` to keep it a singleton).
        if (
            member is not None
            and type(member) is kind
            and (member is value or member == value)
        ):
            return ("enum", kind.__module__, kind.__qualname__, name)
    if isinstance(value, type):
        return ("class", value.__module__, value.__qualname__)
    return canonical_value(value)


def _class_globals(canonical: tuple[object, ...]) -> Iterator[tuple[str, str, str]]:
    """Yields the `("class", module, qualname)` entries of `canonical`.

    `canonical` is a `_canonical_global` result.
    """
    if canonical[0] == "class":
        yield cast(tuple[str, str, str], canonical)
    elif canonical[0] in ("constexpr", "tuple"):
        for item in canonical[1:]:
            yield from _class_globals(cast(tuple[object, ...], item))


def _global_values(jit_func: JitFunction) -> tuple[tuple[object, ...], ...]:
    """Checks Triton's global snapshot and returns canonical values for warnings.

    The values are triton's snapshot from when it first computed `cache_key`.

    Raises:
        UnsupportedKernel: A global's value cannot be canonicalized.
        RuntimeError: A global has changed since Triton hashed the function.
    """
    values: list[tuple[object, ...]] = []
    missing = object()
    for (name, _), (value, scope) in jit_func.used_global_vals.items():
        try:
            values.append(_canonical_global(value))
        except ValueError:
            raise UnsupportedKernel(
                f"intj: global variable {name!r} holds a {type(value).__qualname__} "
                f"({value!r}) outside the supported types for globals "
                "(supported: tl.constexpr, int, float, bool, str, None, tl.dtype, "
                "enum members, classes, and tuples of these)"
            ) from None
        current = scope.get(name, missing)
        if current != value:
            raise RuntimeError(
                f"Global variable {name} has changed since we compiled this kernel, "
                f"from {value} to {current}"
            )
    return tuple(values)


def _cache_key_fields(
    annotation: CanonicalAnnotation,
) -> tuple[CacheKeyField, ...]:
    """Returns the unplaced key fields `annotation` contributes to the spec key."""
    if annotation.dynamic or annotation.baked_value:
        return ()
    types = annotation.types
    if annotation.kind == "constexpr":
        if annotation.power_of_two_or_zero:
            return (CacheKeyField("payload", 1),)
        descriptor = types is None or len(types) > 1
        width = 8 if types is None else max(key_bytes(ty) for ty in types)
        return ((CacheKeyField("descriptor", 1),) if descriptor else ()) + (
            (CacheKeyField("payload", width),) if width else ()
        )
    descriptor = (
        types is None
        or len(types) > 1
        # A RUNTIME fact applies to at least one allowed type.
        or any(mode is Spec.RUNTIME for _, mode in annotation.fact_modes())
    )
    return (CacheKeyField("descriptor", 1),) if descriptor else ()


def _dynamic_key_fields(name: str) -> tuple[CacheKeyField, ...]:
    """Returns one dynamic value's key fields: a kind byte and 8 value bytes.

    `name` picks nothing here; the invariant
    tests' mutation checks drop one value's fields by name.
    """
    del name
    return (CacheKeyField("exact_kind", 1), CacheKeyField("exact", 8))


def _object_capable(annotation: CanonicalAnnotation) -> bool:
    """Returns whether a public parameter with `annotation` takes objects.

    A constexpr keyed by descriptor + 8-byte payload does: str, tl.dtype and
    JIT functions key as INTJ_B_CX_OBJECT plus an id.
    """
    return (
        annotation.kind == "constexpr"
        and annotation.types is None
        and not annotation.power_of_two_or_zero
    )


@dataclasses.dataclass(frozen=True)
class _Placement:
    """Where `_layout_fields` put each key field.

    Attributes:
        fields: `(parameter index, placed field)` pairs, in the input order.
        device_offset: The byte offset of the device slot.
        nwords: The spec-key length, in uint64 words.
    """

    fields: tuple[tuple[int, CacheKeyField], ...]
    device_offset: int
    nwords: int


def _layout_fields(fields: tuple[tuple[int, CacheKeyField], ...]) -> _Placement:
    """Places `fields` in the key, widest first, then the device slot."""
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
    return _Placement(placed, device_offset, (offset + 7) // 8)


def call_layout(resolved: Sequence[ResolvedParam]) -> tuple[RenderParam, ...]:
    """Numbers the parameters in the public call and gives each object one a memo.

    Places no key field: `key_layout` does, once the whole key is known.
    """
    params: list[RenderParam] = []
    call_index = 0
    memo = 0
    for p in resolved:
        annotation = p.annotation
        public = not annotation.baked_value and not annotation.dynamic
        slot = None
        if public and _object_capable(annotation):
            slot, memo = memo, memo + 1
        params.append(
            RenderParam(
                p.name, p.index, call_index if public else None, annotation, slot
            )
        )
        if public:
            call_index += 1
    return tuple(params)


@dataclasses.dataclass(frozen=True)
class KeyLayout:
    """The placement of every field in a launcher's spec key.

    Attributes:
        params: The call layout's parameters, their key fields placed.
        device_offset: The byte offset of the device slot.
        nwords: The spec-key length, in uint64 words.
        dynamic: The dynamic values' slots, in call order.
    """

    params: tuple[RenderParam, ...]
    device_offset: int
    nwords: int
    dynamic: tuple[DynamicSlot, ...]


def key_layout(
    call: Sequence[RenderParam],
    dynamic: Sequence[str] = (),
) -> KeyLayout:
    """Places the key fields of `call` and of its dynamic values.

    A dynamic value is keyed by its exact value, and its memo follows the
    parameters'.
    """
    fields = tuple(
        (p.index, field) for p in call for field in _cache_key_fields(p.annotation)
    )
    fields += tuple(
        (-1 - j, field)
        for j, name in enumerate(dynamic)
        for field in _dynamic_key_fields(name)
    )
    placement = _layout_fields(fields)
    params = tuple(
        dataclasses.replace(
            p,
            key_fields=tuple(
                sorted(
                    (f for index, f in placement.fields if index == p.index),
                    key=lambda f: f.offset,
                )
            ),
        )
        for p in call
    )
    placed = {
        (index, field.kind): field.offset
        for index, field in placement.fields
        if index < 0
    }
    memo = sum(p.memo is not None for p in call)
    slots = tuple(
        DynamicSlot(
            name,
            placed.get((-1 - j, "exact")),
            placed.get((-1 - j, "exact_kind")),
            memo + j,
        )
        for j, name in enumerate(dynamic)
    )
    return KeyLayout(params, placement.device_offset, placement.nwords, slots)
