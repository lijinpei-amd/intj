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

from . import _imports
from .annotation import (
    Arg,
    ResolvedParam,
    Spec,
    canonical_value,
    check_signature,
    resolve_annotations,
)
from .kernel_view import kernel_view
from .compile_options import (
    FORBIDDEN_OPTIONS,
    KNOB_OVERWRITES,
    KNOBS,
    live_knobs,
    refuse_compile_hooks,
)
from .errors import UnsupportedKernel
from .options import MakeLauncherOption
from .render.build import require_cxx_toolchain
from .render.key import Param
from .specialization import KeyLayout, call_layout, key_layout

if TYPE_CHECKING:
    from .grid import GridCode

# triton ships no type information
JitFunction = Any


class ClassGlobalWarning(RuntimeWarning):
    """A class global keyed by its qualified name, so replacing it goes undetected.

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
class BuildPlan:
    """Everything a build needs from a resolved `MakeLauncherOption`.

    `build_plan` returns it; nothing stores it beyond one build or `check()`.
    The target is not here: reading it is a GPU query, made by the build.
    """

    option: MakeLauncherOption  # `delayed` already called
    jit_func: JitFunction  # checked
    params: tuple[ResolvedParam, ...]  # merged, dynamic ones marked
    layout: KeyLayout  # `params` numbered in the call, key fields placed
    compile_options: tuple[tuple[str, Any], ...]  # `options=`, checked and sorted
    #: `options=` naming a tl.constexpr parameter: baked, and only checked to
    #: be a compile option once the target is known
    baked_options: tuple[str, ...]
    dynamic: tuple[str, ...]  # `dynamic_options`, in call order
    #: the live knobs but the declared ones; None under no_gpu
    knob_values: Mapping[str, object] | None
    global_values: tuple[tuple[str, str, tuple[object, ...]], ...]
    grid: Grid
    doc: bytes  # the launcher's `__text_signature__`


def build_plan(option: MakeLauncherOption) -> BuildPlan:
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

    Warns:
        ClassGlobalWarning: `assume_constant_globals=True` keyed a class
            global by its qualified name.
    """
    assert option.delayed is None, "resolve delayed first"
    dynamic = _check_values(option)
    kernel = _checked_kernel(option)
    options = dict(sorted((option.options or {}).items()))
    kernel = _check_kernel(kernel, options, option.assume_constant_globals)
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
    return BuildPlan(
        option=option,
        jit_func=kernel,
        params=resolved,
        layout=layout,
        compile_options=tuple(options.items()),
        baked_options=tuple(baked_options),
        dynamic=dynamic,
        knob_values=knob_values,
        global_values=global_values,
        grid=grid,
        doc=doc,
    )


def _check_values(option: MakeLauncherOption) -> tuple[str, ...]:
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
            if type(arg) is not Arg:
                raise TypeError(
                    f"intj: annotations[{name!r}] must be an Arg, got {arg!r}"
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


def _checked_kernel(option: MakeLauncherOption) -> JitFunction:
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
            "(CPython 3.10 to 3.14); add it to `_PYTHONS` in intj/plan.py once "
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
    # before anything reads Triton's constexpr classification of the signature;
    # a non-JIT callable is refused by `_check_kernel`
    if isinstance(kernel, _imports.JITFunction):
        check_signature(kernel)
        # what the dependency walk, the build and the compiler all read
        kernel = kernel_view(kernel, option.assume_constant_globals)
    return kernel


def _annotate(
    option: MakeLauncherOption,
    kernel: JitFunction,
    baked_options: Mapping[str, Any],
) -> tuple[ResolvedParam, ...]:
    """Returns the kernel's merged annotations.

    `baked_options` bake their parameters as `Arg(value=...)` would.
    """
    annotations = option.annotations
    if baked_options:
        annotations = {
            **(annotations or {}),
            **{n: Arg(value=v) for n, v in baked_options.items()},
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
    twice = (
        sorted(set(baked) & set(cast("Mapping[str, object]", annotations)))
        if isinstance(annotations, Mapping)
        else []
    )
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
    option: MakeLauncherOption,
    resolved: tuple[ResolvedParam, ...],
    numbered: tuple[Param, ...],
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
    from .grid import GridError, compile_grid

    try:
        code = compile_grid(
            option.grid_cpp,
            numbered,
            {p.index: p.baked for p in resolved if p.annotation.baked_value},
            dynamic,
        )
    except GridError as error:
        raise UnsupportedKernel(f"intj: {error}") from error
    return Grid("cpp", code=code, fn=option.grid_cpp)


def _warn_unverifiable(
    kernel: JitFunction,
    global_values: tuple[tuple[str, str, tuple[object, ...]], ...],
) -> None:
    classes = sorted(
        {".".join(c[1:]) for _, _, v in global_values for c in _class_globals(v)}
    )
    if classes:
        _warn(
            f"intj: {kernel.fn.__qualname__} reads class global(s) {classes}; intj "
            "keys a class by its qualified name and will not detect if it is "
            "replaced (assume_constant_globals=True)",
            ClassGlobalWarning,
        )


def _launch_doc(
    params: Sequence[Param],
    grid: Grid,
    dynamic: Sequence[str] = (),
) -> bytes:
    """Returns the launcher's `__text_signature__`.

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
    return (
        f"launch({', '.join(controls + extras + values + public)}, /)\n--\n\n".encode()
    )


_PACKAGE = os.path.dirname(__file__) + os.sep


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
    assume_constant_globals: bool = False,
) -> JitFunction:
    """Returns `jit_func` once it is a kernel intj can launch.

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
    jit_func.cache_key  # populates used_global_vals
    if jit_func.used_global_vals and not assume_constant_globals:
        names = sorted({name for name, _ in jit_func.used_global_vals})
        raise UnsupportedKernel(
            f"intj: kernel reads global variable(s) {names}, which intj cannot revalidate; "
            "pass them as arguments instead, or promise they never change with "
            "assume_constant_globals=True"
        )
    views = getattr(jit_func, "intj_views", None)
    if views is not None and not assume_constant_globals:
        from .kernel_view import _dynamic_message, dynamic_constexpr_reads  # pyright: ignore[reportPrivateUsage]  # one refusal text

        for name, reads in dynamic_constexpr_reads(views):
            raise UnsupportedKernel(_dynamic_message(name, reads))
    for key in FORBIDDEN_OPTIONS:
        if key in options:
            raise UnsupportedKernel(f"intj: option {key!r} is not allowed")
    return jit_func


def _canonical_global(value: object) -> tuple[object, ...]:
    """Canonicalizes one global's value for the `RenderKey`.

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
        # like a JIT callee, by qualified name: the kernel's cache_key already
        # holds the source using it, and replacing the class is the caller's
        # promise not to (ClassGlobalWarning says so)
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


def _global_values(
    jit_func: JitFunction,
) -> tuple[tuple[str, str, tuple[object, ...]], ...]:
    """Returns the globals `jit_func` reads, canonicalized for the `RenderKey`.

    The values are triton's snapshot from when it first computed `cache_key`.

    Raises:
        UnsupportedKernel: A global's value cannot be canonicalized.
    """
    values: list[tuple[str, str, tuple[object, ...]]] = []
    for (name, _), (value, scope) in jit_func.used_global_vals.items():
        try:
            canonical = _canonical_global(value)
        except ValueError:
            raise UnsupportedKernel(
                f"intj: global variable {name!r} holds a {type(value).__qualname__} "
                f"({value!r}), which intj cannot canonicalize into a module key "
                "(supported: tl.constexpr, int, float, bool, str, None, tl.dtype, "
                "enum members, classes, and tuples of these)"
            ) from None
        values.append((name, str(scope.get("__name__", "")), canonical))
    return tuple(sorted(values, key=lambda item: (item[0], item[1])))
