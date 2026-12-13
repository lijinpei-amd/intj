from __future__ import annotations

import dataclasses
import functools
import threading
import types
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast, overload

from . import _imports, launcher_base
from .annotation import canonical_value
from .compile_options import build_compile_options
from .compiler import KernelCompiler
from .compiler import override_compile as override_compile
from .errors import UnsupportedKernel as UnsupportedKernel
from .options import OPTION_FIELDS, MakeLauncherKwargs, MakeLauncherOptions
from .render import module as render_module
from .render.build import compiler_path
from .render.plan import RenderPlan, build_plan
from .scalar_types import dtype_index_table

JitFunction = Any

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from .compile_options import CompileOptionsPlan


def _delayed_keywords(delayed: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    values = delayed()
    if not isinstance(values, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(
            "intj: delayed must return a mapping of make_launcher keywords, "
            f"got {type(values).__name__}"
        )
    values = cast("Mapping[object, object]", values)
    unknown = sorted(
        repr(k) for k in values if type(k) is not str or k not in OPTION_FIELDS
    )
    if unknown:
        raise TypeError(
            "intj: delayed returned unknown make_launcher keyword(s) "
            f"[{', '.join(unknown)}]"
        )
    return cast("dict[str, Any]", dict(values))


def _resolved(option: MakeLauncherOptions) -> MakeLauncherOptions:
    if option.delayed is None:
        return option
    return dataclasses.replace(
        option, **_delayed_keywords(option.delayed), delayed=None
    )


class LauncherState:
    __slots__ = ()

    if TYPE_CHECKING:
        _compile_state: KernelCompiler

        @property
        def c_options(self) -> MakeLauncherOptions: ...
        @property
        def c_module(self) -> types.ModuleType | None: ...
        @property
        def c_built(self) -> bool: ...
        def _c_build(self) -> types.ModuleType: ...
        def _c_spec_key(self, *args: object) -> tuple[bytes, int]: ...
        def _c_locked(self, fn: Callable[[], object], /) -> object: ...

    @property
    def options(self) -> MakeLauncherOptions:
        return self.c_options

    def check(self) -> None:
        if not self.c_built:
            self._c_locked(self._dry_run)

    def build(self) -> types.ModuleType:
        return self._c_build()

    def spec_key(self, *args: object) -> tuple[bytes, int]:
        return self._c_spec_key(*args)

    def resolve_delayed(self) -> Launcher:
        return _new_launch_function(_resolved(self.c_options))

    def _dry_run(self) -> None:
        if not self.c_built:
            build_plan(_resolved(self.c_options))

    def _build_body(self) -> tuple[int, MakeLauncherOptions, bytes]:
        option = _resolved(self.c_options)
        # Both planners read the mappings copied by MakeLauncherOptions.
        planning_option = dataclasses.replace(option)
        b = build_plan(planning_option)
        compile_options = build_compile_options(planning_option)
        stub = _stub()
        module = render_module._build_module(  # pyright: ignore[reportPrivateUsage]
            option, b, compile_options, stub
        )
        grid_py = (
            (b.grid.fn, tuple(p.value for p in b.baked_params))
            if b.grid.mode == "py"
            else ()
        )
        state = self._new_compile_state(option, b, compile_options)
        address = module._C_init(
            self, stub._CLauncherState, dtype_index_table(), _Interner(), *grid_py
        )
        self._compile_state = state
        return address, option, b.doc

    def _new_compile_state(
        self,
        option: MakeLauncherOptions,
        b: RenderPlan,
        compile_options: CompileOptionsPlan,
    ) -> KernelCompiler:
        return KernelCompiler.for_build(option, b, compile_options)

    def _compile_miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        /,
        *args: Any,
    ) -> Any:
        return self._compile_state.miss(keyblob, nparams, device, *args)


class Launcher(Protocol):
    @property
    def __self__(self) -> LauncherState: ...
    def __call__(self, *args: Any) -> Any: ...


def _new_launch_function(options: MakeLauncherOptions) -> Launcher:
    stub, plain = _stub_and_type()
    return stub._C_new_launcher(plain, options)


@overload
def make_launcher(
    jit_func: JitFunction,
    /,
    *,
    delayed: Callable[[], Mapping[str, Any]] | None = None,
    **kwargs: Unpack[MakeLauncherKwargs],
) -> Launcher: ...


@overload
def make_launcher(
    *,
    delayed: Callable[[], Mapping[str, Any]] | None = None,
    **kwargs: Unpack[MakeLauncherKwargs],
) -> Callable[[JitFunction], Launcher]: ...


_NO_KERNEL: Any = object()


def make_launcher(
    jit_func: JitFunction = _NO_KERNEL,
    /,
    *,
    delayed: Callable[[], Mapping[str, Any]] | None = None,
    **kwargs: Unpack[MakeLauncherKwargs],
) -> Any:
    unknown = kwargs.keys() - OPTION_FIELDS
    if unknown:
        raise TypeError(
            "intj: make_launcher() got unexpected keyword argument(s) "
            f"{sorted(unknown)}"
        )
    if delayed is not None and not callable(delayed):
        raise TypeError("intj: delayed must be None or a callable taking no arguments")
    if jit_func is _NO_KERNEL:
        return functools.partial(make_launcher, delayed=delayed, **kwargs)
    if jit_func is None:
        raise TypeError("intj: make_launcher got None instead of a kernel")
    option = MakeLauncherOptions(jit_func, delayed=delayed, **kwargs)
    return _new_launch_function(option)


_stub_loaded: tuple[types.ModuleType, type[LauncherState]] | None = None
_STUB_LOCK = threading.Lock()


def _stub_and_type() -> tuple[types.ModuleType, type[LauncherState]]:
    global _stub_loaded
    loaded = _stub_loaded
    if loaded is None:
        with _STUB_LOCK:
            loaded = _stub_loaded
            if loaded is None:
                _imports.ensure_triton_imported()
                stub = launcher_base.load_stub(
                    Path(_imports.knobs.cache.get_triton_dir("intj")) / "launcher_base",
                    compiler_path("c"),
                )
                cls = cast(
                    "type[LauncherState]",
                    type(
                        LauncherState.__name__,
                        (LauncherState, stub._CLauncherState),
                        {
                            "__slots__": ("_compile_state",),
                            "__module__": LauncherState.__module__,
                        },
                    ),
                )
                loaded = _stub_loaded = (stub, cls)
    return loaded


def _stub() -> types.ModuleType:
    return _stub_and_type()[0]


def module_of(launcher: Callable[..., Any]) -> types.ModuleType:
    return getattr(launcher, "__self__").build()


class _Interner:
    def __init__(self) -> None:
        _imports.ensure_triton_imported()
        self._ids: dict[tuple[object, ...], int] = {}
        self._lock = threading.Lock()
        self.dtype_type: type = _imports.tl.dtype

    def __call__(self, value: object) -> int | None:
        try:
            canonical = canonical_value(value)
        except ValueError:
            return None
        found = self._ids.get(canonical)
        if found is None:
            with self._lock:
                found = self._ids.setdefault(canonical, len(self._ids))
        return found
