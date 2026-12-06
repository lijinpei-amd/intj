"""Make the C launcher for a `@triton.jit` kernel; `intj.render` renders and builds it."""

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
from .compiler import KernelCompiler
from .compiler import override_compile as override_compile
from .errors import UnsupportedKernel as UnsupportedKernel
from .options import OPTION_FIELDS, MakeLauncherKwargs, MakeLauncherOptions
from .render import module as render_module
from .render.build import compiler_path
from .render.plan import RenderPlan, build_plan

# triton and torch ship no type information, so everything reaching into them is
# typed `Any` on purpose.
JitFunction = Any

if TYPE_CHECKING:
    from typing_extensions import Unpack


def _delayed_keywords(delayed: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    values = delayed()
    if not isinstance(values, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]  # user code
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
    """Returns `option` with `delayed` called and its keywords replacing the others."""
    if option.delayed is None:
        return option
    return dataclasses.replace(
        option, **_delayed_keywords(option.delayed), delayed=None
    )


class LauncherState:
    """The state bound to a launcher, accessible as `launch.__self__`.

    The launcher's entry is a build shim until its first call
    succeeds, then the rendered launch.  This object holds that entry, the
    options and, once built, the module's per-launcher state. The C base
    (`_intj_launcher_base._CLauncherState`) defines the `c_*` properties and
    `_c_*` methods. It runs `_build_body` on the first call. `check()` and
    `_resolve_delayed()` run under its build lock through `_c_locked`.
    """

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
        def _c_set_options(self, options: MakeLauncherOptions, /) -> None: ...

    @property
    def options(self) -> MakeLauncherOptions:
        """The launcher's options; once built, the resolved ones (`delayed` None)."""
        return self.c_options

    def check(self) -> None:
        """Runs every check the first call would, without building or storing anything.

        Calls `options.delayed` if set; the first call calls it again.  Does
        nothing once built.
        """
        if not self.c_built:
            self._c_locked(self._dry_run)

    def build(self) -> types.ModuleType:
        """Builds now if the first call has not, and returns the rendered module."""
        return self._c_build()

    def spec_key(self, *args: object) -> tuple[bytes, int]:
        """Returns `(key bytes, nparams)` for `(device, *dynamic, *public_args)`.

        Builds first.
        """
        return self._c_spec_key(*args)

    def _resolve_delayed(self) -> None:
        """Calls `delayed` now and applies its keywords in place.

        Does nothing when there is no `delayed`. A built launcher's options
        are already resolved.
        """

        def resolve() -> MakeLauncherOptions | None:
            old = self.c_options
            if old.delayed is None:
                return None
            self._c_set_options(_resolved(old))
            # Keep the old options alive until _c_locked releases the lock.
            return old

        self._c_locked(resolve)

    def resolve_delayed(self) -> Launcher:
        """Returns a new unbuilt launcher with `delayed` resolved."""
        launcher = _new_launch_function(self.c_options)
        launcher.__self__._resolve_delayed()
        return launcher

    def _dry_run(self) -> None:
        # check()'s body, under the build lock: a first call may have built it since
        if not self.c_built:
            build_plan(_resolved(self.c_options))

    def _build_body(self) -> tuple[int, MakeLauncherOptions, bytes]:
        """Builds this launcher and returns the entry, options and doc to publish.

        `_intj_launcher_base` calls it by name, under the build lock.

        Resolves `delayed`, checks (`build_plan`, as `check()` does), then
        queries the target, renders, compiles, loads, and fills this
        launcher's state block. Returns the rendered entry's address, the
        resolved options and the signature bytes, for
        `_intj_launcher_base` to publish and swap in; if anything fails after
        the state block is filled, `_intj_launcher_base` releases it, so the
        next call builds again.

        `build_plan` refuses `TRITON_INTERPRET=1`. Once this call succeeds the
        swapped-in entry never reads the knob again, so a launcher built with
        the interpreter off keeps launching if it is turned on later.
        """
        option = _resolved(self.c_options)
        b = build_plan(option)
        module = render_module._build_module(  # pyright: ignore[reportPrivateUsage]  # renderer's build entry
            option, b, _stub()
        )
        grid_py = (
            (b.grid.fn, tuple(p.value for p in b.baked_params))
            if b.grid.mode == "py"
            else ()
        )
        state = self._new_compile_state(option, b)
        address = module._C_init(self, _Interner(), *grid_py)
        self._compile_state = state
        return address, option, b.doc

    def _new_compile_state(
        self, option: MakeLauncherOptions, b: RenderPlan
    ) -> KernelCompiler:
        """Returns the Python compile state stored after initialization succeeds."""
        return KernelCompiler.for_build(option, b)

    def _compile_miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        /,
        *args: Any,
        ranges: Mapping[int, bool] | None = None,
    ) -> Any:
        """Returns the record for C to launch on a cache miss.

        `args` are the dynamic values, then the public kernel arguments.
        `ranges`, passed when `PTR_RANGE` is keyed, are the
        pointer ranges the key measured, by parameter index.
        """
        return self._compile_state.miss(keyblob, nparams, device, *args, ranges=ranges)


class Launcher(Protocol):
    """A C launch function with its state bound as `__self__`."""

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


#: make_launcher's "no kernel given" default: a positional None is an error, not
#: the decorator-factory form (an optional kernel whose import failed).
_NO_KERNEL: Any = object()


def make_launcher(
    jit_func: JitFunction = _NO_KERNEL,
    /,
    *,
    delayed: Callable[[], Mapping[str, Any]] | None = None,
    **kwargs: Unpack[MakeLauncherKwargs],
) -> Any:
    """Returns a fast launcher for `jit_func`, checked and built on first use.

    Called without `jit_func` (keyword arguments only), this is a decorator
    factory instead: `make_launcher(grid_cpp=grid)(kernel)` builds the same
    launcher `make_launcher(kernel, grid_cpp=grid)` would, so a kernel can be
    decorated directly:

        @intj.make_launcher(grid_cpp=grid)
        @triton.jit
        def k(...): ...

    Decoration records a `MakeLauncherOptions` instance and defers kernel
    checks, GPU access, and the torch import. Until one succeeds in this
    process, a call also imports triton and loads `_intj_launcher_base`,
    the C base every launcher uses,
    which can fail (see Raises); only the Triton refusal is remembered, and any
    other failure there is retried on the next call.  `k.__self__.check()`
    runs every other check now; otherwise the first call does, then builds the
    module (see docs/Usage.md, "Build on first call").

    The returned callable is a C function:

        launcher(device, stream, grid, arg0, arg1, ...)

    `device` is a device index in `[0, 256)` -- one byte of the spec key holds
    it -- and `stream` is a raw stream handle (both ints). The default `grid`
    is an int or a tuple/list of up to 3 ints. Declared `dynamic_options`
    values follow the grid controls. The remaining call arguments are the
    kernel's public parameters, positionally, in declaration order.
    Parameters baked with `Param(value=...)` are omitted.

    Args:
        jit_func: A `@triton.jit` kernel; `check()` refuses one wrapped in
            `triton.autotune` or `triton.heuristics`. Omit it for the
            decorator factory form.
        options: Triton compile options (`num_warps`, `num_stages`, ...)
            baked into every launch. One naming a `tl.constexpr` parameter
            bakes that parameter.
        dynamic_options: Compile options and `knobs.<group>.<name>` paths
            passed per call, right after the grid controls, and keyed. One
            naming a `tl.constexpr` parameter passes that parameter here
            instead of among the kernel arguments.
        grid_arg_num: Take that many (1, 2 or 3) separate grid dimensions
            instead of `grid`.
        grid_cpp: An annotated def computing the grid in the extension from
            same-name JIT inputs and keyword-only extra inputs.
        grid_py: A callable given a fresh dict of JIT inputs on every launch,
            returning the grid. `grid_arg_num`, `grid_cpp` and `grid_py` are
            mutually exclusive.
        annotations: Parameter name -> `Param`: types, specialization facts
            (`param_spec`), and baked values.
        spec_default: The behavior of every fact that neither Triton's
            `do_not_specialize*`, a Triton type nor a `Param.param_spec` entry
            decides: `RUNTIME` (the default) or `NEVER`.
        no_gpu: Decode and cache on the host without compiling or launching a
            GPU kernel.
        verify_annotation: Check declared types, ranges and assumed facts;
            otherwise these are caller promises.
        return_compiled: Return the cached Triton CompiledKernel after a
            successful launch, including on a zero-volume grid. Requires GPU
            mode.
        assume_constant_globals: Accept a kernel that reads global variables.
            Checks and builds compare recorded values with Triton's snapshot.
            The caller promises those values stay constant during launches.
        ndebug: Compile the module with `NDEBUG` defined, so `assert()` in
            CPython's headers and intj's runtime is compiled out. False keeps
            them live, for debugging; it builds a separate module.
        delayed: A function of no arguments returning more of these
            keywords, as a mapping; they replace the ones passed here. Each
            launcher calls it on its first call (and on every `check()`
            before that); its exception propagates and is retried on the
            next call.

    Returns:
        A `Launcher` whose `__self__` is its `LauncherState`, which provides
        `check()` and `resolve_delayed()`. Without `jit_func`, a decorator
        that makes one.

    Raises:
        TypeError: A None kernel, an unknown keyword, or a `delayed` that is
            not callable.
        UnsupportedKernel: Triton is missing or older than 3.7, checked once
            per process: every later call raises the same refusal.  Or the
            host compiler failed to build `_intj_launcher_base`.
        ImportError: Importing an installed triton failed: a broken install,
            such as a missing dependency or extension module.
        RuntimeError: Triton finds no host C compiler.
        OSError: The C launcher base's build directory cannot be created.
    """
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


def _over_stub(
    base: type[LauncherState], stub: types.ModuleType
) -> type[LauncherState]:
    # Only the concrete class adds storage: both bases must remain layout-compatible.
    return cast(
        "type[LauncherState]",
        type(
            base.__name__,
            (base, stub._CLauncherState),
            {"__slots__": ("_compile_state",), "__module__": base.__module__},
        ),
    )


def _stub_and_type() -> tuple[types.ModuleType, type[LauncherState]]:
    """Returns the C base module and the concrete `LauncherState` type.

    Loaded beside the modules intj renders, once, under a lock: a second load
    has its own `_CLauncherState`, and `_C_new_launcher` requires a subtype
    from the same load.
    """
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
                loaded = _stub_loaded = (stub, _over_stub(LauncherState, stub))
    return loaded


def _stub() -> types.ModuleType:
    return _stub_and_type()[0]


def module_of(launcher: Callable[..., Any]) -> types.ModuleType:
    """Returns the rendered module behind `launcher`, building it if needed.

    Builds now if the launcher's first call has not.  For tests and debugging;
    `k.__self__.spec_key(...)` builds the same way.
    """
    return getattr(launcher, "__self__").build()


class _Interner:
    """One launcher's object values -> small ids, by canonical value.

    Per launcher, like its kernel cache: an id means one value within one
    launcher and nothing outside it.  Ids live for the process and never enter
    a `RenderKey`.  A JIT function's `cache_key` is read once, when its object
    is first seen, as triton does.  New ids are taken under this table's own
    lock rather than the launcher's C write lock: same effect, and the C side
    never holds a lock while calling Python.

    C asks this table only on a miss in its own object table, which keys
    what it has already answered: a str by content, an instance of
    `dtype_type` by its `name`, anything else by identity.
    """

    def __init__(self) -> None:
        _imports.ensure_triton_imported()
        self._ids: dict[tuple[object, ...], int] = {}
        self._lock = threading.Lock()
        self.dtype_type: type = _imports.tl.dtype  # read once by _C_init

    def __call__(self, value: object) -> int | None:
        try:
            canonical = canonical_value(value)
        except ValueError:
            return None  # C raises the TypeError, naming the parameter
        found = self._ids.get(canonical)
        if found is None:
            with self._lock:  # two new values must not both take len(_ids)
                found = self._ids.setdefault(canonical, len(self._ids))
        return found
