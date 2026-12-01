"""intj's own view of a JIT function: what `check()`'s dependency walk and the build read.

Triton walks a kernel's dependencies through each callee's own cached
`cache_key`, and Triton 3.7 merges a callee's globals before it walks the
callee, so a cold callee contributes none. A failed walk also leaves its
recursion placeholder as the function's hash, and the next walk then reads no
globals from it.

So `check()` never walks the user's objects. It makes a fresh view of the
kernel, and of each JIT function the kernel reaches: a copy with its own hash
and globals, whose `cache_key` is Triton's own code. The walk looks names up as
the compiler does (a closure shadows the module), records a `module.attr` read
as a global of that module, and walks each callee through its view, the
callee's key before its globals. A view's signature is checked first for the
`typing.Optional` and `typing.Union` hints Triton's walk refuses
(`annotation.typing_union_hints`).

The globals this walk records are all intj's global policy covers. A compile is
Triton's own, on the kernel's view, under Triton's identity: what codegen reads
beyond the walk is neither refused nor keyed, as in native Triton.
"""

from __future__ import annotations

import ast
import threading
import types
from collections.abc import Mapping
from typing import Any, cast

from . import _imports
from .annotation import resolve_dotted, typing_union_hints
from .errors import UnsupportedKernel


def kernel_view(jit_func: Any) -> Any:
    """Returns a fresh intj view of `jit_func`, and of each JIT function it reaches."""
    return _Views().of(jit_func)


class _Views:
    """The views of one kernel and of the JIT functions it reaches, made once each."""

    def __init__(self) -> None:
        # by id; the original is kept alive with its view, so no id is reused
        self._made: dict[int, tuple[Any, Any]] = {}

    def of(self, func: Any) -> Any:
        if type(func) in _VIEW_CLASSES.values():
            return func
        made = self._made.get(id(func))
        if made is not None:
            return made[1]
        hints = typing_union_hints(func)
        if hints:
            raise UnsupportedKernel(
                f"intj: {func.__module__}.{func.__qualname__} has the annotation(s) "
                f"{hints}, naming typing.Optional or typing.Union, which Triton's "
                "dependency walk refuses; write `torch.Tensor | None` instead"
            )
        view = object.__new__(_view_class(type(func)))
        view.__dict__.update(func.__dict__)
        view.hash = None
        view.used_global_vals = {}
        # Triton's cache_key code takes `self._hash_lock` around its walk, and
        # Triton has no public way to give a copy its own: shared, the view's
        # walk would hold off the user's object's own Triton use meanwhile
        view._hash_lock = threading.RLock()  # pyright: ignore[reportPrivateUsage]  # Triton's walk lock
        view.intj_views = self
        self._made[id(func)] = (func, view)
        return view


_VIEW_CLASSES: dict[type, type] = {}


#: makes each view class, and the finder, once
_VIEW_LOCK = threading.Lock()


def _view_class(base: type) -> type:
    with _VIEW_LOCK:
        view_class = _VIEW_CLASSES.get(base)
        if view_class is None:
            view_class = _VIEW_CLASSES[base] = _make_view_class(base)
    return view_class


def _make_view_class(base: type) -> type:
    getter = _copy(
        _imports.JITCallable.cache_key.fget, DependenciesFinder=_view_finder()
    )

    def cache_key(self: Any) -> str:
        outer = getattr(_WALK, "views", None)
        _WALK.views = self.intj_views
        try:
            return cast(str, getter(self))
        finally:
            _WALK.views = outer

    return type(
        base.__name__,
        (base,),
        {
            "__module__": base.__module__,
            "__doc__": "An intj view: see `intj.kernel_view`.",
            "cache_key": property(cache_key),
        },
    )


#: the `_Views` of the walk running on this thread
_WALK = threading.local()


def _copy(func: Any, **names: object) -> Any:
    """Returns a copy of Triton's `func` that reads `names` in place of its globals.

    The same code object: only the names it looks up are rebound, for this copy.
    """
    missing = set(names) - set(func.__code__.co_names)
    if missing:
        raise UnsupportedKernel(
            f"intj: this Triton's {func.__qualname__} reads none of {sorted(missing)}; "
            "intj cannot check through its kernel view"
        )
    return _with_globals(func, {**func.__globals__, **names})


def _with_globals(func: Any, scope: dict[str, Any]) -> Any:
    copied = types.FunctionType(
        func.__code__, scope, func.__name__, func.__defaults__, func.__closure__
    )
    copied.__kwdefaults__ = func.__kwdefaults__
    copied.__qualname__ = func.__qualname__
    return copied


class _Lexical:
    """A function's globals with its closure's names in front, as codegen reads them."""

    def __init__(self, scope: Any, nonlocals: dict[str, object]) -> None:
        self._scope = scope
        self._nonlocals = nonlocals

    def get(self, name: str, default: object = None) -> object:
        return self.holder(name).get(name, default)

    def holder(self, name: str) -> Any:
        return self._nonlocals if name in self._nonlocals else self._scope


def _view_finder() -> type:
    """Returns Triton's `DependenciesFinder`, walking each callee through its view.

    Made under `_VIEW_LOCK`, by `_make_view_class`.
    """
    if _FINDER:
        return _FINDER[0]

    class _ViewFinder(_imports.DependenciesFinder):
        def __init__(self, name: str, globals: Any, nonlocals: Any, src: str) -> None:
            super().__init__(name=name, globals=globals, nonlocals=nonlocals, src=src)
            if nonlocals:  # codegen's capture scope: the closure shadows the module
                self.globals = _Lexical(globals, nonlocals)
            self.attributes: list[ast.Attribute] = []

        def visit_Attribute(self, node: ast.Attribute) -> Any:
            self.attributes.append(node)
            try:
                return super().visit_Attribute(node)
            finally:
                self.attributes.pop()

        def record_reference(
            self, val: Any, var_dict: Any = None, name: str | None = None
        ) -> None:
            # a reference is Triton's under the dict that holds the name, as
            # Triton records it: a global shared with a callee is one entry
            if isinstance(var_dict, _Lexical):
                var_dict = var_dict.holder(cast(str, name))
            elif var_dict is None and self.attributes:
                # `module.attr`, which Triton records under no dict: a global
                # of that module, for the refusal and the hash alike
                node = self.attributes[-1]
                # `resolve_dotted` reads only `.get`, which `_Lexical` has
                scope = cast("Mapping[str, object]", self.globals)
                owner = resolve_dotted(node.value, scope)
                if issubclass(type(owner), types.ModuleType):
                    var_dict, name = vars(owner), node.attr
                    # one classification with codegen's (`_kind`): a class
                    # selects, and `None` is a datum Triton's walk skips
                    if _kind(val) == "selector" and isinstance(val, type):
                        if not getattr(val, "__triton_aggregate__", False):
                            return
                    if val is None and not getattr(
                        self, "visiting_arg_default_value", False
                    ):
                        self.used_global_vals[(name, id(var_dict))] = (None, var_dict)
                        return
            super().record_reference(val, var_dict, name)

        def _update_hash(self, func: Any) -> None:
            views: _Views = _WALK.views
            # a bound constexpr_function's key is its function's
            view = views.of(func if hasattr(func, "fn") else func.__func__)
            view.cache_key  # walked before Triton 3.7 merges its globals
            super()._update_hash(view)  # pyright: ignore[reportPrivateUsage]  # Triton's own merge and hash

    _FINDER.append(_ViewFinder)
    return _ViewFinder


_FINDER: list[type] = []


def _kind(value: object) -> str:
    # one classification for every read: a namespace, a JIT function (the
    # walk's or the callee check's), a selector (a class or a callable), or a
    # datum (`None` included)
    if issubclass(type(value), types.ModuleType):
        return "namespace"
    if issubclass(type(value), _imports.JITCallable):
        return "jit"
    if isinstance(value, type) or (
        callable(value) and not isinstance(value, _imports.tl.constexpr)
    ):
        return "selector"
    return "data"
