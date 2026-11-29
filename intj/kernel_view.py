"""intj's own view of a JIT function: what the dependency walk, the build and the compiler read.

Triton walks a kernel's dependencies through each callee's own cached
`cache_key`. That walk resolves every name in the source, annotations included,
and refuses `Optional` and `Union`. A failed walk leaves its recursion
placeholder as the callee's hash, and the next walk then reads no globals from
it. Triton 3.7 also merges a callee's globals before it walks the callee, so a
cold callee contributes none.

So intj never walks or compiles the user's objects. Each check makes a fresh
view of the kernel, and of each JIT function the kernel reaches:

- Its parameters ignore their tensor hints (`annotation.ignored_params`):
  `KernelParam`s, signature and AST alike.
- Its `cache_key` is Triton's own code. The walk looks names up as the compiler
  does (a closure shadows the module) and walks each callee through its view,
  the callee's key before its globals.

`ast_source_type()` compiles with Triton's own code generator. One invariant
bounds what changes: a function compiles differently from native Triton only if
the check walked it, which put its key in the hash and its globals under the
refusal. A callee the walk made a view of compiles from that view. Any other
callee (one reached through `getattr`, a local alias or an argument) compiles
as native Triton compiles it, so a tensor-hinted one fails as it does in Triton.
The values a kernel reads stay the user's objects: the capture scope is
Triton's, so a `constexpr_function` that compares a JIT function sees what
Triton shows it.
"""

from __future__ import annotations

import builtins
import functools
import inspect
import threading
import types
from typing import Any, cast

from . import _imports
from .annotation import ignored_params
from .errors import UnsupportedKernel


def kernel_view(jit_func: Any) -> Any:
    """Returns a fresh intj view of `jit_func`, and of each JIT function it reaches."""
    return _Views().of(jit_func)


class _Views:
    """The views of one kernel and of the JIT functions it reaches, made once each."""

    def __init__(self) -> None:
        # by id; the original is kept alive with its view, so no id is reused
        self._made: dict[int, tuple[Any, Any]] = {}

    def walked(self, func: Any) -> Any:
        """Returns the view the walk made of `func`, or None if it made none."""
        if type(func) in _VIEW_CLASSES.values():
            return func
        made = self._made.get(id(func))
        return None if made is None else made[1]

    def of(self, func: Any) -> Any:
        if type(func) in _VIEW_CLASSES.values():
            return func
        made = self._made.get(id(func))
        if made is not None:
            return made[1]
        view = object.__new__(_view_class(type(func)))
        view.__dict__.update(func.__dict__)
        view.hash = None
        view.used_global_vals = {}
        # Triton's cache_key code takes `self._hash_lock` around its walk, and
        # Triton has no public way to give a copy its own: shared, the view's
        # walk would hold off the user's object's own Triton use meanwhile
        view._hash_lock = threading.RLock()  # pyright: ignore[reportPrivateUsage]  # Triton's walk lock
        view.intj_views = self
        view.intj_ignored = ignored_params(func)
        if view.intj_ignored and hasattr(func, "params"):
            _drop_hints(view)
        self._made[id(func)] = (func, view)
        return view


def _drop_hints(view: Any) -> None:
    """Gives `view` parameters without the ignored annotations, as Triton reads them."""
    ignored: frozenset[str] = view.intj_ignored
    empty = inspect.Parameter.empty
    signature: inspect.Signature = view.signature
    view.signature = signature.replace(
        parameters=[
            p.replace(annotation=empty) if p.name in ignored else p
            for p in signature.parameters.values()
        ]
    )
    view.params = [
        _imports.KernelParam(
            p.num,
            signature.parameters[p.name].replace(annotation=empty),
            p.do_not_specialize,
            p.do_not_specialize_on_alignment,
        )
        if p.name in ignored
        else p
        for p in view.params
    ]
    view.constexprs = [p.num for p in view.params if p.is_constexpr]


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

    def parse(self: Any) -> Any:
        tree = base.parse(self)
        ignored: frozenset[str] = self.intj_ignored
        if ignored:
            args = tree.body[0].args
            for arg in (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                args.vararg,
                args.kwarg,
            ):
                if arg is not None and arg.arg in ignored:
                    arg.annotation = None
        return tree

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
            "parse": parse,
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
            "intj cannot check or compile through its kernel view"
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

        def record_reference(
            self, val: Any, var_dict: Any = None, name: str | None = None
        ) -> None:
            # a reference is Triton's under the dict that holds the name, as
            # Triton records it: a global shared with a callee is one entry
            if isinstance(var_dict, _Lexical):
                var_dict = var_dict.holder(cast(str, name))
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


@functools.cache
def ast_source_type(gluon: bool) -> type:
    """Returns the `ASTSource` (`GluonASTSource`) whose compile goes through the views.

    Its `make_ir` is Triton's, reading `_ast_to_ttir()` for `ast_to_ttir`.
    """
    base = _imports.ASTSource
    if gluon:
        # not cached with the rest: importing gluon costs ~35 ms
        from triton.experimental.gluon._runtime import GluonASTSource

        base = GluonASTSource
    make_ir = _importing(
        base.make_ir, _imports.code_generator(), ast_to_ttir=_ast_to_ttir()
    )
    return type(base.__name__, (base,), {"__module__": __name__, "make_ir": make_ir})


def _importing(func: Any, module: types.ModuleType, **names: object) -> Any:
    """Returns a copy of `func` whose `from <module> import ...` reads `names` first.

    Triton's `make_ir`s import `ast_to_ttir` in their body; only this copy's
    `__import__` is replaced, through its builtins.
    """
    redirected = types.ModuleType(module.__name__)
    redirected.__dict__.update(vars(module))
    redirected.__dict__.update(names)
    real = builtins.__import__

    def import_(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        imported = real(name, globals, locals, fromlist, level)
        return redirected if imported is module and fromlist else imported

    scope = {
        **func.__globals__,
        "__builtins__": {**vars(builtins), "__import__": import_},
    }
    return _with_globals(func, scope)


@functools.cache
def _ast_to_ttir() -> Any:
    """Returns Triton's `ast_to_ttir`, generating code with `_Generator`s."""
    code_generator = _imports.code_generator()
    base: Any = code_generator.CodeGenerator

    class _Builtins(dict):  # pyright: ignore[reportMissingTypeArgument]  # Triton's table
        # a JIT function is never a key: looking one up would hash it, which
        # walks the user's object through Triton's own cache_key
        def get(self, key: object, default: Any = None) -> Any:
            if isinstance(key, _imports.JITCallable):
                return default
            return super().get(key, default)

    class _Generator(base):
        statically_implemented_functions = _Builtins(
            base.statically_implemented_functions
        )

    call = _copy(base.call_JitFunction, CodeGenerator=_Generator)

    def call_JitFunction(self: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
        # a callee the check walked compiles from its view; any other compiles
        # as native Triton compiles it. The values the code reads stay the
        # user's objects.
        views: _Views | None = getattr(self.jit_fn, "intj_views", None)
        view = None if views is None else views.walked(fn)
        return call(self, fn if view is None else view, *args, **kwargs)

    _Generator.call_JitFunction = call_JitFunction
    return _copy(code_generator.ast_to_ttir, CodeGenerator=_Generator)
