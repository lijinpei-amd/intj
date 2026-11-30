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
as native Triton compiles it, and first meets Triton's own check on an
unstripped copy, so a tensor-hinted one fails as it does in Triton. The values
a kernel reads stay the user's objects: the capture scope is Triton's, so a
`constexpr_function` that compares a JIT function sees what Triton shows it.

The frontend runs before Triton's disk lookup, and records what it reads that
Triton's key does not cover:
- callees outside the walk;
- module attributes, read directly, through an alias, or by an invocation of
  `getattr`/`hasattr`;
- callee defaults written as expressions;
- a constant's JIT function used other than as a call's callee (compared,
  read, passed).

Any of these, a stripped hint or a global the walk recorded gives the compile an
identity of intj's own, which hashes the IR the frontend built: every call
binding, `noinline` and baked value is in it. Only a compile that records
nothing keeps Triton's identity, so every writer of a Triton cache group lowers
the same IR. Such a compile reuses a cached binary only if MLIR reads the group's
recorded IR as its own (`verified`).
"""

from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import importlib
import inspect
import operator
import os
import sys
import tempfile
import threading
import types
from collections.abc import Mapping
from typing import Any, cast

from . import _imports
from .annotation import ignored_params, resolve_dotted
from .errors import UnsupportedKernel


def kernel_view(jit_func: Any, assume_constant_globals: bool = False) -> Any:
    """Returns a fresh intj view of `jit_func`, and of each JIT function it reaches.

    `assume_constant_globals` is the launcher's promise, which also covers the
    globals of a callee only codegen selects (`ast_source_type`).
    """
    view = _Views().of(jit_func)
    view.intj_assume_constant_globals = assume_constant_globals
    return view


class _Views:
    """The views of one kernel and of the JIT functions it reaches, made once each.

    `strip=False` makes views that keep every hint: Triton's own walk on a copy.
    """

    def __init__(self, strip: bool = True) -> None:
        # by id; the original is kept alive with its view, so no id is reused
        self._made: dict[int, tuple[Any, Any]] = {}
        self._strip = strip

    def made(self) -> list[tuple[Any, Any]]:
        # each (original, view) this walk made
        return list(self._made.values())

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
        view.intj_ignored = ignored_params(func) if self._strip else frozenset()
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


@functools.cache
def ast_source_type(gluon: bool) -> type:
    """Returns the `ASTSource` (`GluonASTSource`) a launcher compiles with.

    Triton reads `hash()` before it looks up its disk cache. With the target and
    options `compiler.triton_load` sets as `intj_frontend`, `hash()` runs the
    frontend first, and checks each JIT callee codegen selects as it selects it
    (`_Frontend`). A callee the check walked compiles from its view. Any other
    is walked afresh on an unstripped copy, as Triton's lookup walks it: what
    Triton refuses is refused, and its globals meet the launcher's global
    policy, as do the module attributes codegen reads. An input Triton's key
    does not cover (`_identity`) gets an identity of its own, which hashes the
    IR the frontend built. Any other input keeps Triton's identity. A miss
    lowers that IR.
    """
    base = _imports.ASTSource
    if gluon:
        # not cached with the rest: importing gluon costs ~35 ms
        from triton.experimental.gluon._runtime import GluonASTSource

        base = GluonASTSource
    make_ir = _importing(
        base.make_ir, _imports.code_generator(), ast_to_ttir=_ast_to_ttir()
    )

    def frontend_make_ir(self: Any, *args: Any) -> Any:
        prepared = self.__dict__.pop("intj_module", None)
        if prepared is not None:
            return prepared
        if "intj_ir" in self.__dict__:
            # the identity fingerprints the prepared IR: a second frontend run
            # could build other IR under it
            raise RuntimeError("intj: this compile's prepared IR was already lowered")
        return _Frontend.run(self, make_ir, *args)[0]

    def hash(self: Any) -> str:
        identity = self.__dict__.get("intj_identity")
        if identity is None:
            identity = self.intj_identity = _identity(self, base.hash(self), make_ir)
        return cast(str, identity)

    return type(
        base.__name__,
        (base,),
        {"__module__": __name__, "make_ir": frontend_make_ir, "hash": hash},
    )


class _Frontend:
    """What one compile's codegen selects and reads, each callee checked as selected."""

    def __init__(self, views: _Views | None, constants: list[Any]) -> None:
        self.views = views
        # the ids of the JIT functions the compile's constants are or hold,
        # which `src.constants` keeps alive
        self.constants = frozenset(map(id, constants))
        # id -> (callee, the walk's view or None, a fresh probe view or None)
        self.selected: dict[int, tuple[Any, Any, Any]] = {}
        # (id(owner), name, operation) -> (owner, "module.name", value): data a
        # module outside Triton held when codegen read it (attribute, getattr,
        # hasattr)
        self.attributes: dict[tuple[int, str, str], tuple[object, str, object]] = {}
        # what else codegen read that Triton's key leaves out: a function or
        # class a module attribute or a global name selects, a call to a Python
        # callable, what defaults read, and a JIT function used as a value
        self.reads: set[str] = set()

    @staticmethod
    def run(src: Any, make_ir: Any, *args: Any) -> tuple[Any, _Frontend]:
        """Runs `make_ir` with this thread's codegen checking what it selects."""
        constants = [
            fn for value in src.constants.values() for fn in _jit_values(value)
        ]
        frontend = _Frontend(getattr(src.fn, "intj_views", None), constants)
        outer = getattr(_CODEGEN, "frontend", None)
        _CODEGEN.frontend = frontend
        try:
            return make_ir(src, *args), frontend
        finally:
            _CODEGEN.frontend = outer

    def check(self, fn: Any) -> Any:
        """Returns the walk's view of `fn`, or None once a fresh walk accepts it.

        The fresh walk is Triton's own lookup, which hashes a called JIT
        function, made on a copy: the user's object keeps its state.
        """
        target = fn if hasattr(fn, "fn") else fn.__func__  # a bound constexpr_function
        known = self.selected.get(id(target))
        if known is not None:
            return known[1]
        view = None if self.views is None else self.views.walked(target)
        probe = None
        if view is None:
            # every hint kept: Triton's lookup walks the function as written
            probe = _Views(strip=False).of(target)
            probe.cache_key  # raises what Triton's lookup raises
        self.selected[id(target)] = (target, view, probe)
        return view

    def read_attribute(
        self,
        owner: object,
        name: str,
        value: object,
        in_default: bool = False,
        operation: str = "attribute",
    ) -> None:
        """Records what codegen read from a module outside Triton, per owner object.

        One classification for every spelling (`_kind`): data, and `hasattr`'s
        answer, meet the global policy; a selector (a class, a callable, a JIT
        function `getattr` returns) and any read inside a default (`n=cfg.G`),
        where Triton lets any global in, are keyed, not refused. A namespace,
        or a JIT function a dot names, is the walk's.
        """
        if not issubclass(type(owner), types.ModuleType) or owner is builtins:
            return
        if _triton_name(owner):
            return
        kind = "data" if operation == "hasattr" else _kind(value)
        if kind == "namespace" or (kind == "jit" and operation == "attribute"):
            return
        where = f"{getattr(owner, '__name__', '')}.{name}"
        if in_default:
            self.reads.add(f"default {operation} {where}")
        elif kind == "data":
            key = (id(owner), name, operation)
            self.attributes.setdefault(key, (owner, where, value))
        else:
            self.reads.add(f"selector {operation} {where}")

    def read_global(self, name: str, value: object, in_default: bool) -> None:
        # Triton hashes the JIT functions the walk reaches, but not which
        # function, class or datum another global or closure name holds
        # (`OP = tl.exp`)
        if _kind(value) in ("namespace", "jit"):
            return
        if value is not getattr(builtins, name, _ABSENT):
            self.reads.add(f"{'default ' if in_default else ''}global {name}")

    def read_value(self, fn: Any) -> None:
        # a constant's JIT function codegen uses other than by calling it
        # (`FN is first`, `FN.noinline`, `helper(FN)`): Triton keys a constant
        # by its source, which two such functions can share
        if id(fn) in self.constants:
            self.reads.add(f"jit value {fn.__module__}.{fn.__qualname__}")

    def read_call(self, fn: object) -> None:
        # a Python callable outside Triton: its result is codegen's input
        if (
            getattr(fn, "__triton_builtin__", False)
            or _triton_name(fn)
            or fn is getattr(builtins, str(getattr(fn, "__name__", "")), _ABSENT)
        ):
            return
        module = getattr(fn, "__module__", None)
        qualname = getattr(fn, "__qualname__", type(fn).__qualname__)
        self.reads.add(f"call {module}.{qualname}")

    def read_defaults(self, fn: Any, args: Any, kwargs: Any) -> None:
        """Records each default of `fn` a call leaves to Python that its source does not spell."""
        if _triton_name(fn):  # Triton's own defaults: fixed by its version
            return
        signature: inspect.Signature = fn.signature
        passed = len(args)
        applied = [
            p.name
            for i, p in enumerate(signature.parameters.values())
            if p.default is not inspect.Parameter.empty
            and i >= passed
            and p.name not in kwargs
        ]
        if not applied:
            return
        node = fn.parse().body[0].args
        named = [*node.posonlyargs, *node.args]
        spelled = dict(
            zip(
                (a.arg for a in named[len(named) - len(node.defaults) :]), node.defaults
            )
        )
        spelled.update(
            (a.arg, d)
            for a, d in zip(node.kwonlyargs, node.kw_defaults)
            if d is not None
        )
        for name in applied:
            if _names_triton(spelled.get(name), fn):
                continue  # `dt=tl.int32`: Triton's version keys it
            try:
                ast.literal_eval(spelled[name])
            except (
                KeyError,
                ValueError,
                TypeError,
                SyntaxError,
                MemoryError,
                RecursionError,
            ):
                self.reads.add(f"default {fn.__module__}.{fn.__qualname__}({name})")


_ABSENT = object()


def _triton_name(value: object) -> bool:
    # a Triton module, or an object Triton defines (`tl.static_range`, a method
    # of a Triton value): fixed by Triton's version, which its key holds
    module = getattr(
        value,
        "__name__" if issubclass(type(value), types.ModuleType) else "__module__",
        None,
    )
    return type(module) is str and (module == "triton" or module.startswith("triton."))


def _names_triton(node: ast.expr | None, fn: Any) -> bool:
    # `name.attr...` with `name` a Triton module in `fn`'s globals
    while isinstance(node, ast.Attribute):
        node = node.value
    if not isinstance(node, ast.Name):
        return False
    root = getattr(fn, "__globals__", {}).get(node.id)
    return issubclass(type(root), types.ModuleType) and _triton_name(root)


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


#: what Python code can read module state through, by identity
_ACCESSORS: tuple[object, ...] = (
    builtins.getattr,
    builtins.hasattr,
    builtins.vars,
    builtins.globals,
    builtins.locals,
    builtins.dir,
    builtins.eval,
    builtins.exec,
    builtins.compile,
    builtins.__import__,
    builtins.setattr,
    builtins.delattr,
    operator.attrgetter,
    operator.methodcaller,
    importlib.import_module,
    inspect.getattr_static,
    inspect.getmembers,
    sys._getframe,  # pyright: ignore[reportPrivateUsage]  # an accessor to refuse
    object.__getattribute__,
    type.__getattribute__,
    types.ModuleType.__getattribute__,
)

_ACCESSOR_IDS = frozenset(map(id, _ACCESSORS))

#: attributes that reach a namespace, on any object
_STATE_ATTRIBUTES = frozenset(
    {
        "__dict__",
        "__globals__",
        "__closure__",
        "__builtins__",
        "__getattribute__",
        "__getattr__",
        "f_globals",
        "f_locals",
    }
)

_UNKNOWN = object()


class _Bindings:
    """What each name in a function's source can hold, as Python resolves it.

    A name bound anywhere in the source (nested scopes included) is local, and
    holds what its plain assignments hold (`lookup = getattr`); any other
    binding (a parameter, a loop or `with` target, an import) is unknown. Any
    other name is the closure's, the module's or a builtin.
    """

    def __init__(self, func: Any, node: ast.AST) -> None:
        self._func = func
        self._local: dict[str, list[ast.expr | None]] = {}

        def bind(name: str | None, expr: ast.expr | None = None) -> None:
            if name is not None:
                self._local.setdefault(name, []).append(expr)

        assigned: set[int] = set()  # targets bound with their value
        for sub in ast.walk(node):  # an assignment before its target
            if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                target = targets[0]
                if len(targets) == 1 and isinstance(target, ast.Name) and sub.value:
                    bind(target.id, sub.value)
                    assigned.add(id(target))
            elif isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load):
                if id(sub) not in assigned:
                    bind(sub.id)
            elif isinstance(sub, ast.arg):
                bind(sub.arg)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if sub is not node:
                    bind(sub.name)
            elif isinstance(sub, ast.alias):
                bind((sub.asname or sub.name).split(".")[0])
            elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                for name in sub.names:
                    bind(name)
            elif isinstance(sub, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                bind(sub.name)
            elif isinstance(sub, ast.MatchMapping):
                bind(sub.rest)

    def values(
        self, node: ast.expr, seen: frozenset[str] = frozenset()
    ) -> list[object]:
        """Returns each object `node` can evaluate to, `_UNKNOWN` for any it cannot tell."""
        if isinstance(node, ast.Name):
            if node.id not in self._local:
                return [self._outer(node.id)]
            if node.id in seen:
                return [_UNKNOWN]
            found: list[object] = []
            for expr in self._local[node.id]:
                found += (
                    [_UNKNOWN] if expr is None else self.values(expr, seen | {node.id})
                )
            return found
        if isinstance(node, ast.Attribute):
            return [
                vars(owner).get(node.attr, _UNKNOWN) if _is_module(owner) else _UNKNOWN
                for owner in self.values(node.value, seen)
            ]
        return [_UNKNOWN]

    def _outer(self, name: str) -> object:
        code = self._func.__code__
        if name in code.co_freevars:
            try:
                return self._func.__closure__[
                    code.co_freevars.index(name)
                ].cell_contents
            except ValueError:  # an empty cell
                return _UNKNOWN
        scope = self._func.__globals__
        return scope[name] if name in scope else vars(builtins).get(name, _UNKNOWN)


def _is_module(value: object) -> bool:
    return issubclass(type(value), types.ModuleType)


def dynamic_reads(fn: Any) -> list[str]:
    """Returns how a constexpr function reads state its walk cannot see.

    A constexpr function runs as plain Python, outside codegen: an accessor in
    it (`getattr(cfg, "G")`, `vars`, `__dict__`, ...) reads a module nothing
    records. Names resolve as Python resolves them (`_Bindings`), so an alias of
    an accessor is one, and a local or parameter named `tl` is not Triton.
    `getattr`/`hasattr` on a target proven to be a Triton module reads what
    Triton's version fixes. A call through a callee that cannot be resolved (a
    parameter, a subscript, a call's result) may be an accessor. (Triton's walk
    refuses a plain function a global, a closure or a module attribute holds.)
    A JIT function compiles through codegen, which records its reads, so it has
    none here.
    """
    if issubclass(type(fn), _imports.JITFunction) or _triton_name(fn):
        return []
    node = fn.parse().body[0]
    bindings = _Bindings(fn.fn, node)
    found: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and (
            sub.attr in _STATE_ATTRIBUTES
            or any(value is sys.modules for value in bindings.values(sub))
        ):
            found.append(ast.unparse(sub))
        if not isinstance(sub, ast.Call):
            continue
        callees = bindings.values(sub.func)
        accessor = next((c for c in callees if id(c) in _ACCESSOR_IDS), None)
        if accessor is not None:
            targets = bindings.values(sub.args[0]) if sub.args else []
            proven = bool(targets) and all(
                _is_module(t) and _triton_name(t) for t in targets
            )
            if not (proven and accessor in (builtins.getattr, builtins.hasattr)):
                found.append(ast.unparse(sub))
            continue
        if not any(callee is _UNKNOWN for callee in callees):
            continue
        if isinstance(sub.func, ast.Attribute) and not any(
            _is_module(owner) for owner in bindings.values(sub.func.value)
        ):
            continue  # a method of a value: an argument, or a global the walk checks
        found.append(f"{ast.unparse(sub.func)}(...), a callee it cannot resolve")
    return found


def dynamic_constexpr_reads(views: _Views) -> list[tuple[str, list[str]]]:
    """Returns each walked constexpr function that reads state dynamically, with how."""
    found = []
    for func, view in views.made():
        reads = dynamic_reads(view)
        if reads:
            found.append((f"{func.__module__}.{func.__qualname__}", reads))
    return found


#: the `_Frontend` of the compile running on this thread
_CODEGEN = threading.local()


def _identity(src: Any, native: str, make_ir: Any) -> str:
    """Runs `src`'s frontend and returns the identity its dependencies need."""
    frontend = src.__dict__.get("intj_frontend")
    if frontend is None or not hasattr(src.fn, "intj_views"):
        return native
    target, options = frontend
    _imports.ensure_triton_imported()
    ir = _imports.ir
    backend = _imports.make_backend(target)
    parsed = backend.parse_options(dict(options, **src.parse_options()))
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module, codegen = _Frontend.run(
        src,
        make_ir,
        target,
        parsed,
        backend.get_codegen_implementation(parsed),
        backend.get_module_map(),
        context,
    )
    src.intj_context = context  # Triton lowers a miss's module in it
    src.intj_module = module
    adapted, parts, values = _classify(src, codegen)
    src.intj_ir = str(module)
    text = "\n".join(
        [
            "intj-adapted-3",
            native,
            *sorted(parts),
            f"globals {sorted(map(repr, values))}",
            f"ir {hashlib.sha256(src.intj_ir.encode('utf-8')).hexdigest()}",
        ]
    )
    src.intj_adapted = hashlib.sha256(text.encode("utf-8")).hexdigest()
    src.intj_native = not adapted
    return src.intj_adapted if adapted else native


def _classify(src: Any, codegen: _Frontend) -> tuple[bool, list[str], list[object]]:
    """Returns whether a compile reads more than Triton's key, what, and the
    canonical globals, applying the launcher's global policy on the way.

    Triton's key holds the walked sources with their `noinline`, the
    signature, attrs and each constant's `cache_key` or text. It holds no plain
    global's value (nor, on Triton 3.7, a constexpr one), no stripped hint, no
    callee only codegen selects, no constexpr callee's `noinline`, nothing a
    module read or a callee default bound, and nothing a constexpr function
    read dynamically.
    """
    from . import plan

    promise = bool(getattr(src.fn, "intj_assume_constant_globals", False))
    adapted = bool(src.fn.intj_ignored) or bool(src.fn.used_global_vals)
    parts = [f"root {sorted(src.fn.intj_ignored)}"]
    values: list[object] = list(plan._global_values(src.fn))  # pyright: ignore[reportPrivateUsage]  # the launcher's canonical form
    constants = list(src.constants.values())
    for value in constants:
        if issubclass(type(value), _imports.JITFunction) and getattr(
            value, "noinline", False
        ):
            adapted = True
            parts.append(f"constexpr noinline {value.__module__}.{value.__qualname__}")
    for fn, view, probe in codegen.selected.values():
        name = f"{fn.__module__}.{fn.__qualname__}"
        reads = dynamic_reads(view if view is not None else probe)
        if reads:
            if not promise:
                raise UnsupportedKernel(_dynamic_message(name, reads))
            adapted = True
            parts.append(f"dynamic {name} {reads}")
        if view is not None:
            adapted |= bool(view.intj_ignored)
            parts.append(f"walked {name} {view.cache_key} {sorted(view.intj_ignored)}")
            continue
        late = _late_globals(name, probe, src.fn)
        # a constexpr argument's `cache_key` is in Triton's identity
        if late or not any(fn is value for value in constants):
            adapted = True
            parts.append(f"selected {name} {probe.cache_key} {late}")
    if codegen.attributes:
        adapted = True
        values += _read_attributes(codegen.attributes, src.fn)
    if codegen.reads:
        adapted = True
        parts += sorted(codegen.reads)
    return adapted, parts, values


def _dynamic_message(name: str, reads: list[str]) -> str:
    return (
        f"intj: constexpr function {name} reads module state through {reads}, "
        "which neither check()'s walk nor codegen can see, and intj cannot "
        "revalidate; pass the values as arguments instead, or promise they never "
        "change with assume_constant_globals=True"
    )


def verified(src: Any, kernel: Any, recompile: Any) -> Any:
    """Returns `kernel`, unless it is a cached binary built from other IR than intj's.

    Under Triton's own identity, a cache hit means some compile, intj's or
    Triton's, stored a binary under the same key. Only a compile that recorded
    no input outside Triton's key has that identity, so every intj writer of the
    group lowered the same IR. Triton records the frontend IR each group was
    lowered from (`<name>.source`). If it is missing, does not parse, or is not
    the IR intj's frontend built (`_same_ir`), the binary is not this
    compile's: `recompile` then compiles under intj's IR-keyed identity, which
    lowers the module the identity fingerprints, once. A miss lowered intj's
    own IR, and an IR-keyed hit carries the IR's fingerprint, so neither needs
    the check.
    """
    prepared = src.__dict__.get("intj_module")
    if prepared is None:  # a miss lowered it, or no frontend ran
        return kernel
    try:
        if not src.__dict__.get("intj_native") or _same_ir(
            src, prepared, kernel.asm.get("source")
        ):
            return kernel
        src.intj_identity = src.intj_adapted
        src.intj_native = False
        return recompile()  # a miss lowers `prepared`, which `make_ir` still holds
    finally:
        src.__dict__.pop("intj_module", None)  # a hit never lowers it


def _same_ir(src: Any, prepared: Any, recorded: object) -> bool:
    """Whether `recorded`, a cache group's `.source`, is `prepared`'s IR, locations aside.

    MLIR's parser reads the text in the prepared module's own dialect-loaded
    context, and its printer prints both without debug information: locations,
    which name the source path as Triton's key does not, go; strings and
    attributes stay as they are.
    """
    if not isinstance(recorded, str):
        return False
    if recorded == src.intj_ir:  # the same printer's text: the same module
        return True
    with tempfile.TemporaryDirectory(prefix="intj-source-") as directory:
        path = os.path.join(directory, "source.mlir")
        with open(path, "w", encoding="utf-8") as file:
            file.write(recorded)
        try:
            cached = _imports.ir.parse_mlir_module(path, src.intj_context)
        except RuntimeError:  # MLIR has printed its diagnostic
            return False
    return cast(bool, cached.str_nodebug() == prepared.str_nodebug())


def _read_attributes(
    attributes: Mapping[tuple[int, str, str], tuple[object, str, object]], root: Any
) -> list[object]:
    """Applies the launcher's global policy to the module data codegen read.

    The walk refuses a direct `cfg.G` already; `getattr(cfg, "G")`, `hasattr` or
    an alias of `cfg` hides the read until codegen makes it. Each owner is
    checked on its own, two modules with one name included. Returns the
    canonical values, which `assume_constant_globals` lets into the identity.
    """
    names = sorted({where for _, where, _ in attributes.values()})
    if not getattr(root, "intj_assume_constant_globals", False):
        raise UnsupportedKernel(
            f"intj: codegen reads module attribute(s) {names} (through getattr, "
            "hasattr or an alias, where check()'s walk cannot see it), which intj "
            "cannot revalidate; pass them as arguments instead, or promise they "
            "never change with assume_constant_globals=True"
        )
    from . import plan

    canonical: list[object] = []
    for (_, name, _), (_, where, value) in attributes.items():
        try:
            canonical.append((where, name, plan._canonical_global(value)))  # pyright: ignore[reportPrivateUsage]  # the launcher's canonical form
        except ValueError:
            raise UnsupportedKernel(
                f"intj: module attribute {where} holds a "
                f"{type(value).__qualname__} ({value!r}), which intj cannot "
                "canonicalize into a compile identity (supported: tl.constexpr, int, "
                "float, bool, str, None, tl.dtype, enum members, classes, and tuples "
                "of these)"
            ) from None
    return canonical


def _late_globals(name: str, probe: Any, root: Any) -> tuple[object, ...]:
    """Applies the launcher's global policy to a callee only codegen selected.

    Returns the globals' canonical values, which `assume_constant_globals` lets
    into the identity.
    """
    if not probe.used_global_vals:
        return ()
    if not getattr(root, "intj_assume_constant_globals", False):
        names = sorted({var for var, _ in probe.used_global_vals})
        raise UnsupportedKernel(
            f"intj: {name}, which codegen selects outside check()'s walk "
            f"(getattr, a local alias or an argument), reads global variable(s) "
            f"{names}, which intj cannot revalidate; pass them as arguments "
            "instead, or promise they never change with assume_constant_globals=True"
        )
    from . import plan

    return plan._global_values(probe)  # pyright: ignore[reportPrivateUsage]  # the launcher's canonical form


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


class _Lookup:
    """`getattr` or `hasattr` as codegen invokes it: the one real lookup, recorded.

    Codegen hands a bound method the arguments it hands the builtin, unwrapped
    after its own expansion, and normalizes the result the same way. The
    builtin raises what it raises; a `str` subclass name is recorded as its
    text.
    """

    def __init__(self, builtin: Any, frontend: _Frontend, in_default: bool) -> None:
        self._builtin = builtin
        self._frontend = frontend
        self._in_default = in_default

    def call(self, *args: Any, **kwargs: Any) -> Any:
        value = self._builtin(*args, **kwargs)
        if len(args) >= 2 and isinstance(args[1], str):
            self._frontend.read_attribute(
                args[0],
                str.__str__(args[1]),
                value,
                self._in_default,
                self._builtin.__name__,
            )
        return value


def _in_default(generator: Any) -> bool:
    # whether codegen is evaluating a callee's default, where Triton lets any
    # global in
    return bool(getattr(generator, "visiting_arg_default_value", False))


def _jit_values(value: Any, depth: int = 0) -> list[Any]:
    # the JIT functions `value` is or holds, through constexprs and tuples
    if isinstance(value, _imports.tl.constexpr):
        value = value.value
    if issubclass(type(value), _imports.JITCallable):
        return [value]
    if isinstance(value, _imports.tl.tuple):
        value = value.values
    if not isinstance(value, (tuple, list)) or depth > 8:
        return []
    return [fn for item in value for fn in _jit_values(item, depth + 1)]


class _Scope(dict):  # pyright: ignore[reportMissingTypeArgument]  # Triton's capture scope
    # a generator's copy of its capture scope, recording each name it reads
    def __init__(self, scope: Mapping[str, object], generator: Any) -> None:
        super().__init__(scope)
        self._generator = generator

    def get(self, name: str, default: Any = None) -> Any:
        value = super().get(name, _ABSENT)
        if value is _ABSENT:
            return default
        frontend: _Frontend | None = self._generator.intj_frontend
        if frontend is not None:
            frontend.read_global(name, value, _in_default(self._generator))
        return value


@functools.cache
def _ast_to_ttir() -> Any:
    """Returns Triton's `ast_to_ttir`, generating code with `_Generator`s."""
    code_generator = _imports.code_generator()
    base: Any = code_generator.CodeGenerator

    class _Builtins(dict):  # pyright: ignore[reportMissingTypeArgument]  # Triton's table
        # Codegen looks every called object up here. A JIT function is never a
        # key: looking one up hashes it, which is Triton's check of a called JIT
        # function; the compile's `_Frontend` makes that check on a copy, so the
        # user's object keeps its state. Any other callable is recorded.
        def get(self, key: object, default: Any = None) -> Any:
            frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
            if issubclass(type(key), _imports.JITCallable):
                if frontend is not None:
                    frontend.check(key)
                return default
            if frontend is not None:
                frontend.read_call(key)
            return super().get(key, default)

    class _Generator(base):
        statically_implemented_functions = _Builtins(
            base.statically_implemented_functions
        )

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # the compile's `_Frontend`, while this generator's code runs; none
            # for Triton's own functions, which read what Triton's version fixes
            frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
            self.intj_frontend = None if _triton_name(self.jit_fn) else frontend
            self.gscope = _Scope(self.gscope, self)
            # the callee expressions of the calls being visited
            self.intj_callees: set[int] = set()

        def visit(self, node: Any) -> Any:
            value = base.visit(self, node)
            frontend: _Frontend | None = self.intj_frontend
            if (
                frontend is not None
                and frontend.constants
                and isinstance(node, ast.expr)
                and id(node) not in self.intj_callees
            ):
                for fn in _jit_values(value):
                    frontend.read_value(fn)
            return value

        def visit_Call(self, node: ast.Call) -> Any:
            self.intj_callees.add(id(node.func))
            try:
                return base.visit_Call(self, node)
            finally:
                self.intj_callees.discard(id(node.func))

        def call_Function(self, node: Any, fn: Any, args: Any, kws: Any) -> Any:
            # the kernel sees the real builtin; only its invocation is recorded
            if fn is builtins.getattr or fn is builtins.hasattr:
                frontend = self.intj_frontend
                if frontend is not None:
                    fn = _Lookup(fn, frontend, _in_default(self)).call
            return base.call_Function(self, node, fn, args, kws)

        def get_Attribute(self, lhs: Any, attr: str) -> Any:
            value = base.get_Attribute(self, lhs, attr)
            frontend: _Frontend | None = self.intj_frontend
            if frontend is not None:
                # as Triton reads it: a constexpr wraps a local alias of a module
                if isinstance(lhs, _imports.tl.constexpr) and attr not in (
                    "value",
                    "type",
                ):
                    lhs = lhs.value
                frontend.read_attribute(lhs, attr, value, _in_default(self))
            return value

    call = _copy(base.call_JitFunction, CodeGenerator=_Generator)

    def call_JitFunction(
        self: Any, fn: Any, args: Any, kwargs: Any, *rest: Any, **named: Any
    ) -> Any:
        # a callee the check walked compiles from its view; any other compiles
        # as native Triton compiles it. The values the code reads stay the
        # user's objects.
        frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
        view = None
        if frontend is not None:
            view = frontend.check(fn)
            frontend.read_defaults(fn, args, kwargs)
        return call(self, fn if view is None else view, args, kwargs, *rest, **named)

    _Generator.call_JitFunction = call_JitFunction
    return _copy(code_generator.ast_to_ttir, CodeGenerator=_Generator)
