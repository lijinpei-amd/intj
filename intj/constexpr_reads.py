"""What a `triton.constexpr_function` reads that no walk records.

A constexpr function runs as plain Python, outside codegen, so an accessor in it
(`getattr(cfg, "G")`, `vars`, `__dict__`, ...) reads a module that neither
`check()`'s walk nor codegen sees. `dynamic_reads` finds such reads statically:
names resolve as Python resolves them (`Bindings`), and a call whose callee it
cannot resolve may be an accessor. A method of a value it cannot resolve
(`n.bit_length()`) is the value's own and passes. `getattr`/`hasattr` on a
target proven to be one of Triton's own modules reads what Triton's version
fixes.

What it cannot see stays a documented limitation (docs/Usage.md): a read
through a method of a container (`owners[0].getattr(...)`), an accessor reached
dynamically, introspection.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import operator
import sys
import types
from typing import Any

from . import _imports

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

#: a value `Bindings` cannot tell
UNKNOWN = object()


def is_module(value: object) -> bool:
    return issubclass(type(value), types.ModuleType)


def triton_name(value: object) -> bool:
    """Whether `value` is Triton's: one of its modules, or an object it defines.

    Fixed by Triton's version, which its key holds. A module must be the one
    `sys.modules` holds under its name, not merely named like Triton's.
    """
    if is_module(value):
        name = getattr(value, "__name__", None)
        if type(name) is not str or sys.modules.get(name) is not value:
            return False
    else:
        name = getattr(value, "__module__", None)
    return type(name) is str and (name == "triton" or name.startswith("triton."))


class _Scope:
    """One Python scope: a function's, a lambda's, a comprehension's or a class's."""

    def __init__(self, parent: _Scope | None, kind: str) -> None:
        self.parent = parent
        self.kind = kind
        #: each local name -> what its bindings assign, None for one with no plain value
        self.bound: dict[str, list[ast.expr | None]] = {}
        self.globals: set[str] = set()
        self.nonlocals: set[str] = set()


class Bindings:
    """What each name in a function's source can hold, as Python resolves it.

    Python's scopes: the function, and each nested function, lambda,
    comprehension and class. A name a scope binds (a parameter, an assignment,
    a loop or `with` target, an import, a def) is local to it, unless the scope
    declares it `global` (the module's) or `nonlocal` (an enclosing function's).
    A local holds what its plain assignments hold (`lookup = getattr`); any
    other binding, a parameter included, is unknown. A name the function does
    not bind is its closure cell's, else the module's global, else a builtin.
    """

    def __init__(self, func: Any, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._func = func
        #: id of each loaded `ast.Name` -> the scope it is read in
        self._scope_of: dict[int, _Scope] = {}
        #: what the function assigns to a module global, or to a closure cell
        self._outer_assigned: dict[str, list[ast.expr | None]] = {}
        self._root = _Scope(None, "function")
        self._function(node, self._root)

    def _function(self, node: Any, scope: _Scope) -> None:
        args = node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            scope.bound.setdefault(arg.arg, []).append(None)
        for arg in (args.vararg, args.kwarg):
            if arg is not None:
                scope.bound.setdefault(arg.arg, []).append(None)
        for stmt in node.body if isinstance(node.body, list) else [node.body]:
            self._walk(stmt, scope)

    def _outside(self, node: Any, scope: _Scope) -> None:
        # what a def or lambda evaluates in its enclosing scope
        args = node.args
        for default in (*args.defaults, *args.kw_defaults):
            if default is not None:
                self._walk(default, scope)
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            if arg.annotation is not None:
                self._walk(arg.annotation, scope)

    def _bind(self, scope: _Scope, name: str, expr: ast.expr | None) -> None:
        owner: _Scope | None = scope
        if name in scope.nonlocals:
            owner = scope.parent
            while owner is not None and (
                owner.kind == "class" or name not in owner.bound
            ):
                owner = owner.parent
        if name in scope.globals or owner is None:
            self._outer_assigned.setdefault(name, []).append(expr)
        else:
            owner.bound.setdefault(name, []).append(expr)

    def _walk(self, node: Any, scope: _Scope) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                for decorator in node.decorator_list:
                    self._walk(decorator, scope)
                if node.returns is not None:
                    self._walk(node.returns, scope)
                self._bind(scope, node.name, None)
            self._outside(node, scope)
            self._function(node, _Scope(scope, "function"))
        elif isinstance(node, ast.ClassDef):
            for outer in (*node.decorator_list, *node.bases, *node.keywords):
                self._walk(outer, scope)
            self._bind(scope, node.name, None)
            inner = _Scope(scope, "class")
            for stmt in node.body:
                self._walk(stmt, inner)
        elif isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            self._walk(node.generators[0].iter, scope)  # evaluated outside
            inner = _Scope(scope, "comprehension")
            for i, generator in enumerate(node.generators):
                if i:
                    self._walk(generator.iter, inner)
                self._walk(generator.target, inner)
                for condition in generator.ifs:
                    self._walk(condition, inner)
            parts = (
                [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            )
            for part in parts:
                self._walk(part, inner)
        elif isinstance(node, ast.Global):
            scope.globals.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            scope.nonlocals.update(node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if node.value is not None:
                self._walk(node.value, scope)
            if isinstance(node, ast.AnnAssign):
                self._walk(node.annotation, scope)
            target = targets[0]
            if len(targets) == 1 and isinstance(target, ast.Name) and node.value:
                self._bind(scope, target.id, node.value)  # a plain assignment
            else:
                for target in targets:
                    self._walk(target, scope)
        elif isinstance(node, ast.NamedExpr):
            self._walk(node.value, scope)
            owner = scope
            while owner.kind == "comprehension" and owner.parent is not None:
                owner = owner.parent  # PEP 572: the enclosing function's
            self._bind(owner, node.target.id, node.value)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self._scope_of[id(node)] = scope
            else:
                self._bind(scope, node.id, None)
        elif isinstance(node, ast.alias):
            self._bind(scope, (node.asname or node.name).split(".")[0], None)
        else:
            if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                if node.name is not None:
                    self._bind(scope, node.name, None)
            elif isinstance(node, ast.MatchMapping) and node.rest is not None:
                self._bind(scope, node.rest, None)
            for child in ast.iter_child_nodes(node):
                self._walk(child, scope)

    def values(
        self, node: ast.expr, seen: frozenset[int] = frozenset()
    ) -> list[object]:
        """Returns each object `node` can evaluate to, `UNKNOWN` for any it cannot tell."""
        if isinstance(node, ast.Name):
            scope = self._scope_of.get(id(node))
            return [UNKNOWN] if scope is None else self._lookup(node.id, scope, seen)
        if isinstance(node, ast.Attribute):
            return [
                vars(owner).get(node.attr, UNKNOWN) if is_module(owner) else UNKNOWN
                for owner in self.values(node.value, seen)
            ]
        return [UNKNOWN]

    def _lookup(self, name: str, scope: _Scope, seen: frozenset[int]) -> list[object]:
        current: _Scope | None = scope
        while current is not None and name not in current.globals:
            if name in current.bound and name not in current.nonlocals:
                if current is scope or current.kind != "class":
                    return self._exprs(current.bound[name], seen)
            current = current.parent
        # declared global, else not bound in the function: a closure cell, else global
        outer = self._global(name) if current is not None else self._outer(name)
        return [outer, *self._exprs(self._outer_assigned.get(name, []), seen)]

    def _exprs(
        self, exprs: list[ast.expr | None], seen: frozenset[int]
    ) -> list[object]:
        found: list[object] = []
        for expr in exprs:
            if expr is None or id(expr) in seen:
                found.append(UNKNOWN)
            else:
                found += self.values(expr, seen | {id(expr)})
        return found

    def _global(self, name: str) -> object:
        scope = self._func.__globals__
        return scope[name] if name in scope else vars(builtins).get(name, UNKNOWN)

    def _outer(self, name: str) -> object:
        code = self._func.__code__
        if name in code.co_freevars:
            try:
                return self._func.__closure__[
                    code.co_freevars.index(name)
                ].cell_contents
            except ValueError:  # an empty cell
                return UNKNOWN
        return self._global(name)


def dynamic_reads(fn: Any) -> list[str]:
    """Returns how a constexpr function reads state its walk cannot see.

    Refused by default (`plan`, `kernel_view`), keyed by the prepared IR under
    the launcher's promise. A JIT function compiles through codegen, which
    records its reads, so it has none here. (Triton's walk itself refuses a
    plain function a global, a closure or a module attribute holds.)
    """
    if issubclass(type(fn), _imports.JITFunction) or triton_name(fn):
        return []
    node = fn.parse().body[0]
    bindings = Bindings(fn.fn, node)
    found: list[str] = []
    for sub in (sub for stmt in node.body for sub in ast.walk(stmt)):
        if isinstance(sub, ast.Attribute) and (
            sub.attr in _STATE_ATTRIBUTES
            or any(value is sys.modules for value in bindings.values(sub))
        ):
            found.append(ast.unparse(sub))
        if not isinstance(sub, ast.Call):
            continue
        callees = bindings.values(sub.func)
        if any(callee is UNKNOWN for callee in callees):
            accessor = any(id(callee) in _ACCESSOR_IDS for callee in callees)
            if (
                isinstance(sub.func, ast.Attribute)
                and not accessor
                and not any(
                    is_module(owner) for owner in bindings.values(sub.func.value)
                )
            ):
                continue  # a method of a value: an argument, or a global the walk checks
            found.append(f"{ast.unparse(sub.func)}(...), a callee it cannot resolve")
            continue
        accessors = [c for c in callees if id(c) in _ACCESSOR_IDS]
        if not accessors:
            continue
        # each other callee is a known ordinary one (`reader = min` after the lookup)
        lookups = all(c is builtins.getattr or c is builtins.hasattr for c in accessors)
        first = sub.args[0] if sub.args else None
        targets = (
            []
            if first is None or isinstance(first, ast.Starred)
            else bindings.values(first)
        )
        if not (
            lookups
            and targets
            and all(is_module(t) and triton_name(t) for t in targets)
        ):
            found.append(ast.unparse(sub))
    return found
