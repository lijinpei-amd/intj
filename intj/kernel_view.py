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
Triton's key does not cover: callees outside the walk, module attributes
(direct, aliased or through `getattr`) and callee defaults written as
expressions. Any of these, a stripped hint or a global the walk recorded gives
the compile an identity of intj's own, which hashes the IR the frontend built:
every call binding, `noinline` and baked value is in it.
"""

from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import inspect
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

    def __init__(self, views: _Views | None) -> None:
        self.views = views
        # id -> (callee, the walk's view or None, a fresh probe view or None)
        self.selected: dict[int, tuple[Any, Any, Any]] = {}
        # (module, attribute) -> value: module attributes codegen read
        self.attributes: dict[tuple[str, str], object] = {}
        # what defaults read: a callee default written as an expression, which
        # Triton's key reads as text, or a module attribute a default names
        self.defaults: set[str] = set()

    @staticmethod
    def run(src: Any, make_ir: Any, *args: Any) -> tuple[Any, _Frontend]:
        """Runs `make_ir` with this thread's codegen checking what it selects."""
        frontend = _Frontend(getattr(src.fn, "intj_views", None))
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
        self, owner: object, name: str, value: object, in_default: bool = False
    ) -> None:
        """Records `owner.name`, if `owner` is a module outside Triton and the value a variable.

        A read inside a default (`n=cfg.G`), where Triton lets any global in, is
        keyed with the defaults, not refused.
        """
        if not issubclass(type(owner), types.ModuleType):
            return
        module = str(getattr(owner, "__name__", ""))
        if module == "triton" or module.startswith("triton.") or not _variable(value):
            return
        if in_default:
            self.defaults.add(f"{module}.{name}")
        else:
            self.attributes.setdefault((module, name), value)

    def read_defaults(self, fn: Any, args: Any, kwargs: Any) -> None:
        """Records each default of `fn` a call leaves to Python that its source does not spell."""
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
                self.defaults.add(f"{fn.__module__}.{fn.__qualname__}({name})")


def _names_triton(node: ast.expr | None, fn: Any) -> bool:
    """Whether an expression is `name.attr...` with `name` a Triton module in `fn`'s globals."""
    while isinstance(node, ast.Attribute):
        node = node.value
    if not isinstance(node, ast.Name):
        return False
    root = getattr(fn, "__globals__", {}).get(node.id)
    if not issubclass(type(root), types.ModuleType):
        return False
    module = str(getattr(root, "__name__", ""))
    return module == "triton" or module.startswith("triton.")


def _variable(value: object) -> bool:
    """Whether a value is one Triton's dependency walk would record as a global variable."""
    if value is None or issubclass(type(value), types.ModuleType):
        return False
    if getattr(value, "__triton_builtin__", False) or getattr(
        value, "__triton_aggregate__", False
    ):
        return False
    if issubclass(type(value), _imports.JITCallable):
        return False
    return not (
        callable(value)
        and not isinstance(value, type)
        and not isinstance(value, _imports.tl.constexpr)
    )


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
    from . import plan

    # Triton's key holds no plain global's value, and Triton 3.7's no
    # constexpr one: a global the walk recorded is intj's to key
    adapted = bool(src.fn.intj_ignored) or bool(src.fn.used_global_vals)
    parts = [f"root {sorted(src.fn.intj_ignored)}"]
    values: list[object] = list(plan._global_values(src.fn))  # pyright: ignore[reportPrivateUsage]  # the launcher's canonical form
    constants = [value for value in src.constants.values()]
    for fn, view, probe in codegen.selected.values():
        name = f"{fn.__module__}.{fn.__qualname__}"
        if view is not None:
            adapted |= bool(view.intj_ignored)
            parts.append(f"walked {name} {view.cache_key} {sorted(view.intj_ignored)}")
            continue
        late = _late_globals(name, probe, src.fn)
        # a constexpr argument's key is already Triton's identity
        if late or not any(fn is value for value in constants):
            adapted = True
            parts.append(f"selected {name} {probe.cache_key} {late}")
    if codegen.attributes:
        adapted = True
        values += _read_attributes(codegen.attributes, src.fn)
    if codegen.defaults:
        adapted = True
        parts += [f"default {where}" for where in codegen.defaults]
    if not adapted:
        return native
    ir_text = str(module)
    text = "\n".join(
        [
            "intj-adapted-2",
            native,
            *sorted(parts),
            f"globals {sorted(map(repr, values))}",
            f"ir {hashlib.sha256(ir_text.encode('utf-8')).hexdigest()}",
        ]
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_attributes(
    attributes: Mapping[tuple[str, str], object], root: Any
) -> list[object]:
    """Applies the launcher's global policy to the module attributes codegen read.

    The walk refuses a direct `cfg.G` already; `getattr(cfg, "G")` or an alias of
    `cfg` hides the read until codegen makes it. Returns the canonical values,
    which `assume_constant_globals` lets into the identity.
    """
    names = sorted(f"{module}.{name}" for module, name in attributes)
    if not getattr(root, "intj_assume_constant_globals", False):
        raise UnsupportedKernel(
            f"intj: codegen reads module attribute(s) {names} (through getattr or "
            "an alias, where check()'s walk cannot see it), which intj cannot "
            "revalidate; pass them as arguments instead, or promise they never "
            "change with assume_constant_globals=True"
        )
    from . import plan

    canonical: list[object] = []
    for (module, name), value in sorted(attributes.items(), key=lambda item: item[0]):
        try:
            canonical.append((module, name, plan._canonical_global(value)))  # pyright: ignore[reportPrivateUsage]  # the launcher's canonical form
        except ValueError:
            raise UnsupportedKernel(
                f"intj: module attribute {module}.{name} holds a "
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


def _recording_getattr(obj: Any, name: str, *default: Any) -> Any:
    """Python's `getattr`, recording a module attribute for this thread's compile."""
    value = getattr(obj, name, *default)
    frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
    if frontend is not None:
        frontend.read_attribute(obj, name, value)
    return value


@functools.cache
def _ast_to_ttir() -> Any:
    """Returns Triton's `ast_to_ttir`, generating code with `_Generator`s."""
    code_generator = _imports.code_generator()
    base: Any = code_generator.CodeGenerator

    class _Builtins(dict):  # pyright: ignore[reportMissingTypeArgument]  # Triton's table
        # A JIT function is never a key. Looking one up hashes it, which is
        # Triton's check of a called JIT function; the compile's `_Frontend`
        # makes that check on a copy, so the user's object keeps its state.
        def get(self, key: object, default: Any = None) -> Any:
            if issubclass(type(key), _imports.JITCallable):
                frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
                if frontend is not None:
                    frontend.check(key)
                return default
            return super().get(key, default)

    class _Generator(base):
        statically_implemented_functions = _Builtins(
            base.statically_implemented_functions
        )
        # `getattr(cfg, "G")` reads a module attribute the walk cannot see
        builtin_namespace = {**base.builtin_namespace, "getattr": _recording_getattr}

        def get_Attribute(self, lhs: Any, attr: str) -> Any:
            value = base.get_Attribute(self, lhs, attr)
            frontend: _Frontend | None = getattr(_CODEGEN, "frontend", None)
            if frontend is not None:
                # as Triton reads it: a constexpr wraps a local alias of a module
                if isinstance(lhs, _imports.tl.constexpr) and attr not in (
                    "value",
                    "type",
                ):
                    lhs = lhs.value
                in_default = bool(getattr(self, "visiting_arg_default_value", False))
                frontend.read_attribute(lhs, attr, value, in_default)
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
