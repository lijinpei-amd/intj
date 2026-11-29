"""Argument annotations understood by intj launchers.

`make_launcher(annotations={name: Arg(...)}, spec_default=...)` is the only
source of intj annotations. `resolve_annotations` combines them with the
kernel signature and Triton's `do_not_specialize*` into one
`CanonicalAnnotation` per parameter.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import enum
import inspect
import struct
import threading
import types
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _imports
from .errors import UnsupportedKernel
from .scalar_types import (
    fact_applies,
    fits,
    inferred_type,
    is_integer,
    is_pointer,
    narrowness,
)

if TYPE_CHECKING:
    import triton.language as tl

    INT_TYPES = (tl.int32, tl.int64, tl.uint64)
    FLOAT_TYPES = (tl.float32,)


class Spec(str, enum.Enum):
    """How one fact of one runtime argument specializes.

    `RUNTIME` compiles the fact in when the call's value has it, and keys it;
    `ASSUME` always compiles it in, a promise unless `verify_annotation=True`;
    `NEVER` never does. Only `RUNTIME` is keyed.
    """

    RUNTIME = "runtime"
    ASSUME = "assume"
    NEVER = "never"


class Fact(str, enum.Enum):
    """A property Triton compiles differently.

    `ONE`: an integer equal to 1, compiled as a constexpr 1. `DIV16`: an
    integer or data pointer divisible by 16 (`tt.divisibility = 16`).
    `RANGE32`: a tensor whose storage is under 2 GiB (`tt.pointer_range =
    32`). Each value names the `CanonicalAnnotation` field holding its `Spec`.
    """

    ONE = "equal_to_one"
    DIV16 = "aligned_16"
    RANGE32 = "pointer_range_32"


RUNTIME = Spec.RUNTIME
ASSUME = Spec.ASSUME
NEVER = Spec.NEVER
ONE = Fact.ONE
DIV16 = Fact.DIV16
RANGE32 = Fact.RANGE32

#: The facts' field names, plain strs, in the order every per-fact tuple holds them.
FACT_NAMES: tuple[str, ...] = tuple(fact.value for fact in Fact)

#: What an assumed fact compiles as, in `CanonicalAnnotation.facts`.
_FACT_AMOUNTS = {"equal_to_one": 1, "aligned_16": 16, "pointer_range_32": 32}


@dataclasses.dataclass(frozen=True)
class _Unset:
    """The type of `UNSET`: a field left unspecified, distinct from `None`."""


UNSET = _Unset()


def _normalize_type_field(value: object) -> object:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        value = tuple(value)
        if not value:
            raise ValueError("intj: type sequence must not be empty")
    return value


def _spec_items(value: object) -> tuple[tuple[Fact, Spec], ...]:
    # each pair is checked as given: a dict() first would merge a str equal to
    # a member (`"aligned_16" == DIV16`) and hide it
    if isinstance(value, Mapping):
        pairs: list[object] = list(cast("Mapping[object, object]", value).items())
    elif isinstance(value, tuple):
        pairs = list(cast("tuple[object, ...]", value))
    else:
        pairs = []
        value = None
    if value is None or not all(
        type(pair) is tuple
        and len(pair) == 2
        and type(pair[0]) is Fact
        and type(pair[1]) is Spec
        for pair in pairs
    ):
        raise TypeError(
            "intj: Arg spec must map ONE, DIV16 or RANGE32 to RUNTIME, ASSUME or NEVER"
        )
    items: dict[Fact, Spec] = {}
    for fact, spec in cast("list[tuple[Fact, Spec]]", pairs):
        if fact in items:
            raise ValueError(f"intj: Arg spec names {fact.name} twice")
        items[fact] = spec
    return tuple((fact, items[fact]) for fact in Fact if fact in items)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Arg:
    """An intj annotation of one kernel parameter, given in `annotations=`.

    Every field is optional. The kernel signature decides whether the
    parameter is a `tl.constexpr` or a runtime one: `spec` and `ptr_range`
    apply to a runtime parameter, `power_of_two_or_zero` to a constexpr, and
    one given for the other kind raises `ValueError` at `check()`.

    Attributes:
        type: A dtype, pointer type or `None`, or a nonempty sequence of them
            as an allowlist (`INT_TYPES`); `UNSET` keeps Triton's inference.
            Refused on a parameter with a Triton type annotation.
        spec: Each listed fact's `Spec`. Given as a mapping, stored as
            `((fact, spec), ...)` in `Fact` order. An unlisted fact takes
            `spec_default` if the type can hold it, else `NEVER`.
        value: A value baked into the module, removing the parameter from the
            call.
        ptr_range: Measures a passed tensor's pointer range as Triton does:
            `ptr_range()` when the tensor has one, else its storage size. Off by
            default, which saves an attribute lookup per tensor and call.
        power_of_two_or_zero: Promises an integer that is 0 or +-2**k, keyed in
            one byte.

    Raises:
        TypeError: `spec` does not map `Fact`s to `Spec`s, a flag is not a
            bool, or `value` is unhashable.
        ValueError: `type` is an empty sequence, or `spec` names a fact twice.
    """

    # a Triton pointer type is unhashable: equality compares it, the hash does not
    type: Any = dataclasses.field(default=UNSET, hash=False)
    spec: Mapping[Fact, Spec] | tuple[tuple[Fact, Spec], ...] = ()
    value: object = UNSET
    ptr_range: bool = False
    power_of_two_or_zero: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", _normalize_type_field(self.type))
        object.__setattr__(self, "spec", _spec_items(self.spec))
        if not isinstance(cast(object, self.ptr_range), bool):
            raise TypeError("intj: ptr_range must be bool")
        if not isinstance(cast(object, self.power_of_two_or_zero), bool):
            raise TypeError("intj: power_of_two_or_zero must be bool")
        if self.value is not UNSET:
            hash(self.value)


def __getattr__(name: str) -> Any:
    """Returns `INT_TYPES` or `FLOAT_TYPES`, importing triton on first access."""
    if name not in ("INT_TYPES", "FLOAT_TYPES"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _imports.ensure_triton_imported()
    tl = _imports.tl
    value = (tl.int32, tl.int64, tl.uint64) if name == "INT_TYPES" else (tl.float32,)
    globals()[name] = value
    return value


@dataclasses.dataclass(frozen=True)
class CacheKeyField:
    """One field of a parameter's spec key.

    Attributes:
        kind: What the field holds (`"descriptor"`, `"payload"`, `"exact_kind"`,
            `"exact"`, ...).
        width: The field size in bytes.
        offset: The byte offset in the key, or -1 until the layout places it.
    """

    kind: str
    width: int
    offset: int = -1


@dataclasses.dataclass(frozen=True)
class CanonicalAnnotation:
    """The resolved, validated annotation of one parameter, as keyed and rendered.

    `equal_to_one`, `aligned_16` and `pointer_range_32` each hold the fact's
    `Spec`. A fact the type cannot hold is `NEVER`, and so is each of a
    constexpr's.
    """

    kind: str
    types: tuple[str | None, ...] | None
    equal_to_one: Spec
    aligned_16: Spec
    pointer_range_32: Spec
    facts: tuple[tuple[str, int], ...]
    power_of_two_or_zero: bool
    baked_value: tuple[object, ...]
    key_fields: tuple[CacheKeyField, ...] = ()
    #: a tl.constexpr named in `dynamic_options`: passed and keyed with the
    #: dynamic values, not among the kernel arguments
    dynamic: bool = False
    #: the type comes from a Triton annotation (`x: float`): values convert
    #: the way Triton's launcher extracts them
    triton_typed: bool = False
    #: `Arg(ptr_range=True)`: a tensor's `ptr_range()`, when it has one,
    #: decides its pointer range
    ptr_range: bool = False

    def fact_modes(self) -> tuple[tuple[str, Spec], ...]:
        """Returns each fact's `(name, Spec)`, in `FACT_NAMES` order."""
        return tuple(
            zip(FACT_NAMES, (self.equal_to_one, self.aligned_16, self.pointer_range_32))
        )


@dataclasses.dataclass(frozen=True)
class ResolvedParam:
    """A kernel parameter with its canonical annotation.

    Attributes:
        name: The parameter name.
        index: The parameter position in the kernel signature.
        annotation: The canonical annotation.
        baked: The baked value, or `UNSET`; excluded from comparison.
    """

    name: str
    index: int
    annotation: CanonicalAnnotation
    baked: object = dataclasses.field(default=UNSET, compare=False, hash=False)


def canonical_value(value: object) -> tuple[object, ...]:
    """Returns a hashable, JSON-serializable tag for a baked value.

    Raises:
        ValueError: The value is not a dtype, str, `JITFunction` or scalar.
    """
    _imports.ensure_triton_imported()
    if isinstance(value, _imports.tl.dtype):
        return ("dtype", cast(Any, value).name)
    if type(value) is str:
        return ("str", value)
    if isinstance(value, _imports.JITFunction):
        jit: Any = value
        return ("jit", jit.module, jit.fn.__qualname__, jit.cache_key)
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", str(value))
    if type(value) is float:
        return ("float64", struct.pack(">d", value).hex())
    raise ValueError("intj: baked values must be scalar int, float, bool, or None")


_TENSOR_NAMES = ("torch.Tensor", "tl.tensor")
_OPTIONAL_TENSOR_NAMES = frozenset(
    form.format(t)
    for t in _TENSOR_NAMES
    for form in (
        "Optional[{}]",
        "Union[{},None]",
        "Union[None,{}]",
        "{}|None",
        "None|{}",
    )
)


def _is_tensor_hint(value: object) -> bool:
    """Whether an annotation, an object or a postponed string, is a tensor hint.

    `torch.Tensor`, `tl.tensor`, or either `| None` (`Optional[...]`,
    `Union[..., None]`): Triton ignores these, and so does intj.
    """
    import sys
    import types
    import typing

    _imports.ensure_triton_imported()
    if type(value) is str:
        text = "".join(value.split()).replace("typing.", "")
        return text in _TENSOR_NAMES or text in _OPTIONAL_TENSOR_NAMES
    torch = sys.modules.get("torch")
    tensor = _imports.tl.tensor
    classes = (tensor,) if torch is None else (tensor, torch.Tensor)
    if any(value is cls for cls in classes):
        return True
    if typing.get_origin(value) in (typing.Union, types.UnionType):
        args = typing.get_args(value)
        if len(args) == 2 and type(None) in args:
            other = args[0] if args[1] is type(None) else args[1]
            return any(other is cls for cls in classes)
    return False


def _type_name(value: object, kind: str, *, element: bool = False) -> str | None:
    """Returns the canonical key name of a type (`"i32"`, `"*fp16"`, ...).

    Raises:
        ValueError: The type is not supported for `kind`.
    """
    _imports.ensure_triton_imported()
    if value is None:
        return None
    if type(value) is _imports.tl.pointer_type and kind == "argument":
        pointer: Any = value
        if pointer.address_space not in (1, "global") or pointer.const:
            raise ValueError("intj: unsupported pointer type")
        item = _type_name(pointer.element_ty, kind, element=True)
        if item is None:
            raise ValueError("intj: unsupported pointer element type")
        return "*" + item
    if type(value) is not _imports.tl.dtype:
        raise ValueError(f"intj: unsupported {kind} type {value!r}")
    name: str = cast(Any, value).name
    if name == "int1":
        return "u1"
    if name.startswith("int") and name[3:] in ("8", "16", "32", "64"):
        return "i" + name[3:]
    if name.startswith("uint") and name[4:] in ("8", "16", "32", "64"):
        return "u" + name[4:]
    if name in (("fp32", "fp64") if kind == "argument" else ("fp64",)) or (
        element and name in _imports.tl.dtype.FP_TYPES
    ):
        return name
    raise ValueError(f"intj: unsupported {kind} type {name}")


def _canonical_types(value: object, kind: str) -> tuple[str | None, ...] | None:
    if value is UNSET:
        return None
    choices = (
        cast("tuple[object, ...]", value) if isinstance(value, tuple) else (value,)
    )
    names = {_type_name(choice, kind) for choice in choices}
    return tuple(sorted(names, key=lambda name: (name is not None, name or "")))


def check_signature(jit_func: Any) -> None:
    """Refuses an intj annotation written in the kernel signature.

    An `Arg`, evaluated or a postponed `Arg(...)` call, or `None` (intj's old
    inline shorthand). It runs before anything reads Triton's own reading of
    the signature, which takes any annotation whose text holds "constexpr"
    (`Arg(value='constexpr')`) for `tl.constexpr`. A postponed call is
    recognized through the kernel's globals, an imported alias included,
    without being evaluated.

    Raises:
        UnsupportedKernel: A parameter is annotated so; intj annotations go in
            `make_launcher(annotations=...)`.
    """
    fn = getattr(jit_func, "fn", None)
    namespace = cast("Mapping[str, object]", getattr(fn, "__globals__", {}))
    signature = getattr(jit_func, "signature", None) or inspect.signature(jit_func.fn)
    for param in jit_func.params:
        raw = signature.parameters[param.name].annotation
        if _is_inline_intj(raw, namespace):
            raise UnsupportedKernel(
                f"intj: parameter {param.name!r} is annotated {raw!r} in the kernel "
                "signature; intj annotations go in "
                f"make_launcher(annotations={{{param.name!r}: Arg(...)}})"
            )


_MISSING = object()


def without_tensor_hints(jit_func: Any) -> Any:
    """Returns `jit_func`, or an intj-owned view of it that carries no tensor hint.

    Triton's dependency walk resolves every name in the kernel's source, the
    parameter annotations included, and refuses `Optional` and `Union`
    (callable, not types). It also leaves its recursion placeholder as the
    hash, so the next walk "succeeds" with no globals recorded. intj ignores
    tensor hints, as Triton does, so a hinted kernel gets a shallow copy
    whose `parse()` drops exactly those annotation nodes. It hashes, walks
    and compiles as the unhinted kernel; the original object is untouched.
    """
    signature = getattr(jit_func, "signature", None) or inspect.signature(jit_func.fn)
    hinted = {
        p.name
        for p in jit_func.params
        if (raw := signature.parameters[p.name].annotation)
        is not inspect.Parameter.empty
        and _is_tensor_hint(raw)
    }
    if not hinted:
        return jit_func
    view = copy.copy(jit_func)
    view.hash = None
    view.used_global_vals = {}
    view._hash_lock = threading.RLock()
    parse = type(jit_func).parse

    def parse_without_hints() -> ast.Module:
        tree = parse(view)
        definition = cast(ast.FunctionDef, tree.body[0])
        for arg in (*definition.args.posonlyargs, *definition.args.args):
            if arg.arg in hinted:
                arg.annotation = None
        return tree

    view.parse = parse_without_hints
    return view


def _is_inline_intj(raw: object, namespace: Mapping[str, object]) -> bool:
    if raw is None or type(raw) is Arg:
        return True
    if type(raw) is not str:
        return False
    text: str = raw
    node: ast.expr | None = None
    # a quoted annotation, postponed too (`x: "A(...)"` is the source text
    # `'"A(...)"'`), is read as Python's typing reads it: unquoted
    for _ in range(3):
        try:
            node = ast.parse(text.strip(), mode="eval").body
        except SyntaxError:
            return False
        if not (isinstance(node, ast.Constant) and type(node.value) is str):
            break
        text = node.value
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return node.value is None
    if not isinstance(node, ast.Call):
        return False
    func, path = node.func, []
    while isinstance(func, ast.Attribute):
        path.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return False
    # follow module members only, from their dicts: nothing is called or
    # evaluated, not even a module __getattr__
    found: object = namespace.get(func.id, _MISSING)
    for attr in reversed(path):
        if not isinstance(found, types.ModuleType):
            found = _MISSING
            break
        found = vars(found).get(attr, _MISSING)
    if found is _MISSING:  # not resolvable here: go by the spelling
        return (path[0] if path else func.id) == "Arg"
    return found is Arg


def resolve_annotations(
    jit_func: Any,
    annotations: Mapping[str, Arg] | None,
    spec_default: Spec = Spec.RUNTIME,
) -> tuple[ResolvedParam, ...]:
    """Resolves each kernel parameter's annotation.

    Args:
        jit_func: The Triton `JITFunction`.
        annotations: `Arg`s by parameter name, as `make_launcher` takes them;
            `check()` has already refused any value that is not an `Arg`.
        spec_default: `RUNTIME` or `NEVER`: the `Spec` of each fact that a
            runtime parameter's type can hold and nothing else decides.

    Returns:
        One `ResolvedParam` per kernel parameter, in signature order.

    Raises:
        UnsupportedKernel: An `Arg` or `None` is written in the kernel signature.
        ValueError: An unknown parameter name, an unsupported signature
            annotation, a field for the other kind of parameter, or a
            conflicting or impossible combination.
    """
    _imports.ensure_triton_imported()
    check_signature(jit_func)
    given = dict(annotations or {})
    unknown = set(given) - {param.name for param in jit_func.params}
    if unknown:
        raise ValueError(f"intj: unknown annotations parameter(s) {sorted(unknown)}")
    return tuple(
        _resolve_param(index, param, given.get(param.name, Arg()), spec_default)
        for index, param in enumerate(jit_func.params)
    )


def _resolve_param(
    index: int, param: Any, arg: Arg, spec_default: Spec
) -> ResolvedParam:
    """Resolves one parameter: its kind and Triton type from the signature, then `arg`."""
    name = cast(str, param.name)
    # the type Triton's binder stamps on the argument: `int`, `bool`, `float`,
    # `tl.int64`, `"tl.int64"`, pointer types, ... -- whatever it recognizes
    triton_type = cast(str, param.annotation_type)
    kind = "constexpr" if param.is_constexpr else "argument"
    if kind == "argument" and not triton_type:
        _check_signature_hint(param._param.annotation, name)
    if kind == "constexpr" and (arg.spec or arg.ptr_range):
        field = "spec" if arg.spec else "ptr_range"
        raise ValueError(
            f"intj: parameter {name!r} is a tl.constexpr; Arg({field}=...) "
            "applies to runtime parameters"
        )
    if kind == "argument" and arg.power_of_two_or_zero:
        raise ValueError(
            f"intj: parameter {name!r} is a runtime parameter; "
            "Arg(power_of_two_or_zero=...) applies to tl.constexpr parameters"
        )
    if triton_type and arg.type is not UNSET:
        raise ValueError(
            f"intj: parameter {name!r} has the Triton type {triton_type}; "
            "Arg(type=...) cannot replace it"
        )
    raw_type = _imports.tl.str_to_ty(triton_type, None) if triton_type else arg.type
    types = _canonical_types(raw_type, kind)
    baked = arg.value
    power = arg.power_of_two_or_zero
    if power and types is not None and not all(is_integer(ty) for ty in types):
        raise ValueError(
            f"intj: parameter {name!r} power_of_two_or_zero needs an integer type"
        )
    tag = () if baked is UNSET else canonical_value(baked)
    if baked is not UNSET:
        types = _baked_types(name, kind, types, baked)
        if power and (
            type(baked) is not int or not (baked == 0 or abs(baked).bit_count() == 1)
        ):
            raise ValueError(
                f"intj: parameter {name!r} baked value is not a power of two or zero"
            )
    modes = (
        (Spec.NEVER, Spec.NEVER, Spec.NEVER)  # no fact applies to a constexpr
        if kind == "constexpr"
        else _resolve_modes(
            name,
            _fixed_facts(param, triton_type),
            types,
            dict(cast("tuple[tuple[Fact, Spec], ...]", arg.spec)),
            spec_default,
            baked,
            arg.ptr_range,
        )
    )
    facts = tuple(
        (field, _FACT_AMOUNTS[field])
        for field, mode in zip(FACT_NAMES, modes)
        if mode is Spec.ASSUME
    )
    annotation = CanonicalAnnotation(
        kind,
        types,
        *modes,
        facts,
        power,
        tag,
        triton_typed=bool(triton_type),
        ptr_range=arg.ptr_range,
    )
    return ResolvedParam(name, index, annotation, baked)


def _check_signature_hint(raw: object, name: str) -> None:
    """Accepts a runtime parameter's unannotated or tensor-hinted signature.

    `check_signature` has already refused an intj annotation there.

    Raises:
        ValueError: Any other annotation Triton does not type.
    """
    if raw is inspect.Parameter.empty or _is_tensor_hint(raw):
        return
    raise ValueError(f"intj: parameter {name!r} has unsupported annotation {raw!r}")


def _fixed_facts(param: Any, triton_type: str) -> dict[str, str]:
    """Returns the facts Triton fixes at NEVER for a runtime parameter, each with why."""
    fixed: dict[str, str] = {}
    if triton_type:
        # Triton's binder keeps a typed parameter's annotated type and never
        # folds 1: `("i32",) + specialize_impl(...)[1:]`
        fixed["equal_to_one"] = f"its Triton type {triton_type}"
    if param.do_not_specialize_on_alignment:
        fixed["aligned_16"] = "do_not_specialize_on_alignment"
    if param.do_not_specialize:  # specialize=False drops the pointer range too
        fixed.update(dict.fromkeys(FACT_NAMES, "do_not_specialize"))
    return fixed


def _baked_types(
    name: str, kind: str, types: tuple[str | None, ...] | None, baked: object
) -> tuple[str | None, ...] | None:
    """Returns the type a baked value fixes.

    A runtime value is checked as `verify_annotation` checks a passed one: one
    declared type, range included; else the type Triton infers, which a union
    must list (any float is an fp32). A typed constexpr takes the narrowest
    declared type that fits.

    Raises:
        ValueError: The value fits no allowed type, or is a pointer.
    """
    if kind == "constexpr":
        if types is None:
            if (
                not isinstance(baked, (_imports.tl.dtype, _imports.JITFunction))
                and type(baked) is not str
            ):
                inferred_type(baked)  # Enforce Triton's scalar integer domain.
            return None
        matching = [ty for ty in types if fits(baked, ty)]
        if not matching:
            raise ValueError(f"intj: parameter {name!r} baked value does not fit type")
        return (min(matching, key=narrowness),)
    inferred = inferred_type(baked)
    if types is None or len(types) != 1:
        if types is not None and inferred not in types:
            raise ValueError(
                f"intj: parameter {name!r} baked value has no allowed type"
            )
        return (inferred,)
    if is_pointer(types[0]):
        raise ValueError(f"intj: parameter {name!r} cannot bake a pointer value")
    if not fits(baked, types[0]):
        raise ValueError(f"intj: parameter {name!r} baked value does not fit type")
    return types


def _resolve_modes(
    name: str,
    fixed: Mapping[str, str],
    types: tuple[str | None, ...] | None,
    entries: Mapping[Fact, Spec],
    spec_default: Spec,
    baked: object,
    ptr_range: bool,
) -> tuple[Spec, Spec, Spec]:
    """Resolves a runtime parameter's facts, in `FACT_NAMES` order.

    A `fixed` fact, or one the type cannot hold, is NEVER; any other takes
    its `spec` entry, else `spec_default`. A baked value then decides each
    `RUNTIME` fact it can hold.

    Raises:
        ValueError: An entry names a fact the type cannot hold, or sets a fixed
            fact to anything but NEVER; a dead `ptr_range`; ONE and DIV16 both
            assumed on an integer; or a baked value breaking an assumed fact.
    """
    # untyped, a value may be an integer or a pointer: every fact applies; an
    # allowlist holds a fact if one of its types does
    branches = types if types is not None else ("i32", "*fp32")
    holds = {
        field: any(fact_applies(branch, field) for branch in branches)
        for field in FACT_NAMES
    }
    for fact, spec in entries.items():
        if not holds[fact.value]:
            raise ValueError(
                f"intj: parameter {name!r}: {fact.name} does not apply to "
                f"type {list(branches)}"
            )
        if fact.value in fixed and spec is not Spec.NEVER:
            raise ValueError(
                f"intj: parameter {name!r}: {fixed[fact.value]} fixes "
                f"{fact.name} at NEVER; {spec.name} is refused"
            )
    # the default fills only the facts the type can hold and Triton leaves
    # open; an entry for any other fact can only be NEVER, checked above
    one, aligned, pointer_range = (
        entries.get(
            Fact(field),
            spec_default if holds[field] and field not in fixed else Spec.NEVER,
        )
        for field in FACT_NAMES
    )
    if ptr_range and (
        pointer_range is Spec.NEVER
        or baked is not UNSET
        or not holds["pointer_range_32"]
    ):
        raise ValueError(
            f"intj: parameter {name!r} has dead ptr_range: it needs a passed "
            "pointer whose RANGE32 is not NEVER"
        )
    for branch in branches:
        if (
            one is Spec.ASSUME
            and aligned is Spec.ASSUME
            and fact_applies(branch, "equal_to_one")
            and fact_applies(branch, "aligned_16")
        ):
            raise ValueError(f"intj: parameter {name!r} has impossible {branch} branch")
    if baked is not UNSET:
        assert types is not None
        ty, number = types[0], cast(int, baked)
        if one is Spec.ASSUME and fact_applies(ty, "equal_to_one") and baked != 1:
            raise ValueError(
                f"intj: parameter {name!r} baked value violates equal_to_one"
            )
        if aligned is Spec.ASSUME and fact_applies(ty, "aligned_16") and number % 16:
            raise ValueError(
                f"intj: parameter {name!r} baked value violates aligned_16"
            )
        # as Triton specializes a passed int: 1 folds into a constexpr, and a
        # multiple of 16 (0 and negatives too) is divisible by 16
        if one is Spec.RUNTIME and fact_applies(ty, "equal_to_one"):
            one = Spec.ASSUME if baked == 1 else Spec.NEVER
        if aligned is Spec.RUNTIME and fact_applies(ty, "aligned_16"):
            divisible = one is not Spec.ASSUME and number % 16 == 0
            aligned = Spec.ASSUME if divisible else Spec.NEVER
    return one, aligned, pointer_range
