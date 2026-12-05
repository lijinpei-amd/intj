"""Argument annotations understood by intj launchers.

`make_launcher(annotations={name: Param(...)}, spec_default=...)` is the only
source of intj annotations. `resolve_annotations` combines them with the
kernel signature and Triton's `do_not_specialize*` into one
`CanonicalAnnotation` per parameter.
"""

from __future__ import annotations

import dataclasses
import enum
import struct
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _imports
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
    """How a parameter's fact specializes.

    `RUNTIME` compiles the fact in when the call's value has it, and keys it;
    `ASSUME` always compiles it in, a promise unless `verify_annotation=True`;
    `NEVER` disables it. `POWER_OF_TWO_OR_ZERO` uses `ASSUME` to select an
    exact one-byte constexpr encoding and accepts `NEVER` to disable it.
    """

    RUNTIME = "runtime"
    ASSUME = "assume"
    NEVER = "never"


class Fact(str, enum.Enum):
    """A property used to specialize a parameter or encode its key.

    `ONE` folds an integer equal to 1 to a constexpr. `DIV16` records
    divisibility of an integer or data pointer by 16. `RANGE32` measures
    tensor storage size and `PTR_RANGE` uses Triton's method-first range
    check. Both produce `tt.pointer_range = 32` when the range fits.
    `POWER_OF_TWO_OR_ZERO` promises an integer constexpr of 0 or +-2**k.
    """

    ONE = "equal_to_one"
    DIV16 = "aligned_16"
    RANGE32 = "pointer_range_32"
    PTR_RANGE = "ptr_range"
    POWER_OF_TWO_OR_ZERO = "power_of_two_or_zero"

    @staticmethod
    def resolve_one(
        name: str,
        types: tuple[str | None, ...],
        fixed: Mapping[str, str],
        spec: Spec | None,
        spec_default: Spec,
        baked: object,
    ) -> Spec:
        """Resolves ONE and folds its mode when the value is baked."""
        mode = Fact._resolve_spec_imp(name, Fact.ONE, types, fixed, spec, spec_default)
        if baked is UNSET or mode is Spec.NEVER:
            return mode
        return Fact._resolve_baked_spec_impl(name, Fact.ONE, mode, baked == 1)

    @staticmethod
    def resolve_div16(
        name: str,
        types: tuple[str | None, ...],
        fixed: Mapping[str, str],
        spec: Spec | None,
        spec_default: Spec,
        baked: object,
    ) -> Spec:
        """Resolves DIV16 and folds its mode when the value is baked."""
        mode = Fact._resolve_spec_imp(
            name, Fact.DIV16, types, fixed, spec, spec_default
        )
        if baked is UNSET or mode is Spec.NEVER:
            return mode
        return Fact._resolve_baked_spec_impl(
            name, Fact.DIV16, mode, cast(int, baked) % 16 == 0
        )

    @staticmethod
    def resolve_range32(
        name: str,
        types: tuple[str | None, ...],
        fixed: Mapping[str, str],
        spec: Spec | None,
        spec_default: Spec,
    ) -> Spec:
        """Resolves the storage-size range mode using the launcher default."""
        return Fact._resolve_spec_imp(
            name, Fact.RANGE32, types, fixed, spec, spec_default
        )

    @staticmethod
    def resolve_ptr_range(
        name: str,
        types: tuple[str | None, ...],
        fixed: Mapping[str, str],
        entries: Mapping[Fact, Spec],
    ) -> Spec:
        """Resolves the opt-in range measurement which shares RANGE32's attribute."""
        mode = Fact._resolve_spec_imp(
            name, Fact.PTR_RANGE, types, fixed, entries.get(Fact.PTR_RANGE), Spec.NEVER
        )
        if (
            mode is not Spec.NEVER
            and entries.get(Fact.RANGE32, Spec.NEVER) is not Spec.NEVER
        ):
            raise ValueError(
                f"intj: parameter {name!r}: choose either RANGE32 or PTR_RANGE"
            )
        return mode

    @staticmethod
    def resolve_power_of_two_or_zero(
        name: str,
        kind: str,
        types: tuple[str | None, ...] | None,
        spec: Spec | None,
        baked: object,
    ) -> bool:
        """Resolves compact constexpr encoding against the declared type allowlist."""
        if spec is None:
            return False
        if kind != "constexpr":
            raise ValueError(
                f"intj: parameter {name!r}: POWER_OF_TWO_OR_ZERO applies to tl.constexpr parameters"
            )
        if spec is Spec.RUNTIME:
            raise ValueError(
                f"intj: parameter {name!r}: POWER_OF_TWO_OR_ZERO requires ASSUME or NEVER"
            )
        if spec is Spec.NEVER:
            return False
        if types is not None and not all(is_integer(ty) for ty in types):
            raise ValueError(
                f"intj: parameter {name!r} power_of_two_or_zero needs an integer type"
            )
        if baked is not UNSET and (
            type(baked) is not int or not (baked == 0 or abs(baked).bit_count() == 1)
        ):
            raise ValueError(
                f"intj: parameter {name!r} baked value is not a power of two or zero"
            )
        return True

    @staticmethod
    def _resolve_spec_imp(
        name: str,
        fact: Fact,
        types: tuple[str | None, ...],
        fixed: Mapping[str, str],
        spec: Spec | None,
        default: Spec,
    ) -> Spec:
        """Resolves the shared mode rules for runtime facts."""
        field = Fact.RANGE32.value if fact is Fact.PTR_RANGE else fact.value
        applies = any(fact_applies(ty, field) for ty in types)
        restriction = fixed.get(field)
        if spec is None:
            return default if applies and restriction is None else Spec.NEVER
        if not applies:
            raise ValueError(
                f"intj: parameter {name!r}: {fact.name} does not apply to type {list(types)}"
            )
        if restriction is not None and spec is not Spec.NEVER:
            raise ValueError(
                f"intj: parameter {name!r}: {restriction} fixes "
                f"{fact.name} at NEVER; {spec.name} is refused"
            )
        return spec

    @staticmethod
    def _resolve_baked_spec_impl(
        name: str, fact: Fact, spec: Spec, holds: bool
    ) -> Spec:
        if spec is Spec.ASSUME and not holds:
            raise ValueError(
                f"intj: parameter {name!r} baked value violates {fact.value}"
            )
        return Spec.ASSUME if holds else Spec.NEVER


RUNTIME = Spec.RUNTIME
ASSUME = Spec.ASSUME
NEVER = Spec.NEVER
ONE = Fact.ONE
DIV16 = Fact.DIV16
RANGE32 = Fact.RANGE32
PTR_RANGE = Fact.PTR_RANGE
POWER_OF_TWO_OR_ZERO = Fact.POWER_OF_TWO_OR_ZERO

#: The normalized runtime fact fields in compiler and renderer order.
FACT_NAMES: tuple[str, ...] = tuple(fact.value for fact in (ONE, DIV16, RANGE32))


@dataclasses.dataclass(frozen=True)
class _Unset:
    """The type of `UNSET`: a field left unspecified, distinct from `None`."""


UNSET = _Unset()


def _spec_items(value: object) -> tuple[tuple[Fact, Spec], ...]:
    # each pair is read from its tuple storage, checked, and merged as read: a
    # dict() first would merge a str equal to a member (`"aligned_16" == DIV16`),
    # and a tuple subclass's own `__iter__` or `__getitem__` could differ
    if isinstance(value, Mapping):
        given: list[object] = list(cast("Mapping[object, object]", value).items())
    elif isinstance(value, tuple):
        given = list(cast("tuple[object, ...]", value))
    else:
        given = [None]
    pairs: list[tuple[object, object]] = []
    for pair in given:
        if not (isinstance(pair, tuple) and tuple.__len__(pair) == 2):
            pairs = []
            break
        pairs.append((tuple.__getitem__(pair, 0), tuple.__getitem__(pair, 1)))
    if len(pairs) != len(given) or not all(
        type(fact) is Fact and type(spec) is Spec for fact, spec in pairs
    ):
        raise TypeError(
            "intj: Param spec must map Fact members to RUNTIME, ASSUME or NEVER"
        )
    items: dict[Fact, Spec] = {}
    for fact, spec in cast("list[tuple[Fact, Spec]]", pairs):
        if fact in items:
            raise ValueError(f"intj: Param spec names {fact.name} twice")
        items[fact] = spec
    return tuple((fact, items[fact]) for fact in Fact if fact in items)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Param:
    """An intj annotation of one kernel parameter, given in `annotations=`.

    Every field is optional. The kernel signature decides whether the
    parameter is a `tl.constexpr` or a runtime argument. Each fact applies
    to one of those kinds.

    Attributes:
        type: A dtype, pointer type or `None`, or a nonempty sequence of them
            as an allowlist (`INT_TYPES`); `UNSET` keeps Triton's inference.
            Refused on a parameter with a Triton type annotation.
        spec: Each listed fact's `Spec`. Given as a mapping, stored as
            `((fact, spec), ...)` in `Fact` order. Omitted runtime facts use
            `spec_default` where applicable. `PTR_RANGE` and
            `POWER_OF_TWO_OR_ZERO` are opt-in.
        value: A value baked into the module, removing the parameter from the
            call.

    Raises:
        TypeError: `spec` does not map `Fact`s to `Spec`s, or `value` is unhashable.
        ValueError: `type` is an empty sequence, or `spec` names a fact twice.
    """

    # a Triton pointer type is unhashable: equality compares it, the hash does not
    type: Any = dataclasses.field(default=UNSET, hash=False)
    spec: Mapping[Fact, Spec] | tuple[tuple[Fact, Spec], ...] = ()
    value: object = UNSET

    def __post_init__(self) -> None:
        value = self.type
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            value = tuple(value)
            if not value:
                raise ValueError("intj: type sequence must not be empty")
            object.__setattr__(self, "type", value)
        object.__setattr__(self, "spec", _spec_items(self.spec))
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

    `equal_to_one`, `aligned_16` and `pointer_range_32` hold the runtime
    modes. `ptr_range` selects the measurement for the resolved range mode.
    """

    kind: str
    types: tuple[str | None, ...] | None
    equal_to_one: Spec
    aligned_16: Spec
    pointer_range_32: Spec
    power_of_two_or_zero: bool
    baked_value: tuple[object, ...]
    key_fields: tuple[CacheKeyField, ...] = ()
    #: a tl.constexpr named in `dynamic_options`: passed and keyed with the
    #: dynamic values, not among the kernel arguments
    dynamic: bool = False
    #: the type comes from a Triton annotation (`x: float`): values convert
    #: the way Triton's launcher extracts them
    triton_typed: bool = False
    #: An active PTR_RANGE uses the tensor's ptr_range() when available.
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


def resolve_annotations(
    jit_func: Any,
    annotations: Mapping[str, Param] | None,
    spec_default: Spec = Spec.RUNTIME,
) -> tuple[ResolvedParam, ...]:
    """Resolves each kernel parameter's annotation.

    Triton's parameter metadata supplies the signature types and constexpr flags.

    Args:
        jit_func: The Triton `JITFunction`.
        annotations: `Param`s by parameter name, as `make_launcher` takes them;
            `check()` has already refused any value that is not a `Param`.
        spec_default: `RUNTIME` or `NEVER`: the `Spec` of each fact that a
            runtime parameter's type can hold and nothing else decides.

    Returns:
        One `ResolvedParam` per kernel parameter, in signature order.

    Raises:
        ValueError: An unknown parameter name, an unsupported type, a field for
            the other kind of parameter, or a conflicting combination.
    """
    _imports.ensure_triton_imported()
    given = dict(annotations or {})
    unknown = set(given) - {param.name for param in jit_func.params}
    if unknown:
        raise ValueError(f"intj: unknown annotations parameter(s) {sorted(unknown)}")
    return tuple(
        _resolve_param(index, param, given.get(param.name, Param()), spec_default)
        for index, param in enumerate(jit_func.params)
    )


def _resolve_param(
    index: int,
    param: Any,
    arg: Param,
    spec_default: Spec,
) -> ResolvedParam:
    """Resolves the baked value, types, and specialization facts in order."""
    name = cast(str, param.name)
    baked = arg.value
    tag = () if baked is UNSET else canonical_value(baked)

    kind = "constexpr" if param.is_constexpr else "argument"
    triton_type = cast(str, param.annotation_type)
    if triton_type and arg.type is not UNSET:
        raise ValueError(
            f"intj: parameter {name!r} has the Triton type {triton_type}; "
            "Param(type=...) cannot replace it"
        )
    raw_type = _imports.tl.str_to_ty(triton_type, None) if triton_type else arg.type
    declared_types = _canonical_types(raw_type, kind)
    types = (
        declared_types
        if baked is UNSET
        else _baked_types(name, kind, declared_types, baked)
    )

    entries = dict(cast("tuple[tuple[Fact, Spec], ...]", arg.spec))
    power_spec = entries.pop(POWER_OF_TWO_OR_ZERO, None)
    if kind == "constexpr" and entries:
        raise ValueError(
            f"intj: parameter {name!r}: {next(iter(entries)).name} applies to runtime parameters"
        )
    power = Fact.resolve_power_of_two_or_zero(
        name, kind, declared_types, power_spec, baked
    )
    if kind == "constexpr":
        one = aligned = pointer_range = Spec.NEVER
        ptr_range = False
    else:
        one, aligned, pointer_range, ptr_range = _resolve_runtime_facts(
            name,
            _fixed_facts(param, triton_type),
            types,
            entries,
            spec_default,
            baked,
        )
    annotation = CanonicalAnnotation(
        kind=kind,
        types=types,
        equal_to_one=one,
        aligned_16=aligned,
        pointer_range_32=pointer_range,
        power_of_two_or_zero=power,
        baked_value=tag,
        triton_typed=bool(triton_type),
        ptr_range=ptr_range,
    )
    return ResolvedParam(name, index, annotation, baked)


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
            # `canonical_value` let only an int through that this can refuse
            if type(baked) is int:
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


def _resolve_runtime_facts(
    name: str,
    fixed: Mapping[str, str],
    types: tuple[str | None, ...] | None,
    entries: Mapping[Fact, Spec],
    spec_default: Spec,
    baked: object,
) -> tuple[Spec, Spec, Spec, bool]:
    """Resolves runtime facts and checks that their modes can coexist."""
    # An untyped argument may be an integer or a pointer, so every fact applies.
    branches = types if types is not None else ("i32", "*fp32")
    one = Fact.resolve_one(name, branches, fixed, entries.get(ONE), spec_default, baked)
    aligned = Fact.resolve_div16(
        name, branches, fixed, entries.get(DIV16), spec_default, baked
    )
    storage = Fact.resolve_range32(
        name, branches, fixed, entries.get(RANGE32), spec_default
    )
    method = Fact.resolve_ptr_range(name, branches, fixed, entries)
    if one is Spec.ASSUME and aligned is Spec.ASSUME:
        for branch in branches:
            if is_integer(branch):
                raise ValueError(
                    f"intj: parameter {name!r} has impossible {branch} branch"
                )
    use_ptr_range = method is not Spec.NEVER
    return one, aligned, method if use_ptr_range else storage, use_ptr_range
