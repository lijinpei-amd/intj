"""`RenderContext`: what `entry.c.jinja` renders from, derived from a `RenderKey`.

The split is fixed: `RenderContext` computes every value the template prints
or branches on (counts, offsets, slots, flags, which decoder and which checks a
parameter gets), and contains no C.  The template writes all the C, branching
on those values and interpolating them, and computes nothing.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path

from ..annotation import CanonicalAnnotation, Spec
from ..scalar_types import SCALARS, is_float, is_integer, is_pointer, narrowness
from .key import (
    BakedKernelParam,
    CacheKeyField,
    LauncherParamVariableArgument,
    RenderKey,
)

ENTRY_TEMPLATE = Path(__file__).parent / "entry.c.jinja"


def render(key: RenderKey) -> str:
    """Returns the C source of the module for `key`."""
    import jinja2

    context = RenderContext.from_key(key)
    template = jinja2.Template(
        ENTRY_TEMPLATE.read_text(), undefined=jinja2.StrictUndefined
    )
    # RenderKey supplies pass-through inputs; RenderContext supplies derived values.
    return template.render({**vars(key), **vars(context)})


@dataclasses.dataclass(frozen=True)
class KeyWrite:
    """Where one key field is or-ed in: a word of the key, and a shift into it."""

    word: int  # key_word_<word>
    bits: int  # the field's width
    shift: int  # its bit position in that word
    half: str = "lo"  # "lo" or "hi" 32-bit half for 1-byte fields
    half_shift: int = 0  # bit position within that 32-bit half

    @classmethod
    def into_word(cls, offset: int, width: int) -> KeyWrite:
        shift = offset % 8 * 8
        return cls(
            offset // 8,
            width * 8,
            shift,
            "hi" if shift >= 32 else "lo",
            shift % 32,
        )


@dataclasses.dataclass(frozen=True)
class TypeCode:
    """One Triton type name, classified for the C that tests and encodes it."""

    #: "none", "pointer", or a scalar's kind: "bool", "float", "signed" or
    #: "unsigned"
    kind: str
    name: str  # upper case: the INTJ_B_<name> constant
    width: str  # the scalar's bits: INT<width>_MIN
    #: a pointer's live torch ScalarType code; None if no live dtype has it
    dtype: int | None = None


@dataclasses.dataclass(frozen=True)
class Check:
    """One `verify_annotation` check on a decoded value."""

    test: str  # which C test; `check_expr` in entry.c.jinja spells each
    message: str  # what a failure says the argument violates
    error: str  # the Python exception it raises
    type: TypeCode | None = None  # the type a type test tests
    allowed: tuple[TypeCode, ...] = ()  # "allowlist": the types it may be


@dataclasses.dataclass(frozen=True)
class ParamView:
    """One parameter, with every decision its decode, checks and key need."""

    name: str
    index: int
    call_index: int | None = None
    memo: int | None = None
    constexpr: bool = False
    #: `intj_pack` decodes it: dynamic values and baked constexprs are not
    decoded: bool = False
    #: which reader decodes it: "auto_argument", "baked", "constexpr",
    #: "typed_float", "typed_int" or "argument"
    decoder: str = ""
    #: keys its power-of-two-or-zero code, from the value's magnitude and sign
    pow2_code: bool = False
    #: a scalar Triton annotation of an unsigned type: the value converts the
    #: way Triton's launcher extracts it
    typed_unsigned: bool = False
    #: declared one pointer type: refuses what Triton's launcher refuses as an address
    pointer_only: bool = False
    #: baked arguments: the value's INTJ_VALUE_<kind>, and its 64-bit hex constant
    baked_kind: str = ""
    baked_bits: str = ""
    #: tensor range measurement mode: 0 none, 1 storage size, 2 ptr_range()-first
    want_size: int = 0
    #: where its type code comes from: "constexpr" (the value's own),
    #: "choices", "fixed" or "infer"
    type_from: str = ""
    fixed_type: TypeCode | None = None
    type_choices: tuple[TypeCode, ...] = ()  # narrowest first: the first that fits wins
    checks: tuple[Check, ...] = ()
    one_code: bool = False  # an integer can key as INTJ_B_ONE
    one_tests_value: bool = False  # ... and only does if it is 1
    align_code: bool = False  # keys its 16-byte divisibility
    range_code: bool = False  # keys a tensor's 2 GiB range
    #: a keyed PTR_RANGE: its index in the observations a miss
    #: passes on, so compiling reuses what the key measured
    range_slot: int | None = None
    descriptor: KeyWrite | None = None
    payload: KeyWrite | None = None
    hidden_slot: int | None = None  # grid_py: its index in the fixed-value tuple
    dyn_slot: int | None = None  # a dynamic option parameter: its dynamic value


@dataclasses.dataclass(frozen=True)
class DynamicView:
    """One `dynamic_options` value, and where its kind and bits are keyed."""

    name: str
    memo: int
    kind: KeyWrite | None
    value: KeyWrite | None


@dataclasses.dataclass(frozen=True)
class RenderContext:
    """Every derived value `entry.c.jinja` reads alongside `RenderKey`.

    Fixed fields on purpose: a typo fails here instead of silently rendering an
    empty value into C (the template also runs with `StrictUndefined`).
    """

    params: tuple[ParamView, ...]
    dynamic: tuple[DynamicView, ...]
    #: "dims" (grid_arg_num), "cpp", "py" or "object" (one grid argument)
    grid_mode: str
    grid_count: int  # grid arguments of a call
    ncontrols: int
    launch_signature: str
    controls_doc: str
    device_write: KeyWrite
    nhidden: int
    nmemo: int
    nparams: int
    ndyn: int
    nslots: int
    nranges: int  # the range observations a miss passes on
    range_params: tuple[int, ...]  # parameter indices of each range slot

    @classmethod
    def from_key(cls, key: RenderKey) -> RenderContext:
        """Derives every value the template reads from `key`."""
        grid_mode = (
            "cpp"
            if key.grid_cpp is not None
            else "py"
            if key.grid_py_mode
            else "object"
            if key.grid_arg_num is None
            else "dims"
        )
        grid_count = {
            "cpp": len(key.grid_extra),
            "py": 0,
            "object": 1,
            "dims": key.grid_arg_num or 0,
        }[grid_mode]
        codes: dict[str, int] = {}
        for name, code in key.pointer_types:
            codes.setdefault(name, code)
        ranged = [
            p.index
            for p in key.variable_args
            if p.annotation.ptr_range
            and p.annotation.pointer_range_32 is Spec.RUNTIME
            and key.spec_pointer_range
        ]
        range_slots = {index: slot for slot, index in enumerate(ranged)}
        spec_key = key.spec_key
        views = (
            [
                _param_view(
                    p,
                    key,
                    codes,
                    spec_key.field_map(p.index),
                    range_slot=range_slots.get(p.index),
                )
                for p in key.variable_args
            ]
            + [
                ParamView(p.name, p.index, constexpr=True, hidden_slot=h)
                if p.annotation.kind == "constexpr"
                else _param_view(p, key, codes, {}, hidden_slot=h)
                for h, p in enumerate(key.baked_params)
            ]
            + [
                ParamView(opt.name, opt.kernel_param_index, constexpr=True, dyn_slot=d)
                for d, opt in enumerate(key.dynamic_options)
                if opt.kernel_param_index is not None
            ]
        )
        params = tuple(sorted(views, key=lambda v: v.index))
        dynamic = tuple(
            DynamicView(
                opt.name,
                opt.memo,
                _write((fields := spec_key.field_map(-1 - j)).get("exact_kind")),
                _write(fields.get("exact")),
            )
            for j, opt in enumerate(key.dynamic_options)
        )
        grid_controls = {
            "cpp": list(key.grid_extra),
            "py": [],
            "object": ["grid"],
            "dims": [f"grid_{'xyz'[i]}" for i in range(key.grid_arg_num or 0)],
        }[grid_mode]
        controls_doc = ", ".join(
            [
                "device",
                "stream",
                *{
                    "cpp": ["grid extras"],
                    "py": [],
                    "object": ["grid"],
                    "dims": ["grid dimensions"],
                }[grid_mode],
            ]
        )
        return cls(
            params=params,
            dynamic=dynamic,
            grid_mode=grid_mode,
            grid_count=grid_count,
            ncontrols=2 + grid_count,
            launch_signature=", ".join(
                [
                    "device",
                    "stream",
                    *grid_controls,
                    *(opt.name for opt in key.dynamic_options),
                    *(p.name for p in key.variable_args),
                ]
            ),
            controls_doc=controls_doc,
            device_write=KeyWrite.into_word(spec_key.device_offset, 1),
            nhidden=len(key.baked_params),
            nmemo=sum(p.memo is not None for p in key.variable_args)
            + len(key.dynamic_options),
            nparams=len(key.variable_args),
            ndyn=len(key.dynamic_options),
            nslots=max(sum(not p.constexpr for p in params), 1),
            nranges=len(ranged),
            range_params=tuple(ranged),
        )


def _type_code(ty: str | None, codes: Mapping[str, int]) -> TypeCode:
    if ty is None:
        return TypeCode("none", "NONE", "")
    if is_pointer(ty):
        return TypeCode("pointer", "", "", codes.get(ty))
    scalar = SCALARS[ty]
    return TypeCode(scalar.kind, ty.upper(), str(scalar.bits))


def _param_view(
    p: LauncherParamVariableArgument | BakedKernelParam,
    key: RenderKey,
    codes: Mapping[str, int],
    fields: Mapping[str, CacheKeyField],
    *,
    range_slot: int | None = None,
    hidden_slot: int | None = None,
) -> ParamView:
    verify = key.verify_annotation
    spec_pointer_range = bool(key.spec_pointer_range)
    a = p.annotation
    call_index = p.call_index if isinstance(p, LauncherParamVariableArgument) else None
    memo = p.memo if isinstance(p, LauncherParamVariableArgument) else None
    constexpr = a.kind == "constexpr"
    types = a.types
    typed = (
        types[0]
        if a.triton_typed
        and not a.baked_value
        and types is not None
        and len(types) == 1
        and types[0] is not None
        and not is_pointer(types[0])
        else None
    )
    baked_tag = str(a.baked_value[0]) if a.baked_value and not constexpr else None
    baked_bits = ""
    if baked_tag == "float64":
        baked_bits = f"0x{a.baked_value[1]}"
    elif baked_tag == "int":
        baked_bits = f"0x{int(str(a.baked_value[1])) & ((1 << 64) - 1):x}"
    elif baked_tag == "bool":
        baked_bits = "0x1" if a.baked_value[1] else "0x0"
    elif baked_tag == "none":
        baked_bits = "0x0"
    fixed_type = None
    if constexpr and types is None:
        type_from = "constexpr"
    elif constexpr and types is not None and len(types) > 1:
        type_from = "choices"
    elif types is not None and len(types) == 1:
        type_from = "fixed"
        fixed_type = _type_code(types[0], codes)
    else:
        type_from = "infer"
    descriptor = fields.get("descriptor")
    range_check = (a.pointer_range_32 is Spec.RUNTIME and spec_pointer_range) or (
        a.pointer_range_32 is Spec.ASSUME and verify
    )
    return ParamView(
        name=p.name,
        index=p.index,
        call_index=call_index,
        memo=memo,
        constexpr=constexpr,
        decoded=True,
        decoder=_decoder(a, typed),
        pow2_code=a.power_of_two_or_zero,
        typed_unsigned=typed is not None and typed.startswith("u"),
        pointer_only=types is not None and len(types) == 1 and is_pointer(types[0]),
        baked_kind={
            "none": "NONE",
            "bool": "BOOL",
            "int": "I64",
            "float64": "FP64",
        }.get(baked_tag or "", ""),
        baked_bits=baked_bits,
        want_size=2 if (a.ptr_range and range_check) else 1 if range_check else 0,
        type_from=type_from,
        fixed_type=fixed_type,
        type_choices=tuple(
            _type_code(ty, codes) for ty in sorted(types or (), key=narrowness)
        )
        if type_from == "choices"
        else (),
        checks=_checks(a, verify, codes),
        one_code=a.equal_to_one is not Spec.NEVER,
        one_tests_value=a.equal_to_one is Spec.RUNTIME,
        align_code=a.aligned_16 is Spec.RUNTIME,
        range_code=a.pointer_range_32 is Spec.RUNTIME and spec_pointer_range,
        range_slot=range_slot,
        descriptor=_write(descriptor),
        payload=_write(fields.get("payload")),
        hidden_slot=hidden_slot,
    )


def _write(field: CacheKeyField | None) -> KeyWrite | None:
    return KeyWrite.into_word(field.offset, field.width) if field is not None else None


def _decoder(a: CanonicalAnnotation, typed: str | None) -> str:
    if a.baked_value:
        return "baked"
    if a.kind == "constexpr":
        return "constexpr"
    if (
        a.types is None
        and not a.ptr_range
        and a.equal_to_one is Spec.RUNTIME
        and a.aligned_16 is Spec.RUNTIME
        and a.pointer_range_32 is Spec.RUNTIME
    ):
        return "auto_argument"
    if is_float(typed):
        return "typed_float"
    return "typed_int" if typed is not None else "argument"


def _checks(
    a: CanonicalAnnotation,
    verify: bool,
    codes: Mapping[str, int],
) -> tuple[Check, ...]:
    """The checks `verify_annotation` adds to a decoded value, in order."""
    if not verify or a.baked_value:
        return ()
    checks: list[Check] = []
    type_error = "ValueError" if a.power_of_two_or_zero else "TypeError"
    range_error = "ValueError" if a.power_of_two_or_zero else "OverflowError"
    # a Triton-typed value takes what Triton's launcher converts, a pointer
    # type included: any address, and a tensor of any dtype
    if a.types is not None and not a.triton_typed:
        if len(a.types) == 1:
            ty = a.types[0]
            code = _type_code(ty, codes)
            if is_integer(ty):
                checks += [
                    Check("integer_kind", "type", type_error),
                    Check("valid", "range", range_error, code),
                ]
            elif ty == "fp32":
                checks += [
                    Check("float_kind", "type", "TypeError"),
                    Check("valid", "range", "OverflowError", code),
                ]
            else:
                checks.append(Check("valid", "type", "TypeError", code))
        elif a.kind == "constexpr":
            checks.append(Check("constexpr_type", "type allowlist", type_error))
        else:
            allowed = tuple(
                _type_code(ty, codes)
                for ty in a.types
                if not is_pointer(ty) or ty in codes
            )
            checks.append(
                Check("allowlist", "type allowlist", "TypeError", None, allowed)
            )
    if a.power_of_two_or_zero:
        if a.types is None:
            checks.append(Check("integer_kind", "integer type", "ValueError"))
        checks.append(Check("power_of_two", "power_of_two_or_zero", "ValueError"))
    if a.kind == "argument":
        for fact, mode in a.fact_modes():
            if mode is Spec.ASSUME:
                checks.append(Check(fact, fact, "ValueError"))
    return tuple(checks)
