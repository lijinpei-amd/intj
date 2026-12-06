"""Triton's scalar type names, as intj keys, checks and decodes them.

Every question intj asks of a canonical name (`"u1"`, `"i32"`, `"fp64"`,
`"*fp16"`) -- its kind, its width, whether a value fits it, which
specialization facts it can hold -- is answered here, from one table. A
pointer name is `"*"` plus its element's name; `None` is the type of None.
It also maps torch's dtype codes to the 5-bit index the spec key stores
(`dtype_index_table`).
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import math
from typing import Any

from . import _imports

_FLT_MAX = float.fromhex("0x1.fffffep+127")


@dataclasses.dataclass(frozen=True)
class Scalar:
    """One scalar type a launcher argument or constexpr can have.

    Attributes:
        name: Triton's canonical name.
        kind: `"bool"`, `"signed"`, `"unsigned"` or `"float"`.
        bits: Its width.
    """

    name: str
    kind: str
    bits: int


#: Every scalar name an annotation can resolve to, by name.
SCALARS = {
    s.name: s
    for s in (
        Scalar("u1", "bool", 1),
        *(Scalar(f"i{bits}", "signed", bits) for bits in (8, 16, 32, 64)),
        *(Scalar(f"u{bits}", "unsigned", bits) for bits in (8, 16, 32, 64)),
        Scalar("fp32", "float", 32),
        Scalar("fp64", "float", 64),
    )
}


def is_integer(name: str | None) -> bool:
    """Returns whether `name` is a signed or unsigned integer; `u1` is not."""
    scalar = SCALARS.get(name or "")
    return scalar is not None and scalar.kind in ("signed", "unsigned")


def is_float(name: str | None) -> bool:
    scalar = SCALARS.get(name or "")
    return scalar is not None and scalar.kind == "float"


def is_pointer(name: str | None) -> bool:
    return name is not None and name.startswith("*")


def fact_applies(name: str | None, fact: str) -> bool:
    """Returns whether a parameter of type `name` can hold the fact `fact`.

    `equal_to_one` applies to integers, `aligned_16` to integers and pointers,
    `pointer_range_32` to pointers; none to `u1`, a float or None.
    """
    if fact == "pointer_range_32":
        return is_pointer(name)
    if fact == "equal_to_one":
        return is_integer(name)
    return is_pointer(name) or is_integer(name)


def key_bytes(name: str | None) -> int:
    """Returns the bytes a constexpr of type `name` keys its value in; 0 for None."""
    if name is None:
        return 0
    return max(1, SCALARS[name].bits // 8)


def narrowness(name: str | None) -> tuple[int, str]:
    """Narrowest first, so the first type a value fits is the one it keys as.

    Only `u1`, the integers and `fp64` have a width here: `fp32`, pointers and
    None sort as width 0, by name. Rendered modules test types in this order.
    """
    if name is None:
        return (0, "")
    scalar = SCALARS.get(name)
    width = (
        scalar.bits
        if scalar is not None and (scalar.kind != "float" or scalar.bits == 64)
        else 0
    )
    return (width, name)


def fits(value: object, name: str | None) -> bool:
    """Returns whether `value` is in the range of the canonical type `name`.

    An fp32 (only an argument has one) takes any float but a finite one
    beyond fp32's largest, as `verify_annotation`'s range check does; the
    rest round.
    """
    if name is None:
        return value is None
    scalar = SCALARS.get(name)
    if scalar is None:
        return False
    if scalar.kind == "bool":
        return type(value) is bool
    if is_integer(name) and type(value) is int:
        bits = scalar.bits
        low = -(1 << (bits - 1)) if scalar.kind == "signed" else 0
        high = (1 << (bits - 1)) if scalar.kind == "signed" else (1 << bits)
        return low <= value < high
    if scalar.kind == "float" and type(value) is float:
        return scalar.bits == 64 or not math.isfinite(value) or abs(value) <= _FLT_MAX
    return False


def inferred_type(value: object) -> str | None:
    """Returns the type Triton infers for a runtime scalar.

    None, `u1`, `fp32` (any float, as Triton's launcher converts it), or the
    first of `i32`, `i64` and `u64` an int fits.

    Raises:
        ValueError: `value` is not a scalar, or an int beyond 64 bits.
    """
    if value is None:
        return None
    if type(value) is bool:
        return "u1"
    if type(value) is float:
        return "fp32"
    if type(value) is not int:
        raise ValueError(
            "intj: baked runtime value must be scalar int, float, bool, or None "
            "(outside Triton's scalar range)"
        )
    for name in ("i32", "i64", "u64"):
        if fits(value, name):
            return name
    raise ValueError("intj: baked integer is outside Triton's scalar range")


def triton_name(dtype: object) -> str | None:
    """Returns Triton's name for a torch dtype (`torch.float16` -> `"fp16"`), or None."""
    _imports.ensure_triton_imported()
    # `str(dtype)` is what triton's own canonicalize_dtype splits; the attribute
    # name is not
    return _imports.type_canonicalisation_dict.get(str(dtype).split(".")[-1])


#: How many dtype codes the C side reserves room for; mirrors INTJ_NDTYPES.
NDTYPES = 64


def dtype_code(dtype: Any) -> int:
    """Returns the `at::ScalarType` value of a `torch.dtype`, read off the singleton.

    `struct THPDtype { PyObject_HEAD at::ScalarType scalar_type; char name[65]; }`
    has been byte-identical since torch 1.13, and `ScalarType` is an
    `enum class : int8_t`.  `object.__basicsize__` is `sizeof(PyObject)` on
    every build, the free-threaded one included.
    """
    return ctypes.c_int8.from_address(id(dtype) + object.__basicsize__).value


@functools.lru_cache(maxsize=1)
def live_dtypes() -> dict[int, Any]:
    """Returns every `torch.dtype` the torch namespace names, by dtype code.

    Aliases (`torch.half`, `torch.float16`) are one object with one code.
    """
    _imports.ensure_torch_imported()
    torch = _imports.torch
    found: dict[int, Any] = {}
    for name in dir(torch):
        value: Any = getattr(torch, name, None)
        if isinstance(value, torch.dtype):
            code = dtype_code(value)
            if 0 <= code < NDTYPES:
                found[code] = value
    return found


@functools.lru_cache(maxsize=1)
def dtype_index_table() -> bytes:
    """Returns the table mapping torch dtype codes to 5-bit triton dtype indices.

    The spec key encodes this rather than torch's raw `ScalarType` code so that
    the dtype, the divisibility bit and the pointer-range bit fit in one byte: at
    six bits the pointer codes alone fill all 256 and leave nowhere for the
    scalar tags.  Torch is already at 45 of its 64 codes and adds them faster
    than triton grows element types, so the compact space also has the headroom
    the raw one no longer does.

    Two torch dtypes share an index exactly when triton canonicalizes them to the
    same type -- `bool`, `uint1` and `int1` are all `u1` -- which keeps the key
    as fine as triton's specialization and no finer.  `0xFF` means "triton does
    not take this dtype", and is the bound check the C side raises on.

    Built from the live torch and the installed triton, never hardcoded: what a
    module keys on has to describe the pair that is running now.

    Raises:
        RuntimeError: Triton has more than 32 element types.
    """
    _imports.ensure_triton_imported()
    table = bytearray(b"\xff" * NDTYPES)
    indices: dict[str, int] = {}
    dtypes = live_dtypes()
    for code in sorted(dtypes):  # code order, so the assignment is stable
        # `torch.chalf` and `torch.complex32` are one dtype, and only the
        # latter spelling is ever a key in triton's table.
        canon = triton_name(dtypes[code])
        if canon is None:
            continue
        table[code] = indices.setdefault(canon, len(indices))

    if len(indices) > 32:  # pragma: no cover - triton would have to double
        raise RuntimeError(
            f"intj: triton now has {len(indices)} element types, which no longer "
            "fit the spec key's 5-bit dtype index"
        )
    return bytes(table)
