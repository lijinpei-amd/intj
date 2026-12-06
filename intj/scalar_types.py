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
    name: str
    kind: str
    bits: int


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
    scalar = SCALARS.get(name or "")
    return scalar is not None and scalar.kind in ("signed", "unsigned")


def is_float(name: str | None) -> bool:
    scalar = SCALARS.get(name or "")
    return scalar is not None and scalar.kind == "float"


def is_pointer(name: str | None) -> bool:
    return name is not None and name.startswith("*")


def fact_applies(name: str | None, fact: str) -> bool:
    if fact == "pointer_range_32":
        return is_pointer(name)
    if fact == "equal_to_one":
        return is_integer(name)
    return is_pointer(name) or is_integer(name)


def key_bytes(name: str | None) -> int:
    if name is None:
        return 0
    return max(1, SCALARS[name].bits // 8)


def narrowness(name: str | None) -> tuple[int, str]:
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
    _imports.ensure_triton_imported()
    return _imports.type_canonicalisation_dict.get(str(dtype).split(".")[-1])


NDTYPES = 64


def dtype_code(dtype: Any) -> int:
    return ctypes.c_int8.from_address(id(dtype) + object.__basicsize__).value


@functools.lru_cache(maxsize=1)
def live_dtypes() -> dict[int, Any]:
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
    _imports.ensure_triton_imported()
    table = bytearray(b"\xff" * NDTYPES)
    indices: dict[str, int] = {}
    dtypes = live_dtypes()
    for code in sorted(dtypes):
        canon = triton_name(dtypes[code])
        if canon is None:
            continue
        table[code] = indices.setdefault(canon, len(indices))

    if len(indices) > 32:
        raise RuntimeError(
            f"intj: triton now has {len(indices)} element types, which no longer "
            "fit the spec key's 5-bit dtype index"
        )
    return bytes(table)
