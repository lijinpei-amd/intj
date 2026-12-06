from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from typing import Any, Literal

from ..annotation import CanonicalAnnotation


@dataclasses.dataclass(frozen=True)
class CacheKeyField:
    kind: str
    width: int
    offset: int = -1


@dataclasses.dataclass(frozen=True)
class KernelSpecKey:
    fields: tuple[tuple[int, CacheKeyField], ...]
    device_offset: int
    nwords: int

    def fields_of(self, owner: int) -> tuple[CacheKeyField, ...]:
        return tuple(
            sorted((f for i, f in self.fields if i == owner), key=lambda f: f.offset)
        )

    def field_map(self, owner: int) -> dict[str, CacheKeyField]:
        return {f.kind: f for i, f in self.fields if i == owner}


@dataclasses.dataclass(frozen=True)
class LauncherParamDynamicOption:
    name: str
    memo: int
    kernel_param_index: int | None = None


@dataclasses.dataclass(frozen=True)
class LauncherParamVariableArgument:
    name: str
    index: int
    call_index: int
    annotation: CanonicalAnnotation
    memo: int | None = None


@dataclasses.dataclass(frozen=True)
class BakedKernelParam:
    name: str
    index: int
    annotation: CanonicalAnnotation
    value: object = dataclasses.field(default=None, compare=False, hash=False)


@dataclasses.dataclass(frozen=True)
class GridCode:
    extras: tuple[str, ...]
    body: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Grid:
    mode: Literal["object", "dims", "cpp", "py"] = "object"
    dims: int | None = None
    code: GridCode | None = None
    fn: Any = dataclasses.field(default=None, compare=False, hash=False)

    @property
    def count(self) -> int:
        if self.mode == "cpp":
            return len(self.code.extras) if self.code else 0
        if self.mode == "dims":
            return self.dims or 0
        return 1 if self.mode == "object" else 0


@dataclasses.dataclass(frozen=True)
class RenderKey:
    target: tuple[Any, ...]
    options: str
    triton: tuple[Any, ...]
    compiler: tuple[str, ...]
    build_flags: tuple[str, ...]
    ext_suffix: str | None
    intj_sources: str

    module_name: str
    kernel_repr: str
    variable_args: tuple[LauncherParamVariableArgument, ...]
    spec_key: KernelSpecKey
    verify_annotation: bool
    spec_pointer_range: int
    driver_path: str
    launch_symbol: str
    error_symbol: str
    error_style: str
    torch_version: str
    cxx_abi: int
    python_version: tuple[int, int, int]
    free_threaded: bool
    baked_params: tuple[BakedKernelParam, ...] = ()
    dynamic_options: tuple[LauncherParamDynamicOption, ...] = ()
    pointer_types: tuple[tuple[str, int], ...] = ()
    grid: Grid = Grid()
    return_compiled: bool = False
    ndebug: bool = True

    @functools.lru_cache(maxsize=128)
    def digest(self) -> str:
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()
