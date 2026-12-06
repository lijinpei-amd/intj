from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict

from .annotation import Param, Spec


@dataclasses.dataclass(frozen=True)
class MakeLauncherOptions:
    jit_func: Any
    options: Mapping[str, Any] | None = None
    dynamic_options: Sequence[str] = ()
    grid_arg_num: int | None = None
    grid_cpp: object | None = None
    grid_py: Callable[[dict[str, object]], object] | None = None
    annotations: Mapping[str, Param] | None = None
    spec_default: Spec = Spec.RUNTIME
    no_gpu: bool = False
    verify_annotation: bool = False
    return_compiled: bool = False
    ndebug: bool = True
    delayed: Callable[[], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        for name in ("options", "annotations"):
            value: object = getattr(self, name)
            if isinstance(value, Mapping):
                object.__setattr__(self, name, dict(value))
        if not isinstance(self.dynamic_options, str):
            try:
                object.__setattr__(self, "dynamic_options", tuple(self.dynamic_options))
            except TypeError:
                pass


class MakeLauncherKwargs(TypedDict, total=False):
    options: Mapping[str, Any] | None
    dynamic_options: Sequence[str]
    grid_arg_num: int | None
    grid_cpp: object | None
    grid_py: Callable[[dict[str, object]], object] | None
    annotations: Mapping[str, Param] | None
    spec_default: Spec
    no_gpu: bool
    verify_annotation: bool
    return_compiled: bool
    ndebug: bool


OPTION_FIELDS: frozenset[str] = frozenset(
    f.name for f in dataclasses.fields(MakeLauncherOptions)
) - {"jit_func", "delayed"}
