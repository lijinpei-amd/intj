from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .annotation import (
    ASSUME,
    DIV16,
    NEVER,
    ONE,
    POWER_OF_TWO_OR_ZERO,
    PTR_RANGE,
    RANGE32,
    RUNTIME,
    Param,
)
from .launcher import make_launcher
from .options import MakeLauncherOptions

if TYPE_CHECKING:
    from .annotation import FLOAT_TYPES, INT_TYPES


def __getattr__(name: str) -> Any:
    if name in ("INT_TYPES", "FLOAT_TYPES"):
        from . import annotation

        return getattr(annotation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "make_launcher",
    "MakeLauncherOptions",
    "Param",
    "RUNTIME",
    "ASSUME",
    "NEVER",
    "ONE",
    "DIV16",
    "RANGE32",
    "PTR_RANGE",
    "POWER_OF_TWO_OR_ZERO",
    "INT_TYPES",
    "FLOAT_TYPES",
    "__version__",
]
