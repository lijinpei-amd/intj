"""Launches `@triton.jit` kernels through generated C entry points.

Exports:
    make_launcher: builds a launcher for a kernel.
    MakeLauncherOptions: every make_launcher keyword, as one value.
    ClassGlobalWarning: the warning for class-valued globals.
    Param: a per-parameter annotation, given in `make_launcher(annotations=)`.
    RUNTIME, ASSUME, NEVER: how a fact specializes (`intj.annotation.Spec`).
    ONE, DIV16, RANGE32, PTR_RANGE, POWER_OF_TWO_OR_ZERO: the specialization facts.
    INT_TYPES, FLOAT_TYPES: scalar type names, loaded lazily from `annotation`.
    __version__: the package version.
"""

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
from .render.plan import ClassGlobalWarning

if TYPE_CHECKING:
    from .annotation import FLOAT_TYPES, INT_TYPES


def __getattr__(name: str) -> Any:
    """Returns `INT_TYPES` or `FLOAT_TYPES`, imported from `annotation` on first use.

    Raises:
        AttributeError: `name` is neither.
    """
    if name in ("INT_TYPES", "FLOAT_TYPES"):
        from . import annotation

        return getattr(annotation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "make_launcher",
    "MakeLauncherOptions",
    "ClassGlobalWarning",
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
