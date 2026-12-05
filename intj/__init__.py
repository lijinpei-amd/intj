"""Launches `@triton.jit` kernels through generated C entry points.

Exports:
    make_launcher: builds a launcher for a kernel.
    MakeLauncherOptions: every make_launcher keyword, as one value.
    ClassGlobalWarning: the warning for class-valued globals.
    Arg: a per-parameter annotation, given in `make_launcher(annotations=)`.
    RUNTIME, ASSUME, NEVER: how a fact specializes (`intj.annotation.Spec`).
    ONE, DIV16, RANGE32: the facts (`intj.annotation.Fact`).
    INT_TYPES, FLOAT_TYPES: scalar type names, loaded lazily from `annotation`.
    __version__: the package version.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__
from .annotation import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg
from .launcher import make_launcher
from .plan import ClassGlobalWarning
from .options import MakeLauncherOptions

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
    "Arg",
    "RUNTIME",
    "ASSUME",
    "NEVER",
    "ONE",
    "DIV16",
    "RANGE32",
    "INT_TYPES",
    "FLOAT_TYPES",
    "__version__",
]
