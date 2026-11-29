"""Triton and torch, imported on first use and cached for the whole package.

Importing intj must import neither, so nothing imports them at module top. A
function that needs one calls `ensure_triton_imported()` or
`ensure_torch_imported()`, then reads the names below, which are None until
then. Read them through this module (`_imports.knobs`): `from ._imports import
knobs` copies the None.
"""

from __future__ import annotations

import functools
import sys
import types
from typing import Any

from .errors import UnsupportedKernel

# triton and torch ship no type information, so every name here is `Any`.
triton: Any = None
knobs: Any = None
tl: Any = None
driver: Any = None
build: Any = None
ASTSource: Any = None
make_backend: Any = None
JITFunction: Any = None
JITCallable: Any = None
KernelParam: Any = None
DependenciesFinder: Any = None
Autotuner: Any = None
Heuristics: Any = None
type_canonicalisation_dict: Any = None
native_specialize_impl: Any = None
ir: Any = None
#: `triton.cdiv` as first imported, so a later replacement can be told apart
cdiv: Any = None

torch: Any = None


def ensure_triton_imported() -> None:
    """Imports triton once and caches the names intj uses from it.

    Raises:
        UnsupportedKernel: Triton is missing or older than 3.7.  Found once
            per process: later calls raise the same refusal without looking
            again.
    """
    global triton, knobs, tl, driver, build, ASTSource, make_backend
    global JITFunction, JITCallable, KernelParam, DependenciesFinder
    global Autotuner, Heuristics, type_canonicalisation_dict
    global native_specialize_impl, cdiv, ir
    if triton is not None:
        return
    found = _find_triton()
    if isinstance(found, ModuleNotFoundError):
        raise _triton_required("") from found
    if isinstance(found, str):
        raise _triton_required(f" (found {found})")
    import triton.language as tl
    from triton import knobs
    from triton._C.libtriton import ir, native_specialize_impl
    from triton._utils import type_canonicalisation_dict
    from triton.compiler import ASTSource, make_backend
    from triton.runtime import build
    from triton.runtime.autotuner import Autotuner, Heuristics
    from triton.runtime.driver import driver
    from triton.runtime.jit import (
        DependenciesFinder,
        JITCallable,
        JITFunction,
        KernelParam,
    )

    cdiv = found.cdiv
    triton = found  # last: once it is set, so is every name above


def code_generator() -> Any:
    """Returns `triton.compiler.code_generator`, which only a compile reads.

    Imported here, not in `ensure_triton_imported`: triton loads it on its
    first compile, and a warm first call compiles nothing.
    """
    ensure_triton_imported()
    import triton.compiler.code_generator as code_generator

    return code_generator


@functools.lru_cache(maxsize=None)
def _find_triton() -> types.ModuleType | ModuleNotFoundError | str:
    """Returns triton, the error importing it, or its version if too old.

    Returning the refusal is what caches it: lru_cache caches no exception,
    and until triton loads every `make_launcher` call gets here.  The error
    is only ever a refusal's `__cause__`, never raised again, so its
    traceback stays the original import's.

    `make_launcher` calls it under `_STUB_LOCK`; another first caller racing
    that may run it again, which imports nothing twice and finds the same
    module, version or missing triton.
    """
    try:
        import triton as found
    except ModuleNotFoundError as e:
        if e.name != "triton":
            raise
        return e
    version = found.__version__
    if tuple(map(int, version.split(".")[:2])) < (3, 7):
        return version
    return found


def interpreted_function() -> Any:
    """Returns triton's `InterpretedFunction`, or None while nothing imported it.

    Only `@triton.jit` under `TRITON_INTERPRET=1` makes one, and it imports the
    class to do so; importing it here would cost every process's first
    launcher ~4 ms.
    """
    module = sys.modules.get("triton.runtime.interpreter")
    return getattr(module, "InterpretedFunction", None)


def _triton_required(found: str) -> Exception:
    return UnsupportedKernel(
        f"intj: Triton >=3.7 is required; install `intj[launcher]`{found}"
    )


def ensure_torch_imported() -> None:
    global torch
    if torch is None:
        import torch
