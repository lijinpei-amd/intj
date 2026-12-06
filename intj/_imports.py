from __future__ import annotations

import functools
import types
from typing import Any

from .errors import UnsupportedKernel

triton: Any = None
knobs: Any = None
tl: Any = None
driver: Any = None
build: Any = None
ASTSource: Any = None
make_backend: Any = None
JITFunction: Any = None
Autotuner: Any = None
Heuristics: Any = None
type_canonicalisation_dict: Any = None
native_specialize_impl: Any = None
cdiv: Any = None

torch: Any = None


def ensure_triton_imported() -> None:
    global triton, knobs, tl, driver, build, ASTSource, make_backend
    global JITFunction, Autotuner, Heuristics, type_canonicalisation_dict
    global native_specialize_impl, cdiv
    if triton is not None:
        return
    found = _find_triton()
    if isinstance(found, (ModuleNotFoundError, str)):
        suffix = f" (found {found})" if isinstance(found, str) else ""
        raise UnsupportedKernel(
            f"intj: Triton >=3.7 is required; install `intj[launcher]`{suffix}"
        ) from (found if isinstance(found, BaseException) else None)
    import triton.language as tl
    from triton import knobs
    from triton._C.libtriton import native_specialize_impl
    from triton._utils import type_canonicalisation_dict
    from triton.compiler import ASTSource, make_backend
    from triton.runtime import build
    from triton.runtime.autotuner import Autotuner, Heuristics
    from triton.runtime.driver import driver
    from triton.runtime.jit import JITFunction

    cdiv = found.cdiv
    triton = found


@functools.lru_cache(maxsize=None)
def _find_triton() -> types.ModuleType | ModuleNotFoundError | str:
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


def ensure_torch_imported() -> None:
    global torch
    if torch is None:
        import torch
