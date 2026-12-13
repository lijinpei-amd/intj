from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import sys
import sysconfig
import threading
import types
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import _imports
from .. import backend as backends
from ..scalar_types import is_pointer, live_dtypes, triton_name
from .build import build_flags, compiler_identity, load
from .key import BakedKernelParam, LauncherParamVariableArgument, RenderKey

if TYPE_CHECKING:
    from ..compile_options import CompileOptionsPlan
    from ..options import MakeLauncherOptions
    from .plan import RenderPlan


def _build_module(  # pyright: ignore[reportUnusedFunction]
    option: MakeLauncherOptions,
    b: RenderPlan,
    compile_options: CompileOptionsPlan,
    stub: types.ModuleType,
) -> types.ModuleType:
    jit_func = option.jit_func
    backend, target = backends.select(option.no_gpu)
    canonical_options = (
        compile_options.resolve_for_module(target, jit_func)
        if target is not None
        else None
    )
    module_name = jit_func.__name__
    if not (module_name.isidentifier() and module_name.isascii()):
        module_name = "kernel"
    torch_version = _torch_version()
    cxx_abi = _cxx_abi()
    triton = _triton_identity()
    flags = build_flags(torch_version, triton, cxx_abi)
    key = RenderKey(
        module_name=module_name,
        kernel_repr=f"{jit_func.__module__}.{jit_func.__qualname__}",
        plan=dataclasses.replace(
            b,
            baked_params=tuple(
                dataclasses.replace(p, value=None) for p in b.baked_params
            ),
            grid=dataclasses.replace(b.grid, fn=None),
        ),
        verify_annotation=option.verify_annotation,
        spec_pointer_range=int(backend.pointer_range),
        driver_path=backend.library_path(stub),
        launch_symbol=backend.launch_symbol,
        error_symbol=backend.error_symbol,
        error_style=backend.error_style,
        torch_version=torch_version,
        cxx_abi=cxx_abi,
        python_version=sys.version_info[:3],
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        pointer_types=_pointer_types((*b.variable_args, *b.baked_params)),
        return_compiled=option.return_compiled,
        ndebug=option.ndebug,
        target=(target.backend, target.arch, target.warp_size)
        if target is not None
        else ("host-only",),
        options=canonical_options.hash()
        if canonical_options is not None
        else "host-defaults",
        triton=triton,
        compiler=compiler_identity(flags["language"]),
        build_flags=tuple(flags["ccflags"]),
        ext_suffix=sysconfig.get_config_var("EXT_SUFFIX"),
        intj_sources=intj_sources(),
    )
    with _LOAD_LOCK:
        module = load(key, jit_func.__module__)
    if module._C_header_size() != stub._C_header_size():
        raise ImportError(
            f"intj: {module.__file__} disagrees with _intj_launcher_base on the launcher "
            "header; it was built by another intj -- delete it to rebuild"
        )
    return module


PACKAGE = Path(__file__).parent.parent


@functools.lru_cache(maxsize=1)
def intj_sources() -> str:
    return sources_digest(PACKAGE)


def sources_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if d != "__pycache__")
        prefix = os.path.relpath(directory, root)
        for name in sorted(f for f in files if f.endswith(".py")):
            with open(os.path.join(directory, name), "rb") as source:
                content = source.read()
            for part in (f"{prefix}/{name}".encode(), content):
                digest.update(len(part).to_bytes(8, "little"))
                digest.update(part)
    return digest.hexdigest()


def _cxx_abi() -> int:
    _imports.ensure_torch_imported()
    return int(_imports.torch._C._GLIBCXX_USE_CXX11_ABI)


def _torch_version() -> str:
    _imports.ensure_torch_imported()
    return str(_imports.torch.__version__)


def _pointer_types(
    params: Sequence[LauncherParamVariableArgument | BakedKernelParam],
) -> tuple[tuple[str, int], ...]:
    wanted = {
        ty[1:]
        for p in params
        for ty in p.annotation.types or ()
        if ty is not None and is_pointer(ty)
    }
    return tuple(
        sorted(
            ("*" + canonical, code)
            for code, dtype in live_dtypes().items()
            if (canonical := triton_name(dtype)) in wanted
        )
    )


@functools.lru_cache(maxsize=1)
def _triton_identity() -> tuple[Any, ...]:
    _imports.ensure_triton_imported()
    lib_file = getattr(sys.modules.get("triton._C.libtriton"), "__file__", None)
    libtriton = (
        Path(lib_file)
        if isinstance(lib_file, str)
        else Path(_imports.triton.__file__).parent / "_C" / "libtriton.so"
    )
    stat = libtriton.stat()
    return (_imports.triton.__version__, stat.st_size, stat.st_mtime)


_LOAD_LOCK = threading.Lock()
