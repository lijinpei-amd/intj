from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import threading
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import _imports, launcher_base
from ..errors import UnsupportedKernel
from . import context
from .key import RenderKey

RUNTIME = Path(__file__).parent.parent / "runtime"


def runtime_headers() -> bytes:
    return b"".join(p.read_bytes() for p in sorted(RUNTIME.glob("*.h")))


@functools.lru_cache(maxsize=2)
def compiler_path(language: str) -> str:
    _imports.ensure_triton_imported()
    cc = _imports.build._find_compiler(language)
    return str(cc[0] if isinstance(cc, tuple) else cc)


@functools.lru_cache(maxsize=2)
def compiler_identity(language: str = "c") -> tuple[str, ...]:
    cc = compiler_path(language)
    try:
        version = subprocess.run(
            [cc, "--version"], capture_output=True, text=True
        ).stdout.splitlines()[0]
    except Exception:
        version = ""
    return (str(cc), version)


_TORCH_HEADERS = (
    "ATen/core/Tensor.h",
    "c10/core/StorageImpl.h",
    "c10/core/TensorImpl.h",
    "c10/util/MaybeOwned.h",
    "torch/version.h",
)


def _has_torch_headers(includes: Sequence[str]) -> bool:
    return all(
        any(os.path.isfile(os.path.join(d, h)) for d in includes)
        for h in _TORCH_HEADERS
    )


@functools.lru_cache(maxsize=1)
def cxx_toolchain() -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    try:
        compiler_path("c++")
    except Exception:
        return None
    _imports.ensure_torch_imported()
    if "torch.utils.cpp_extension" not in sys.modules:
        torch_file = getattr(_imports.torch, "__file__", None)
        if isinstance(torch_file, str):
            root = os.path.dirname(os.path.abspath(torch_file))
            lib = os.path.join(root, "lib")
            include = os.path.join(root, "include")
            includes = (
                include,
                os.path.join(include, "torch", "csrc", "api", "include"),
            )
            if os.path.isdir(lib) and _has_torch_headers(includes):
                return includes, (lib,)
    try:
        from torch.utils import cpp_extension
    except Exception:
        return None
    includes = tuple(p for p in cpp_extension.include_paths() if os.path.isdir(p))
    libs = tuple(p for p in cpp_extension.library_paths() if os.path.isdir(p))
    if not libs or not _has_torch_headers(includes):
        return None
    return includes, libs


def require_cxx_toolchain() -> None:
    try:
        compiler = compiler_path("c++")
    except RuntimeError as error:
        raise UnsupportedKernel(
            f"intj: a launcher builds as C++ and needs a C++ compiler: {error}"
        ) from error
    if shutil.which(compiler) is None:
        raise UnsupportedKernel(
            "intj: a launcher builds as C++ and needs a C++ compiler: "
            f"{compiler!r} is not an executable (check $CXX)"
        )
    if cxx_toolchain() is None:
        raise UnsupportedKernel(
            "intj: a launcher builds against torch and needs torch's C++ headers "
            f"({', '.join(_TORCH_HEADERS)}) and library directory; this torch "
            "ships none, or torch.utils.cpp_extension fails to import"
        )


def load(key: RenderKey, kernel_module: str) -> types.ModuleType:
    _imports.ensure_triton_imported()
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    triton_dir = Path(_imports.knobs.cache.get_triton_dir("intj"))
    directory = triton_dir / key.digest() / kernel_module
    so_path = directory / f"{key.module_name}{suffix}"
    if not so_path.exists():
        build(so_path, key)

    return launcher_base.load_extension(key.module_name, so_path)


def build(so_path: Path, key: RenderKey) -> None:
    flags = build_flags(key.torch_version, key.triton, key.cxx_abi)
    src = context.render(key)
    binary = _compile_so_bytes(src, key.module_name, flags)
    so_path.parent.mkdir(parents=True, exist_ok=True)
    _install(src.encode(), so_path.with_name(f"{key.module_name}.cpp"))
    _install(binary, so_path)


def _compile_so_bytes(src: str, name: str, flags: Mapping[str, Any]) -> bytes:
    _imports.ensure_triton_imported()
    return Path(
        _imports.build.compile_so_from_src(src=src, name=name, **flags)
    ).read_bytes()


def _headers_flag(torch_version: str, triton: Sequence[Any]) -> str:
    identity = [
        hashlib.sha256(runtime_headers()).hexdigest(),
        torch_version,
        list(triton),
    ]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
    return f"-DINTJ_HEADERS=0x{digest}"


def build_flags(
    torch_version: str, triton: Sequence[Any], cxx_abi: int
) -> dict[str, Any]:
    toolchain = cxx_toolchain()
    assert toolchain is not None, "check() validated this"
    includes, libs = toolchain
    return {
        "language": "c++",
        "include_dirs": [str(RUNTIME), *includes],
        "library_dirs": list(libs),
        "libraries": ["c10"],
        "ccflags": [
            "-std=c++20",
            "-fvisibility=hidden",
            *_layout_flags(compiler_path("c++")),
            _headers_flag(torch_version, triton),
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}",
            *(f"-Wl,-rpath,{d}" for d in libs),
        ],
    }


_LAYOUT_FLAG = "-freorder-blocks-algorithm=simple"


@functools.lru_cache(maxsize=4)
def _layout_flags(compiler: str) -> tuple[str, ...]:
    try:
        probe = subprocess.run(
            [compiler, _LAYOUT_FLAG, "-x", "c++", "-fsyntax-only", "-"],
            input="",
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    return (_LAYOUT_FLAG,) if probe.returncode == 0 else ()


def _install(content: bytes, path: Path) -> None:
    staged = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    try:
        staged.write_bytes(content)
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
