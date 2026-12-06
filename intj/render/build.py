"""Build a rendered module's `.so`, and load it."""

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
    """Returns every header the rendered module can include, concatenated."""
    return b"".join(p.read_bytes() for p in sorted(RUNTIME.glob("*.h")))


@functools.lru_cache(maxsize=2)
def compiler_path(language: str) -> str:
    """Returns the `"c"` or `"c++"` compiler triton would invoke.

    Raises:
        RuntimeError: No such compiler is found.
    """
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
    except Exception:  # pragma: no cover - compiler without --version
        version = ""
    return (str(cc), version)


#: The torch headers the runtime includes (`intj_runtime.h`,
#: `intj_thpvariable.h`): what a build needs to find, not a proxy for them.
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
    """Returns `(include_dirs, library_dirs)` for a build, or None.

    Checks torch's installed tree first to avoid importing
    `torch.utils.cpp_extension` (~55 ms) on standard layouts, and falls back
    to `cpp_extension` for out-of-tree or reorganized torch builds.
    """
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
        # not cached with torch: importing it costs ~55 ms
        from torch.utils import cpp_extension
    except Exception:  # pragma: no cover - torch without the build helpers
        return None
    includes = tuple(p for p in cpp_extension.include_paths() if os.path.isdir(p))
    libs = tuple(p for p in cpp_extension.library_paths() if os.path.isdir(p))
    if not libs or not _has_torch_headers(includes):
        return None
    return includes, libs


def require_cxx_toolchain() -> None:
    """Refuses where no module could build.

    Raises:
        UnsupportedKernel: No C++ compiler (Triton's finder returns a configured
            `CXX` unchanged, so the result is checked to be an executable), or
            no torch C++ headers.
    """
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
    """Loads the extension for this key, rendering and building it only if needed.

    The `.so` lands in `$TRITON_HOME/.triton/intj/<digest>/<kernel_module>/<kernel>`,
    so the artifact says where the kernel came from and which build it is. Its leaf name
    is the kernel's own name, because CPython derives `PyInit_<leaf>` from the
    last dotted component of the spec name -- that is also what `perf` and
    /proc/<pid>/maps show.
    """
    _imports.ensure_triton_imported()
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    # a sibling of triton's own cache
    triton_dir = Path(_imports.knobs.cache.get_triton_dir("intj"))
    directory = triton_dir / key.digest() / kernel_module
    so_path = directory / f"{key.module_name}{suffix}"
    if not so_path.exists():
        build(so_path, key)

    # Loading by hand, rather than through import_module, keeps the module out of
    # sys.modules.
    return launcher_base.load_extension(key.module_name, so_path)


def build(so_path: Path, key: RenderKey) -> None:
    """Renders and compiles, then installs both artifacts next to each other."""
    flags = build_flags(key.torch_version, key.triton, key.cxx_abi)
    src = context.render(key)
    binary = _compile_so_bytes(src, key.module_name, flags)
    so_path.parent.mkdir(parents=True, exist_ok=True)
    # The source is kept next to the binary: it is what you read when a launch
    # misbehaves, and what you recompile by hand to debug it.
    _install(src.encode(), so_path.with_name(f"{key.module_name}.cpp"))
    _install(binary, so_path)


def _compile_so_bytes(src: str, name: str, flags: Mapping[str, Any]) -> bytes:
    """Compiles `src` into shared-object bytes with Triton's compiler."""
    _imports.ensure_triton_imported()
    return Path(
        _imports.build.compile_so_from_src(src=src, name=name, **flags)
    ).read_bytes()


def _headers_flag(torch_version: str, triton: Sequence[Any]) -> str:
    """Returns a define that makes triton's compile cache key on the headers a build reads."""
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
    """Returns the compiler arguments for a rendered module.

    Every module is C++ against torch's headers, linked to `libc10` for the
    handful of error-path symbols `THPVariable_Unpack` pulls in.  Those are the
    reason it cannot be header-only -- torch loads libc10 `RTLD_LOCAL`, so an
    unlinked module builds fine and then fails at import with an undefined
    `throw_data_ptr_access_error`.  libtorch_cpu and libtorch_python are *not*
    needed.
    """
    toolchain = cxx_toolchain()
    assert toolchain is not None, "check() validated this"
    includes, libs = toolchain
    # No -falign-loops=64: measured 2026-09-27, it leaves the launch path's
    # instruction count unchanged -- the memo-hit path runs no loop -- and moves
    # rows +-1 ns either way by layout alone.
    return {
        "language": "c++",
        "include_dirs": [str(RUNTIME), *includes],
        "library_dirs": list(libs),
        "libraries": ["c10"],
        "ccflags": [
            # triton puts its own -std=c++17 early and appends ccflags last, so
            # this wins.  torch >= 2.14 needs c++20 to compile warning-clean.
            "-std=c++20",
            "-fvisibility=hidden",
            *_layout_flags(compiler_path("c++")),
            _headers_flag(torch_version, triton),
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}",
            *(f"-Wl,-rpath,{d}" for d in libs),
        ],
    }


#: Blocks in source order, not GCC's default trace layout. That gave the
#: 32-argument decode a 4.3 KB run with no taken branch, which the front end
#: decoded the slow way after any uop-cache miss: a launch cost that moved ~12 ns
#: with placement alone. Source order keeps the 32-argument rows within 2.4 ns
#: across 16 placements (benchmarks/journals/2026-11-30_simplified-codegen_0_*.md).
#: GCC's flag: passed only to a compiler that takes it (Clang refuses it).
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
    """Writes `content` to `path` atomically, so a racing build cannot be half-read."""
    staged = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    try:
        staged.write_bytes(content)
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
