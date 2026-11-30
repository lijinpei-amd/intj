"""Build a rendered module's `.so`, and load it."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import _imports, launcher_base
from ..errors import UnsupportedKernel
from .context import render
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
    find_compiler = getattr(_imports.build, "_find_compiler", None)
    if find_compiler is not None:
        cc = find_compiler(language)
        return str(cc[0] if isinstance(cc, tuple) else cc)
    variable, candidates = (
        ("CC", ("gcc", "clang")) if language == "c" else ("CXX", ("g++", "clang++"))
    )
    configured = os.environ.get(variable)
    if configured is not None:
        return configured
    for candidate in candidates:
        found = shutil.which(candidate)
        if found is not None:
            return found
    raise RuntimeError(f"Failed to find {language} compiler; set {variable}")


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
def cxx_toolchain() -> tuple[list[str], list[str]] | None:
    """Returns (include dirs, library dirs) for a build, or None.

    Both come from the loaded torch rather than from `torch.__file__`, so a torch
    that reorganises its tree, or one built out of tree, keeps working.  Only a
    build needs this; `check()` and keying the module need only
    `cxx_lib_dirs`.
    """
    try:
        compiler_path("c++")
    except Exception:
        return None
    try:
        # not cached with torch: importing it costs ~55 ms
        from torch.utils import cpp_extension
    except Exception:  # pragma: no cover - torch without the build helpers
        return None
    includes = [p for p in cpp_extension.include_paths() if os.path.isdir(p)]
    libs = [p for p in cpp_extension.library_paths() if os.path.isdir(p)]
    if not libs or not _has_torch_headers(includes):
        return None
    return (includes, libs)


@functools.lru_cache(maxsize=1)
def cxx_lib_dirs() -> tuple[str, ...] | None:
    """Returns `cxx_toolchain()`'s library dirs, or None.

    `check()`, and the rpath the module's digest records, need only
    these, so a first call whose `.so` is already on disk should not pay ~55 ms
    for `torch.utils.cpp_extension`.  Where `_lib_dirs_without_cpp_extension`
    is certain of the answer it is used; anywhere else this asks
    `cxx_toolchain`.  `build_flags` checks the two agree before any build.

    None exactly where `cxx_toolchain()` is None, but for one case: a
    cpp_extension that is installed but fails to import (setuptools under
    `SETUPTOOLS_USE_DISTUTILS=stdlib` on 3.12, a torch without `filelock`).
    Never importing it, this says yes there; a build then raises
    `UnsupportedKernel`.
    """
    try:
        compiler_path("c++")
    except Exception:
        return None
    libs = _lib_dirs_without_cpp_extension()
    if libs is not None:
        return libs
    toolchain = cxx_toolchain()
    return None if toolchain is None else tuple(toolchain[1])


def require_cxx_toolchain() -> tuple[str, ...]:
    """Returns `cxx_lib_dirs()`, refusing where no module could build.

    `check()` asks this: every module is C++ against torch's headers.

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
    libs = cxx_lib_dirs()
    if libs is None:
        raise UnsupportedKernel(
            "intj: a launcher builds against torch and needs torch's C++ headers "
            f"({', '.join(_TORCH_HEADERS)}) and library directory; this torch "
            "ships none, or torch.utils.cpp_extension fails to import"
        )
    return libs


def _lib_dirs_without_cpp_extension() -> tuple[str, ...] | None:
    """Returns `cxx_toolchain()`'s library dirs where they are certain without it.

    None means "ask cpp_extension", not "unavailable".  cpp_extension's torch
    root is `dirname(dirname(its own file))` before 2.14 and
    `torch._utils_internal.get_file_path("torch")` from 2.14 on; where the two
    agree, that is its root on either.  On every torch from 2.2 to 2.14 its
    first two include dirs are `<root>/include` and
    `<root>/include/torch/csrc/api/include` and its only library dir
    `<root>/lib`, so the runtime's headers in the one and the existence of the
    other are enough to say yes.
    """
    if "torch.utils.cpp_extension" in sys.modules:
        return None  # already imported: asking it is free
    if importlib.util.find_spec("setuptools") is None:
        return None  # cpp_extension imports it: let that import fail
    _imports.ensure_torch_imported()
    spec = importlib.util.find_spec("torch.utils.cpp_extension")
    # torch's own helper, the one cpp_extension calls from 2.14 on
    utils_internal = getattr(_imports.torch, "_utils_internal", None)
    get_file_path = getattr(utils_internal, "get_file_path", None)
    if spec is None or spec.origin is None or get_file_path is None:
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))
    if get_file_path("torch") != root:
        return None
    lib = os.path.join(root, "lib")
    include = os.path.join(root, "include")
    includes = (include, os.path.join(include, "torch", "csrc", "api", "include"))
    if not os.path.isdir(lib) or not _has_torch_headers(includes):
        return None
    return (lib,)


def load(key: RenderKey, kernel_module: str) -> types.ModuleType:
    """Loads the extension for this key, rendering and building it only if needed.

    The `.so` lands in `$TRITON_HOME/.triton/intj/<digest>/<kernel_module>/<kernel>`,
    so the artifact says where the kernel came from and which build it is. Its leaf name
    is the kernel's own name, because CPython derives `PyInit_<leaf>` from the
    last dotted component of the spec name -- that is also what `perf` and
    /proc/<pid>/maps show.

    An existing `.so` is loaded as-is: its path already encodes the digest, so
    rendering the source again would only reproduce what was compiled from it.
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
    spec = importlib.util.spec_from_file_location(key.module_name, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"intj: cannot load {so_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(so_path: Path, key: RenderKey) -> None:
    """Renders and compiles, then installs both artifacts next to each other."""
    flags = build_flags(key)  # first: it may refuse
    src = render(key)
    binary = _compile_so_bytes(src, key.module_name, flags)
    so_path.parent.mkdir(parents=True, exist_ok=True)
    # The source is kept next to the binary: it is what you read when a launch
    # misbehaves, and what you recompile by hand to debug it.
    suffix = ".cpp" if flags["language"] == "c++" else ".c"
    _install(src.encode(), so_path.with_name(f"{key.module_name}{suffix}"))
    _install(binary, so_path)


def _compile_so_bytes(src: str, name: str, flags: Mapping[str, Any]) -> bytes:
    """Compiles `src` into shared-object bytes with Triton's compiler.

    Falls back to its 3.7-era command when the helper is absent.
    """
    _imports.ensure_triton_imported()
    compile_so = getattr(_imports.build, "compile_so_from_src", None)
    if compile_so is not None:
        return Path(compile_so(src=src, name=name, **flags)).read_bytes()

    language = flags["language"]
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / f"{name}{'.cpp' if language == 'c++' else '.c'}"
        source.write_text(src)
        suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        binary = Path(directory) / f"{name}{suffix}"
        includes = [
            *flags.get("include_dirs", ()),
            directory,
            launcher_base.python_include(),
            *_imports.knobs.build.backend_dirs,
        ]
        command = [
            compiler_path(language),
            str(source),
            "-O3",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-o",
            str(binary),
        ]
        command += [f"-l{lib}" for lib in flags.get("libraries", ())]
        command += [f"-L{path}" for path in flags.get("library_dirs", ())]
        command += [f"-I{path}" for path in includes if path is not None]
        command += list(flags.get("ccflags", ()))
        subprocess.check_call(command, stdout=subprocess.DEVNULL)
        return binary.read_bytes()


def _headers_flag(key: RenderKey) -> str:
    """Returns a define that makes triton's compile cache key on the headers a build reads.

    `compile_so_from_src` keys on the source bytes, the platform and the flags
    as strings: the *names* of the include directories, not the headers found
    there.  So when a header changes in place -- an edit to intj's runtime,
    `pip install -U torch`, a reinstalled triton with its driver headers --
    intj's `RenderKey` digest moves, intj re-renders the same source, and
    triton serves the object it compiled against the old headers: the old
    torch's `TensorImpl` offsets, read without a crash.  Hashing what
    identifies those headers into a define puts it in triton's key too.

    Reads only fields set before `digest_flags` runs; `compiler` and
    `build_flags` are filled in from it.
    """
    identity = [
        hashlib.sha256(runtime_headers()).hexdigest(),
        key.torch_version,
        list(key.triton),
    ]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
    return f"-DINTJ_HEADERS=0x{digest}"


def build_flags(key: RenderKey) -> dict[str, Any]:
    """Returns the compiler arguments beyond intj's own include directory.

    `digest_flags`, plus torch's include dirs: only a build reads those, and
    finding them imports `torch.utils.cpp_extension`.

    Raises:
        UnsupportedKernel: cpp_extension fails to import or finds no torch
            headers, or disagrees with the library dirs `cxx_lib_dirs`
            found without it, which decided the digest.
    """
    flags = digest_flags(key)
    toolchain = cxx_toolchain()
    if toolchain is None:
        raise UnsupportedKernel(
            "intj: a build needs torch.utils.cpp_extension to find torch's C++ "
            "headers, and it fails to import or finds none"
        )
    if tuple(toolchain[1]) != tuple(flags["library_dirs"]):
        raise UnsupportedKernel(
            "intj: torch.utils.cpp_extension disagrees with the toolchain intj "
            f"found without it: library dirs {flags['library_dirs']}, "
            f"cpp_extension found {toolchain[1]}; report it"
        )
    flags["include_dirs"] += toolchain[0]
    return flags


def digest_flags(key: RenderKey) -> dict[str, Any]:
    """Returns `build_flags` without torch's include dirs: what the digest records.

    Every module is C++ against torch's headers, linked to `libc10` for the
    handful of error-path symbols `THPVariable_Unpack` pulls in.  Those are the
    reason it cannot be header-only -- torch loads libc10 `RTLD_LOCAL`, so an
    unlinked module builds fine and then fails at import with an undefined
    `throw_data_ptr_access_error`.  libtorch_cpu and libtorch_python are *not*
    needed.
    """
    libs = cxx_lib_dirs()
    assert libs is not None, "check() validated this"
    # No -falign-loops=64: measured 2026-09-27, it leaves the launch path's
    # instruction count unchanged -- the memo-hit path runs no loop -- and moves
    # rows +-1 ns either way by layout alone.
    return {
        "language": "c++",
        "include_dirs": [str(RUNTIME)],
        "library_dirs": list(libs),
        "libraries": ["c10"],
        "ccflags": [
            # triton puts its own -std=c++17 early and appends ccflags last, so
            # this wins.  torch >= 2.14 needs c++20 to compile warning-clean.
            "-std=c++20",
            "-fvisibility=hidden",
            *_layout_flags(compiler_path("c++")),
            _headers_flag(key),
            f"-D_GLIBCXX_USE_CXX11_ABI={key.cxx_abi}",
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
    staged = path.with_name(f".{path.name}.{os.getpid()}")
    staged.write_bytes(content)
    os.replace(staged, path)
