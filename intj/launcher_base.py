from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
import types
from pathlib import Path

from ._version import __version__
from .errors import UnsupportedKernel

_RUNTIME = Path(__file__).parent / "runtime"
_SOURCE = _RUNTIME / "intj_launcher_base.c"
_HEADER = _RUNTIME / "intj_launcher_base.h"


def python_include() -> str:
    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    return sysconfig.get_paths(scheme=scheme)["include"]


def _digest(cc: str) -> str:
    h = hashlib.sha256(_SOURCE.read_bytes() + _HEADER.read_bytes())
    h.update(
        repr(
            (__version__, sys.version, sysconfig.get_config_var("EXT_SUFFIX"), cc)
        ).encode()
    )
    return h.hexdigest()[:32]


def load_stub(root: Path, cc: str) -> types.ModuleType:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so = root / _digest(cc) / f"_intj_launcher_base{suffix}"
    if not so.exists():
        so.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=so.parent) as staging:
            built = Path(staging) / so.name
            try:
                result = subprocess.run(
                    [
                        cc,
                        "-O2",
                        "-shared",
                        "-fPIC",
                        f"-I{_RUNTIME}",
                        f"-I{python_include()}",
                        str(_SOURCE),
                        "-o",
                        str(built),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                result.check_returncode()
            except (subprocess.CalledProcessError, OSError) as error:
                stderr = (
                    error.stderr.decode(errors="replace")
                    if isinstance(error, subprocess.CalledProcessError) and error.stderr
                    else str(error)
                )
                raise UnsupportedKernel(
                    f"intj: host compiler {cc!r} failed to build _intj_launcher_base: {stderr}"
                ) from error
            os.replace(built, so)
    return load_extension("_intj_launcher_base", so)


def load_extension(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"intj: cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
