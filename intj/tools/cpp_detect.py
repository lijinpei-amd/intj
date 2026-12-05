"""Checks intj's declaration of torch's THPVariable against torch's own headers.

`runtime/intj_thpvariable.h` declares the head of `THPVariable` rather than
including `torch/csrc/autograd/python_variable.h`, whose pybind11 is most of a
build's time. Every module reads tensors through that declaration, unchecked at
load, so this compiles it beside torch's own and checks that the two agree:
the same `cdata` type at the same offset.

Needs a C++ compiler (`$CXX`, else `c++`) and torch's headers, but not triton.

    python -m intj.tools.cpp_detect
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sysconfig
import tempfile

from .. import _imports

_RUNTIME = pathlib.Path(__file__).parent.parent / "runtime"

_SOURCE = r"""
#include <Python.h>
#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <torch/csrc/autograd/python_variable.h>

#include "intj_thpvariable.h"

using Cdata = decltype(THPVariable::cdata);

// A shared object rather than a program: pybind11, which python_variable.h
// pulls in, leaves references to libpython that only a live interpreter fills.
extern "C" const char *c_intj_detect() {
  static char out[128];
  (void)&intj_cdata;  // its accessor still compiles against this torch
  bool same = std::is_same_v<Cdata, decltype(intj_THPVariable::cdata)> &&
              offsetof(intj_THPVariable, cdata) == offsetof(THPVariable, cdata);
  std::snprintf(out, sizeof out,
                "thpvariable_cdata=%zu cdata_is_tensor=%d intj_thpvariable=%d",
                offsetof(THPVariable, cdata),
                (int)std::is_same_v<Cdata, at::Tensor>, (int)same);
  return out;
}
"""


def measure() -> dict[str, int]:
    """Returns where torch's headers put `THPVariable::cdata`, and whether intj agrees.

    Returns:
        `thpvariable_cdata`, its offset; `cdata_is_tensor`, 1 for an
        `at::Tensor` (torch >= 2.10) and 0 for a `MaybeOwned<Tensor>`; and
        `intj_thpvariable`, 1 where `intj_THPVariable` has the same `cdata`.

    Raises:
        OSError: The C++ compiler is missing.
        subprocess.CalledProcessError: The probe does not build.
    """
    _imports.ensure_torch_imported()
    # not cached with torch: importing it costs ~55 ms
    from torch.utils import cpp_extension

    includes, libs = cpp_extension.include_paths(), cpp_extension.library_paths()
    cxx11_abi = int(_imports.torch._C._GLIBCXX_USE_CXX11_ABI)
    with tempfile.TemporaryDirectory() as tmp:
        src, lib = pathlib.Path(tmp, "detect.cpp"), pathlib.Path(tmp, "detect.so")
        src.write_text(_SOURCE)
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++20",
                "-shared",
                "-fPIC",
                "-w",
                f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
                *(
                    f"-I{d}"
                    for d in [*includes, sysconfig.get_paths()["include"], _RUNTIME]
                ),
                str(src),
                "-o",
                str(lib),
                *(f"-L{d}" for d in libs),
                *(f"-Wl,-rpath,{d}" for d in libs),
                "-lc10",
                "-ltorch_cpu",
                "-ltorch_python",
            ],
            check=True,
        )
        # `import torch` above loaded the symbols the .so leaves undefined
        detect_fn = ctypes.CDLL(str(lib)).c_intj_detect
        detect_fn.restype = ctypes.c_char_p
        out = detect_fn().decode()
    return {k: int(v) for k, v in (p.split("=") for p in out.split())}


def check() -> None:
    """Raises unless `intj_THPVariable` matches this torch's `THPVariable`.

    Raises:
        OSError: The C++ compiler is missing.
        subprocess.CalledProcessError: The probe does not build.
        RuntimeError: runtime/intj_thpvariable.h no longer matches torch's
            `THPVariable`.
    """
    facts = measure()
    if not facts["intj_thpvariable"]:
        raise RuntimeError(
            "intj: runtime/intj_thpvariable.h does not match this torch's THPVariable "
            f"(cdata at {facts['thpvariable_cdata']}, "
            f"{'a Tensor' if facts['cdata_is_tensor'] else 'a MaybeOwned<Tensor>'})"
        )


if __name__ == "__main__":
    check()
    print("ok")
