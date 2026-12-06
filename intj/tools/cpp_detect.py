from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import tempfile

from .. import _imports, launcher_base

_RUNTIME = pathlib.Path(__file__).parent.parent / "runtime"

_SOURCE = r"""
#include <Python.h>
#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <torch/csrc/autograd/python_variable.h>

#include "intj_thpvariable.h"

using Cdata = decltype(THPVariable::cdata);

extern "C" const char *c_intj_detect() {
  static char out[128];
  (void)&intj_cdata;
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
    _imports.ensure_torch_imported()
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
                    for d in [*includes, launcher_base.python_include(), _RUNTIME]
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
        detect_fn = ctypes.CDLL(str(lib)).c_intj_detect
        detect_fn.restype = ctypes.c_char_p
        out = detect_fn().decode()
    return {k: int(v) for k, v in (p.split("=") for p in out.split())}


def check() -> None:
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
