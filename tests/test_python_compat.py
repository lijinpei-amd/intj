# pyright: standard
"""The CPython layer, `runtime/cpython_abi.h`, against the running interpreter."""

import importlib.util
import pathlib
import shutil
import subprocess
import sysconfig
from types import BuiltinFunctionType

import pytest

import intj
from intj import launcher_base

_PROBE = r"""
#include <Python.h>
#define INTJ_ALWAYS_INLINE inline
#define INTJ_LIKELY(x) (x)
#define INTJ_UNLIKELY(x) (x)
#include "cpython_abi.h"

static PyObject *decode(PyObject *self, PyObject *value) {
  (void)self;
  uint64_t bits = 0;
  int64_t signed_value = 0;
  int kind = intj_as_int(value, &bits);
  PyObject *bits_obj = kind == INTJ_INT_TOO_BIG ? Py_NewRef(Py_None)
      : PyLong_FromUnsignedLongLong(bits);
  PyObject *signed_obj = intj_as_i64(value, &signed_value) == 0
      ? PyLong_FromLongLong(signed_value) : Py_NewRef(Py_None);
  if (!bits_obj || !signed_obj) {
    Py_XDECREF(bits_obj);
    Py_XDECREF(signed_obj);
    return NULL;
  }
  return Py_BuildValue("iNN", kind, bits_obj, signed_obj);
}

static PyObject *float_value(PyObject *self, PyObject *value) {
  (void)self;
  return PyFloat_FromDouble(INTJ_FLOAT_VALUE(value));
}

/* the error round trip intj_note_param makes, through the pre-3.12 shims */
static PyObject *reraise(PyObject *self, PyObject *unused) {
  (void)self;
  (void)unused;
  PyErr_SetString(PyExc_ValueError, "inner");
  PyObject *exc = PyErr_GetRaisedException();
  PyErr_SetRaisedException(exc);
  return NULL;
}

static PyMethodDef methods[] = {
  {"_C_decode", decode, METH_O, NULL},
  {"_C_float_value", float_value, METH_O, NULL},
  {"_C_reraise", reraise, METH_NOARGS, NULL},
  {NULL, NULL, 0, NULL}
};
static struct PyModuleDef definition = {
  PyModuleDef_HEAD_INIT, "_intj_abi_probe", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__intj_abi_probe(void) {
  return PyModule_Create(&definition);
}
"""

#: Every digit-count and width boundary the decoders branch on, both signs.
_INTS = sorted(
    {
        s * v
        for b in (0, 1, 29, 30, 31, 32, 60, 62, 63, 64, 89, 90, 100)
        for v in (2**b - 1, 2**b, 2**b + 1)
        for s in (1, -1)
    }
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is needed to test the runtime header")
    tmp = tmp_path_factory.mktemp("abi_probe")
    source = tmp / "_intj_abi_probe.c"
    source.write_text(_PROBE)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    assert isinstance(suffix, str)
    built = tmp / f"_intj_abi_probe{suffix}"
    runtime = pathlib.Path(intj.__file__).parent / "runtime"
    result = subprocess.run(
        [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{launcher_base.python_include()}",
            f"-I{runtime}",
            str(source),
            "-o",
            str(built),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    spec = importlib.util.spec_from_file_location("_intj_abi_probe", built)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", _INTS)
def test_integer_decoder_matches_python(probe, value):
    fits_i64 = -(2**63) <= value < 2**63
    kind = 1 if fits_i64 else 2 if 2**63 <= value < 2**64 else 0
    bits = value % 2**64 if kind else None
    assert probe._C_decode(value) == (kind, bits, value if fits_i64 else None)


@pytest.mark.parametrize("value", [0.0, -0.0, 1.5, -2.25, 1e300, float("inf")])
def test_float_reader_matches_python(probe, value):
    assert probe._C_float_value(value).hex() == value.hex()


def test_raised_exception_round_trips(probe):
    with pytest.raises(ValueError, match="^inner$"):
        probe._C_reraise()


def test_host_launcher_builds_with_installed_triton(tmp_path):
    import torch

    from intj import make_launcher

    source = tmp_path / "compat_kernel.py"
    source.write_text("import triton\n\n@triton.jit\ndef kernel(x):\n    pass\n")
    spec = importlib.util.spec_from_file_location("compat_kernel", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    launch = make_launcher(module.kernel, no_gpu=True)
    assert isinstance(launch, BuiltinFunctionType)
    assert launch.__name__ == "c_launch"
    assert launch(0, 0, 1, 7) is None
    assert launch(0, 0, 1, torch.arange(4)) is None
    with pytest.raises(RuntimeError, match="cannot read tensor argument 'x'") as error:
        launch(0, 0, 1, torch.zeros(4).to_sparse())
    assert error.value.__cause__ is not None


def test_an_unlisted_python_is_refused(monkeypatch):
    import triton

    from intj import make_launcher
    from intj.errors import UnsupportedKernel
    from intj.render import plan

    @triton.jit
    def kernel(x):
        pass

    monkeypatch.setattr(plan, "_PYTHONS", ())
    with pytest.raises(UnsupportedKernel, match=r"python 3\.\d+\.\d+ is not supported"):
        make_launcher(kernel, no_gpu=True).__self__.check()
