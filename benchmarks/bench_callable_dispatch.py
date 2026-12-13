# pyright: standard
"""Compares warm Python and native callable dispatch in nanoseconds.

From the repository root, with a host C compiler and CPython headers:

    PYTHONPATH=$PWD taskset -c 0 python benchmarks/bench_callable_dispatch.py

Each call passes five positional arguments and returns None. Each case gets
its own warmed timeit loop so CPython can specialize the call independently.
"""

import argparse
import dis
import importlib.util
import os
import shlex
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import timeit
import types
from pathlib import Path

from intj.launcher_base import python_include

_SOURCE = r"""
#include <Python.h>
#include <stddef.h>
#include <structmember.h>

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
} Callable;

static PyObject *fastcall_none(PyObject *self, PyObject *const *args,
                               Py_ssize_t nargs) {
    Py_RETURN_NONE;
}

static PyObject *vectorcall_none(PyObject *self, PyObject *const *args,
                                 size_t nargsf, PyObject *kwnames) {
    Py_RETURN_NONE;
}

static PyObject *callable_new(PyTypeObject *type, PyObject *args,
                              PyObject *kwargs) {
    Callable *self = (Callable *)PyType_GenericAlloc(type, 0);
    if (self)
        self->vectorcall = vectorcall_none;
    return (PyObject *)self;
}

static PyMemberDef members[] = {
    {"__vectorcalloffset__", T_PYSSIZET, offsetof(Callable, vectorcall), READONLY, NULL},
    {NULL}
};
static PyType_Slot callable_slots[] = {
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_new, callable_new},
    {Py_tp_members, members},
    {0, NULL}
};
static PyType_Spec callable_spec = {
    "_c_bench_callable_dispatch._C_Vectorcall", sizeof(Callable), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL, callable_slots
};

static int module_exec(PyObject *module) {
    PyObject *type = PyType_FromSpec(&callable_spec);
    if (!type)
        return -1;
    int rc = PyModule_AddType(module, (PyTypeObject *)type);
    Py_DECREF(type);
    return rc;
}

static PyMethodDef methods[] = {
    {"c_fastcall", (PyCFunction)(void (*)(void))fastcall_none, METH_FASTCALL, NULL},
    {NULL}
};
static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, module_exec},
#ifdef Py_mod_gil
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_c_bench_callable_dispatch", NULL, 0, methods, module_slots
};

PyMODINIT_FUNC PyInit__c_bench_callable_dispatch(void) {
    return PyModuleDef_Init(&module);
}
"""


class PythonCallable:
    """A Python callable with the same positional arguments as the native cases."""

    def __call__(
        self, device: int, stream: int, grid: tuple[int, ...], x: object, n: int, /
    ) -> None:
        return None


def _load_native(directory: Path) -> types.ModuleType:
    """Builds the two native call targets in a temporary directory."""
    name = "_c_bench_callable_dispatch"
    source = directory / f"{name}.c"
    library = directory / f"{name}{sysconfig.get_config_var('EXT_SUFFIX') or '.so'}"
    source.write_text(_SOURCE)
    cc = shlex.split(os.environ.get("CC") or "cc")
    subprocess.run(
        [
            *cc,
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{python_include()}",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    spec = importlib.util.spec_from_file_location(name, library)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(iters: int, batches: int) -> None:
    """Reports nanoseconds per call, including the Python loop."""
    with tempfile.TemporaryDirectory() as directory:
        native = _load_native(Path(directory))
        args = (0, 0, (1,), object(), 128)
        cases = (
            ("Python __call__", PythonCallable()),
            ("Native vectorcall", native._C_Vectorcall()),
            ("PyCFunction", native.c_fastcall),
        )
        statement = "fn(device, stream, grid, x, n)"
        timers = {}
        for name, fn in cases:
            assert fn(*args) is None
            timer = timeit.Timer(
                statement,
                setup="fn, device, stream, grid, x, n = case",
                globals={"case": (fn, *args)},
            )
            timer.timeit(10_000)
            timers[name] = timer

        samples: dict[str, list[float]] = {name: [] for name in timers}
        for batch in range(batches):
            for name in reversed(timers) if batch % 2 else timers:
                samples[name].append(timers[name].timeit(iters) * 1e9 / iters)

        print(
            f"CPython {sys.version.split()[0]} iters={iters} batches={batches} args=5"
        )
        for name, values in samples.items():
            print(
                f"{name:<18} median_ns={statistics.median(values):.2f} samples_ns={[round(v, 2) for v in values]}"
            )
            if sys.version_info >= (3, 11):
                timer = timers[name]
                line = next(
                    i
                    for i, source in enumerate(timer.src.splitlines(), 1)
                    if source.strip() == statement
                )
                opcodes = [
                    op.opname
                    for op in dis.get_instructions(timer.inner, adaptive=True)
                    if op.positions.lineno == line
                    and op.opname.startswith(("CALL", "PRECALL"))
                ]
                print(f"  dispatch: {' '.join(opcodes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=1_000_000)
    parser.add_argument("--batches", type=int, default=9)
    options = parser.parse_args()
    if options.iters < 1 or options.batches < 1:
        parser.error("--iters and --batches must be positive")
    main(options.iters, options.batches)
