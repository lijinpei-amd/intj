# pyright: standard
"""Task 5 (keep only STATIC_COMPILE): the parent's renders with only Step 10's changes.

Every kept render, whichever mode its test picked, loses its
`#define INTJ_TORCH_ACCESS_<MODE> 1` and has its mode's two-argument
`intj_set_torch_abi` (the span from its comment to `intj_dlopen`) replaced by
Step 10's one-argument function; an INTERPRETER render also loses the THPDtype
self-check block in `intj_exec`. Nothing else changes.

The replaced span must be exactly the parent template's function for the
render's own mode: `_OLD_SPANS` holds the sha256 of each mode's span, which is
identical across every parent render of that mode (296 STATIC_COMPILE, 189
INTERPRETER and 86 RUNTIME_SHIM in `r5/task-4-final`).

De-parametrized tests keep their STATIC_COMPILE render under the test's new
name; renamed tests and `tests/test_runtime.py`'s `rt_<mode>` module names follow
Step 13-18 (renames below). Dropped mode variants and deleted tests are in
`task_5.removed`, a capture run of only those node ids on the parent tree
(8ce1d49); `_IN_TEST_REMOVED` are renders a kept test no longer makes (its
other modes, or its explicit-mode request), listed by name.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_L = "tests_test_launcher.py_test_"

#: Renders kept tests no longer make. Each test below made one launcher per
#: mode (RUNTIME_SHIM, INTERPRETER, then STATIC_COMPILE, in `ACCESS_MODES`
#: order) and keeps the last; the torch-version test did so before and after
#: the version changed; `bench_readme` built RUNTIME_SHIM, STATIC_COMPILE and
#: INTERPRETER `spec_key` launchers, then its default one, and now builds one;
#: the on-disk and warm-import tests made one more, explicit STATIC_COMPILE
#: request after the automatic one. `test_tensor_reads_match_triton_specialization`
#: reads through the module's `scale_launcher`, which an earlier test builds, so
#: its predecessor's STATIC_COMPILE launcher has no successor render.
_IN_TEST_REMOVED = (
    f"{_L}every_mode_matches_triton_specialization_static_compile___scale__0.c",
    *(
        f"{_L}{test}__scale__{i}.c"
        for test in (
            "modes_agree_on_rejecting_a_storageless_tensor",
            "modes_agree_on_tensors_with_unusual_impls",
            "set_torch_abi_needs_the_dtype_index_in_every_mode",
            "unsupported_dtype_is_refused_in_every_mode",
        )
        for i in (0, 1)
    ),
    *(
        f"{_L}only_static_compile_module_is_keyed_on_the_torch_version__scale__{i}.c"
        for i in (0, 1, 3, 4)
    ),
    *(f"{_L}readme_benchmark_matrix_runs__noop__sub0_{i}.c" for i in (1, 2, 3)),
    f"{_L}static_compile_on_disk_loads_without_asking_cpp_extension__on_disk_kernel__2.c",
    f"{_L}warm_first_call_skips_unneeded_imports__warm_kernel__sub0_1.c",
)

REMOVED = (
    *Path(__file__).with_suffix(".removed").read_text().split(),
    *_IN_TEST_REMOVED,
)

ONLY_OLD = (
    r"TorchAccessMode\.(INTERPRETER|RUNTIME_SHIM)_",
    r"^tests_test_launcher\.py_test_every_mode_matches_triton_specialization_(interpreter|runtime_shim|static_compile)___scale__0\.c$",
    r"^tests_test_launcher\.py_test_(custom_sizes_policy_tensors_are_a_known_limitation|modes_agree_on_every_read"
    r"|static_compile_needs_no_table|unconfigured_module_refuses_to_launch)__scale__\d+\.c$",
    r"^tests_test_launcher\.py_test_static_compile_cpp_extension_cannot_build_chooses_again_(auto|static)___unconfirmed_kernel__\d+\.c$",
    r"^tests_test_runtime\.py_built_(interpreter|runtime_shim)___rt_(interpreter|runtime_shim)__direct0\.c$",
    r"^tests_test_launcher\.py_test_(modes_agree_on_rejecting_a_storageless_tensor|modes_agree_on_tensors_with_unusual_impls"
    r"|set_torch_abi_needs_the_dtype_index_in_every_mode|unsupported_dtype_is_refused_in_every_mode)__scale__[01]\.c$",
    r"^tests_test_launcher\.py_test_only_static_compile_module_is_keyed_on_the_torch_version__scale__[0134]\.c$",
    r"^tests_test_launcher\.py_test_readme_benchmark_matrix_runs__noop__sub0_[123]\.c$",
    r"^tests_test_launcher\.py_test_static_compile_on_disk_loads_without_asking_cpp_extension__on_disk_kernel__2\.c$",
    r"^tests_test_launcher\.py_test_warm_first_call_skips_unneeded_imports__warm_kernel__sub0_1\.c$",
)

_RENAMES: tuple[tuple[str, str], ...] = (
    # a dropped mode parameter, alone or beside another
    (r"^(tests_test_\w+\.py_test_\w+)_TorchAccessMode\.STATIC_COMPILE_(__)", r"\1\2"),
    (
        r"^(tests_test_\w+\.py_test_[\w-]+)-TorchAccessMode\.STATIC_COMPILE(___)",
        r"\1\2",
    ),
    # Step 15's renamed tests, keeping their STATIC_COMPILE launcher
    (
        r"^tests_test_launcher\.py_test_modes_agree_on_rejecting_a_storageless_tensor__scale__2\.c$",
        "tests_test_launcher.py_test_storageless_tensor_is_refused__scale__0.c",
    ),
    (
        r"^tests_test_launcher\.py_test_modes_agree_on_tensors_with_unusual_impls__scale__2\.c$",
        "tests_test_launcher.py_test_tensors_with_unusual_impls__scale__0.c",
    ),
    (
        r"^tests_test_launcher\.py_test_set_torch_abi_needs_the_dtype_index_in_every_mode__scale__2\.c$",
        "tests_test_launcher.py_test_set_torch_abi_needs_the_dtype_index__scale__0.c",
    ),
    (
        r"^tests_test_launcher\.py_test_unsupported_dtype_is_refused_in_every_mode__scale__2\.c$",
        "tests_test_launcher.py_test_unsupported_dtype_is_refused__scale__0.c",
    ),
    (
        r"^tests_test_launcher\.py_test_only_static_compile_module_is_keyed_on_the_torch_version__scale__2\.c$",
        "tests_test_launcher.py_test_module_is_keyed_on_the_torch_version__scale__0.c",
    ),
    (
        r"^tests_test_launcher\.py_test_only_static_compile_module_is_keyed_on_the_torch_version__scale__5\.c$",
        "tests_test_launcher.py_test_module_is_keyed_on_the_torch_version__scale__1.c",
    ),
    # Step 16
    (
        r"^tests_test_launcher\.py_test_static_compile_on_disk_loads_without_asking_cpp_extension__on_disk_kernel__([01])\.c$",
        r"tests_test_launcher.py_test_module_on_disk_loads_without_asking_cpp_extension__on_disk_kernel__\1.c",
    ),
    # Step 1: the explicit STATIC_COMPILE case, now the only one
    (
        r"^tests_test_launcher\.py_test_static_compile_cpp_extension_cannot_build_chooses_again_static___unconfirmed_kernel__0\.c$",
        "tests_test_launcher.py_test_build_refuses_where_cpp_extension_cannot_import__unconfirmed_kernel__0.c",
    ),
    # Step 13
    (
        r"^tests_test_launcher\.py_test_render_key_tracks_compiler_language__scalar_kernel__0\.c$",
        "tests_test_launcher.py_test_render_key_tracks_the_cxx_compiler__scalar_kernel__0.c",
    ),
    # Step 18: one `built`, and `_key`'s module name for the one mode
    (
        r"^tests_test_runtime\.py_built_static_compile___rt_static_compile__direct0\.c$",
        "tests_test_runtime.py_built__rt_kernel__direct0.c",
    ),
    (
        r"^(tests_test_runtime\.py_test_triton_compile_cache_keys_on_the_headers_a_build_reads_changed\d)___rt_static_compile__(direct\d\.c)$",
        r"\1___rt_kernel__\2",
    ),
)


def rename(name: str) -> str:
    for pattern, replacement in _RENAMES:
        new, n = re.subn(pattern, replacement, name)
        if n:
            return new
    return name


_DEFINE = re.compile(
    r"^#define INTJ_TORCH_ACCESS_(INTERPRETER|RUNTIME_SHIM|STATIC_COMPILE) 1$"
)
_START = "/* _set_torch_abi(layout, dtype_index) -- install the torch ABI."
_END = "static void *intj_dlopen(const char *path) {"

#: sha256 of "\n".join(span), blank lines dropped, per mode
_OLD_SPANS = {
    "STATIC_COMPILE": "a093181c7f84b2dee101ae772f9b2c5b725657f0363e8ea42463a30b2583d196",
    "INTERPRETER": "e305313b86c3e562feb604f2d216905677a799d3cb81bcfc6b83aebd80011e29",
    "RUNTIME_SHIM": "ab53067a07f15568776666fe6c9510477a03ec4ccc7b3d4bead42adcf2535740",
}

#: Step 10's function, as the plan gives it
_NEW_SPAN = [
    line
    for line in r"""
/* _set_torch_abi(dtype_index) -- install the dtype index table.
 *
 * Nothing is written into `st->torch.abi` until the table has been checked, and
 * a configured module cannot be configured again. The method is reachable from
 * python after load, when its kernel cache may already hold entries.
 *
 * Launches read `st->torch.abi` unlocked, so on a free-threaded build this must not
 * race one.  The launcher calls it once, under its load lock, before the module
 * is reachable.
 */
static PyObject *intj_set_torch_abi(PyObject *self, PyObject *const *args,
                                   Py_ssize_t nargs) {
  intj_state *st = (intj_state *)PyModule_GetState(self);
  if (nargs != 1) {
    PyErr_SetString(PyExc_TypeError, "intj: _set_torch_abi takes (dtype_index)");
    return NULL;
  }
  Py_ssize_t n = PyBytes_Size(args[0]);
  if (n < 0)
    return NULL;
  if (n != INTJ_NDTYPES) {
    PyErr_Format(PyExc_ValueError,
                 "intj: dtype index table must be %d bytes, got %zd",
                 INTJ_NDTYPES, n);
    return NULL;
  }
  const uint8_t *index = (const uint8_t *)PyBytes_AS_STRING(args[0]);
  /* The key gives the index five bits.  A larger one would not overflow into
   * the next parameter's byte -- it would shift the pointer code past 127 and
   * alias a scalar tag, so a float32 pointer could key as a 16-divisible
   * int64.  0xFF is the "triton does not take this dtype" sentinel. */
  for (int i = 0; i < INTJ_NDTYPES; i++)
    if (index[i] >= 32u && index[i] != 0xFFu) {
      PyErr_Format(PyExc_ValueError,
                   "intj: dtype index table[%d] is %u; the spec key has five "
                   "bits for it",
                   i, (unsigned)index[i]);
      return NULL;
    }
  if (st->torch.abi.ready) {
    PyErr_SetString(PyExc_RuntimeError, "intj: torch ABI already installed");
    return NULL;
  }
  /* checks done; commit */
  memcpy(st->torch.abi.dtype_index, index, INTJ_NDTYPES);
  st->torch.abi.ready = 1;
  Py_RETURN_NONE;
}
""".splitlines()
    if line.strip()
]

#: the INTERPRETER self-check in `intj_exec`, blank lines dropped
_SELFCHECK = [
    "  /* The one layout bet this mode makes, and the only one that can check itself. */",
    "  {",
    '    PyObject *t = PyImport_ImportModule("torch");',
    "    if (!t)",
    "      return -1;",
    "    int rc = intj_dtype_selfcheck(t);",
    "    Py_DECREF(t);",
    "    if (rc != 0)",
    "      return -1;",
    "  }",
]

#: `test_runtime._key`'s module name, now one for the one mode
_MODULE_LINES = (
    '    PyModuleDef_HEAD_INIT, "{}", NULL, sizeof(intj_state),',
    "PyMODINIT_FUNC PyInit_{}(void) {{",
)


def _only(what: str, found: list[int]) -> int:
    if len(found) != 1:
        raise ValueError(f"{what} found {len(found)} times, planned 1")
    return found[0]


def expected(name: str, old: list[str]) -> list[str]:
    modes = [m.group(1) for line in old if (m := _DEFINE.match(line))]
    if len(modes) != 1:
        raise ValueError(f"{len(modes)} INTJ_TORCH_ACCESS_ defines, planned 1")
    mode = modes[0]
    new = [line for line in old if not _DEFINE.match(line)]

    start = _only(
        "_set_torch_abi comment", [i for i, s in enumerate(new) if s == _START]
    )
    end = _only("intj_dlopen", [i for i, s in enumerate(new) if s == _END])
    span = "\n".join(new[start:end]).encode()
    if start > end or hashlib.sha256(span).hexdigest() != _OLD_SPANS[mode]:
        raise ValueError(f"_set_torch_abi is not the parent's {mode} function")
    new = new[:start] + _NEW_SPAN + new[end:]

    checks = [i for i in range(len(new)) if new[i : i + len(_SELFCHECK)] == _SELFCHECK]
    if len(checks) != int(mode == "INTERPRETER"):
        raise ValueError(f"{len(checks)} THPDtype self-checks in a {mode} render")
    if checks:
        new = new[: checks[0]] + new[checks[0] + len(_SELFCHECK) :]
    if any("intj_dtype_selfcheck" in line for line in new):
        raise ValueError("a THPDtype self-check outside the planned block")

    if name.startswith("tests_test_runtime.py_"):
        old_module = "rt_" + mode.lower()
        planned = [line.format(old_module) for line in _MODULE_LINES]
        at = [i for i, line in enumerate(new) if line in planned]
        if len(at) != 2 or sum(old_module in line for line in new) != 2:
            raise ValueError(f"module name {old_module} not found exactly twice")
        for i in at:
            new[i] = new[i].replace(old_module, "rt_kernel")
    return new
