#pragma once

#include <Python.h>
#include <stdint.h>

#include "cpython_abi.h"
#include "intj_compiler_hints.h"

static INTJ_ALWAYS_INLINE int intj_grid_overflow(void) {
  PyErr_SetString(PyExc_OverflowError, "intj: grid integer overflow");
  return -1;
}

static INTJ_ALWAYS_INLINE int intj_grid_input_int(PyObject *o, const char *name,
                                                  int64_t *out) {
  if (INTJ_UNLIKELY(!PyLong_CheckExact(o))) {
    PyErr_Format(PyExc_TypeError, "intj: grid argument '%s' must be an int",
                 name);
    return -1;
  }
  if (INTJ_UNLIKELY(intj_as_i64(o, out) != 0))
    return intj_grid_overflow();
  return 0;
}

static INTJ_ALWAYS_INLINE int
intj_grid_input_bool(PyObject *o, const char *name, int64_t *out) {
  if (INTJ_UNLIKELY(o != Py_True && o != Py_False)) {
    PyErr_Format(PyExc_TypeError, "intj: grid argument '%s' must be a bool",
                 name);
    return -1;
  }
  *out = o == Py_True;
  return 0;
}

#define INTJ_GRID_OP(NAME, BUILTIN)                                            \
  static INTJ_ALWAYS_INLINE int intj_grid_##NAME(int64_t a, int64_t b,         \
                                                 int64_t *out) {               \
    return INTJ_UNLIKELY(BUILTIN(a, b, out)) ? intj_grid_overflow() : 0;       \
  }
INTJ_GRID_OP(add, __builtin_add_overflow)
INTJ_GRID_OP(sub, __builtin_sub_overflow)
INTJ_GRID_OP(mul, __builtin_mul_overflow)
#undef INTJ_GRID_OP

static INTJ_ALWAYS_INLINE int intj_grid_floor(__int128 n, int64_t d,
                                              int64_t *out) {
  if (INTJ_UNLIKELY(d == 0)) {
    PyErr_SetString(PyExc_ZeroDivisionError, "intj: grid division by zero");
    return -1;
  }
  __int128 q = n / d;
  __int128 r = n % d;
  if (r && ((r < 0) != (d < 0)))
    --q;
  if (INTJ_UNLIKELY(q < INT64_MIN || q > INT64_MAX))
    return intj_grid_overflow();
  *out = (int64_t)q;
  return 0;
}

static INTJ_ALWAYS_INLINE int intj_grid_cdiv(int64_t a, int64_t b,
                                             int64_t *out) {
  return intj_grid_floor((__int128)a + b - 1, b, out);
}

static INTJ_ALWAYS_INLINE int intj_grid_output(int64_t value, uint32_t *out) {
  if (INTJ_UNLIKELY(value < 0 || (uint64_t)value >= UINT64_C(4294967296))) {
    PyErr_SetString(PyExc_ValueError,
                    "intj: grid dimensions must be ints in [0, 2**32)");
    return -1;
  }
  *out = (uint32_t)value;
  return 0;
}

enum {
  INTJ_GRID_SRC_END,
  INTJ_GRID_SRC_KARG,
  INTJ_GRID_SRC_DYN,
  INTJ_GRID_SRC_HIDDEN
};
typedef struct {
  uint8_t src;
  uint32_t slot;
} intj_grid_py_entry;
