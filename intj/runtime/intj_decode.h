#pragma once

#include <Python.h>
#include <stdint.h>
#include <string.h>

#include "cpython_abi.h"
#include "intj_compiler_hints.h"
#include "intj_object_id.h"
#include "intj_tensor.h"

typedef enum {
  INTJ_VALUE_TENSOR,
  INTJ_VALUE_BOOL,
  INTJ_VALUE_I64,
  INTJ_VALUE_U64,
  INTJ_VALUE_FP64,
  INTJ_VALUE_NONE,
  INTJ_VALUE_OBJECT
} intj_value_kind;

typedef struct {
  intj_value_kind kind;
  uint64_t bits;
  int64_t storage_nbytes;
  uint8_t dtype_index;
} intj_decoded;

static INTJ_ALWAYS_INLINE int intj_decode_constexpr(PyObject *o,
                                                    const char *pname,
                                                    intj_bound_launcher *bound,
                                                    intj_memo *memo,
                                                    intj_decoded *out) {
  out->storage_nbytes = 0;
  if (o == Py_True || o == Py_False) {
    out->kind = INTJ_VALUE_BOOL;
    out->bits = (uint64_t)(o == Py_True);
  } else if (PyLong_CheckExact(o)) {
    int kind = intj_as_int(o, &out->bits);
    if (INTJ_UNLIKELY(kind == INTJ_INT_TOO_BIG)) {
      PyErr_Format(PyExc_OverflowError,
                   "intj: integer argument '%s' is too large", pname);
      return -1;
    }
    out->kind = kind == INTJ_INT_U64 ? INTJ_VALUE_U64 : INTJ_VALUE_I64;
  } else if (PyFloat_CheckExact(o)) {
    out->kind = INTJ_VALUE_FP64;
    double value = INTJ_FLOAT_VALUE(o);
    memcpy(&out->bits, &value, sizeof(value));
  } else if (o == Py_None) {
    out->kind = INTJ_VALUE_NONE;
    out->bits = 0;
  } else if (memo) {
    out->kind = INTJ_VALUE_OBJECT;
    return intj_object_id(bound, memo, o, pname, &out->bits);
  } else {
    PyErr_Format(PyExc_TypeError,
                 "intj: unsupported argument '%s' of type %s; pass a "
                 "scalar int, float, bool or None",
                 pname, Py_TYPE(o)->tp_name);
    return -1;
  }
  return 0;
}

static INTJ_ALWAYS_INLINE int intj_decode_typed_float(PyObject *o,
                                                      intj_decoded *out) {
  double value =
      PyFloat_CheckExact(o) ? INTJ_FLOAT_VALUE(o) : PyFloat_AsDouble(o);
  if (INTJ_UNLIKELY(value == -1.0 && PyErr_Occurred()))
    return -1;
  out->kind = INTJ_VALUE_FP64;
  memcpy(&out->bits, &value, sizeof(value));
  return 0;
}

static INTJ_ALWAYS_INLINE int
intj_decode_typed_int(PyObject *o, int is_unsigned, intj_decoded *out) {
  if (o == Py_True || o == Py_False) {
    out->kind = INTJ_VALUE_BOOL;
    out->bits = (uint64_t)(o == Py_True);
    return 0;
  }
  out->kind = is_unsigned ? INTJ_VALUE_U64 : INTJ_VALUE_I64;
  if (INTJ_LIKELY(PyLong_CheckExact(o))) {
    int kind = intj_as_int(o, &out->bits);
    if (INTJ_LIKELY(is_unsigned
                        ? kind == INTJ_INT_U64 ||
                              (kind == INTJ_INT_I64 && (int64_t)out->bits >= 0)
                        : kind == INTJ_INT_I64))
      return 0;
  }
  if (is_unsigned) {
    unsigned long long value = PyLong_AsUnsignedLongLong(o);
    if (value == (unsigned long long)-1 && PyErr_Occurred())
      return -1;
    out->bits = (uint64_t)value;
  } else {
    long long value = PyLong_AsLongLong(o);
    if (value == -1 && PyErr_Occurred())
      return -1;
    out->bits = (uint64_t)value;
  }
  return 0;
}

#define INTJ_WANT_PTR_RANGE 2

static INTJ_ALWAYS_INLINE int
intj_decode_argument(const intj_torch *t, PyObject *o, int want_size,
                     int pointer_only, const char *pname, intj_decoded *out) {
  if (intj_is_tensor(t, o)) {
    if (want_size == INTJ_WANT_PTR_RANGE) {
      int found = intj_ptr_range(t, o, &out->storage_nbytes);
      if (INTJ_UNLIKELY(found < 0))
        return -1;
      want_size = !found;
    }
    void *pointer = NULL;
    uint32_t index;
    if (INTJ_UNLIKELY(intj_read_tensor_dtype(t, o, want_size, pname, &pointer,
                                             &out->storage_nbytes,
                                             &index) != 0))
      return -1;
    out->kind = INTJ_VALUE_TENSOR;
    out->bits = (uint64_t)(uintptr_t)pointer;
    out->dtype_index = (uint8_t)index;
    return 0;
  }
  if (INTJ_UNLIKELY(intj_decode_constexpr(o, pname, NULL, NULL, out) != 0))
    return -1;
  if (pointer_only) {
    if (INTJ_UNLIKELY(out->kind == INTJ_VALUE_FP64)) {
      PyErr_Format(PyExc_TypeError,
                   "intj: pointer argument '%s' must be a tensor, an int "
                   "address or None, not float",
                   pname);
      return -1;
    }
    if (INTJ_UNLIKELY(out->kind == INTJ_VALUE_I64 && (int64_t)out->bits < 0)) {
      PyErr_Format(PyExc_OverflowError,
                   "intj: pointer argument '%s' is a negative address", pname);
      return -1;
    }
  }
  return 0;
}
