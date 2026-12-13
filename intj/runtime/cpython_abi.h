#pragma once

#include <Python.h>
#include <stdint.h>

#include "intj_compiler_hints.h"

#if PY_VERSION_HEX < 0x030B0000
#include <longintrepr.h>
#endif

#if PY_VERSION_HEX < 0x030C0000
static INTJ_ALWAYS_INLINE int intj_long_compact(PyLongObject *v, int64_t *out) {
  Py_ssize_t size = Py_SIZE(v);
  if (size < -1 || size > 1)
    return 0;

  *out = size == 0 ? 0 : (int64_t)size * (int64_t)v->ob_digit[0];
  return 1;
}

static INTJ_ALWAYS_INLINE const digit *
intj_long_digits(PyLongObject *v, size_t *nd, int *negative) {
  Py_ssize_t size = Py_SIZE(v);
  *negative = size < 0;
  *nd = (size_t)(size < 0 ? -size : size);
  return v->ob_digit;
}
#else

static INTJ_ALWAYS_INLINE int intj_long_compact(PyLongObject *v, int64_t *out) {
  if (!PyUnstable_Long_IsCompact(v))
    return 0;
  *out = (int64_t)PyUnstable_Long_CompactValue(v);
  return 1;
}

static INTJ_ALWAYS_INLINE const digit *
intj_long_digits(PyLongObject *v, size_t *nd, int *negative) {
  uintptr_t tag = v->long_value.lv_tag;
  *nd = (size_t)(tag >> _PyLong_NON_SIZE_BITS);
  *negative = (tag & _PyLong_SIGN_MASK) == 2;
  return v->long_value.ob_digit;
}
#endif

static_assert(PyLong_SHIFT == 30, "intj's int decoder assumes 30-bit digits");

static INTJ_ALWAYS_INLINE int
intj_long_magnitude(PyLongObject *v, __uint128_t *acc, int *negative) {
  size_t nd;
  const digit *d = intj_long_digits(v, &nd, negative);
  if (INTJ_UNLIKELY(nd > 3))
    return -1;
  __uint128_t a = 0;
  for (size_t i = nd; i-- > 0;)
    a = (a << PyLong_SHIFT) | d[i];
  *acc = a;
  return 0;
}

static INTJ_ALWAYS_INLINE int intj_as_i64(PyObject *o, int64_t *out) {
  PyLongObject *v = (PyLongObject *)o;
  if (INTJ_LIKELY(intj_long_compact(v, out)))
    return 0;
  __uint128_t acc;
  int negative;
  if (INTJ_UNLIKELY(intj_long_magnitude(v, &acc, &negative) != 0))
    return -1;
  if (negative) {
    if (acc > ((__uint128_t)1 << 63))
      return -1;
    *out = (int64_t)(-(__int128_t)acc);
  } else {
    if (acc > (__uint128_t)INT64_MAX)
      return -1;
    *out = (int64_t)acc;
  }
  return 0;
}

#define INTJ_INT_TOO_BIG 0
#define INTJ_INT_I64 1
#define INTJ_INT_U64 2

static INTJ_ALWAYS_INLINE int intj_as_int(PyObject *o, uint64_t *out) {
  PyLongObject *v = (PyLongObject *)o;
  int64_t small;
  if (INTJ_LIKELY(intj_long_compact(v, &small))) {
    *out = (uint64_t)small;
    return INTJ_INT_I64;
  }
  __uint128_t acc;
  int negative;
  if (INTJ_UNLIKELY(intj_long_magnitude(v, &acc, &negative) != 0))
    return INTJ_INT_TOO_BIG;
  if (negative) {
    if (acc > ((__uint128_t)1 << 63))
      return INTJ_INT_TOO_BIG;
    *out = (uint64_t)(int64_t)(-(__int128_t)acc);
    return INTJ_INT_I64;
  }
  if (acc > (__uint128_t)UINT64_MAX)
    return INTJ_INT_TOO_BIG;
  *out = (uint64_t)acc;
  return acc > (__uint128_t)INT64_MAX ? INTJ_INT_U64 : INTJ_INT_I64;
}

#define INTJ_FLOAT_VALUE(o) (((PyFloatObject *)(o))->ob_fval)

#if PY_VERSION_HEX < 0x030D0000
#define PyObject_GetOptionalAttr _PyObject_LookupAttr
#endif
