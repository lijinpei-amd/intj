#pragma once

#include <Python.h>
#include <stdint.h>
#include <string.h>

#include "cpython_abi.h"
#include "intj_compiler_hints.h"
#include "intj_decode.h"
#include "intj_tensor.h"

#define INTJ_B_PTR(idx, d, s)                                                  \
  (((uint32_t)(idx) << 2) | ((uint32_t)(d) << 1) | (uint32_t)(s))
#define INTJ_B_I32 128u
#define INTJ_B_I64 130u
#define INTJ_B_U64 132u
#define INTJ_B_FP32 134u
#define INTJ_B_U1 135u
#define INTJ_B_NONE 136u
#define INTJ_B_ONE 137u
#define INTJ_B_CX_NONE 138u
#define INTJ_B_CX_BOOL 139u
#define INTJ_B_CX_INT 140u
#define INTJ_B_CX_UINT 141u
#define INTJ_B_CX_FLOAT 142u
#define INTJ_B_FP64 143u
#define INTJ_B_I8 144u
#define INTJ_B_U8 146u
#define INTJ_B_I16 148u
#define INTJ_B_U16 150u
#define INTJ_B_U32 152u
#define INTJ_B_CX_OBJECT 154u

static INTJ_ALWAYS_INLINE int
intj_pack_auto_argument(const intj_torch *t, PyObject *o,
                        int spec_pointer_range, const char *pname,
                        uint64_t *vals, int *np, uint32_t *code_out) {
  uint32_t code;
  if (intj_is_tensor(t, o)) {
    void *pointer = NULL;
    int64_t storage_nbytes = 0;
    uint32_t index;
    if (INTJ_UNLIKELY(intj_read_tensor_dtype(t, o, spec_pointer_range, pname,
                                             &pointer, &storage_nbytes,
                                             &index) != 0))
      return -1;
    code = INTJ_B_PTR(index, ((uintptr_t)pointer & 15u) == 0,
                      spec_pointer_range && storage_nbytes <= 2147483647LL);
    vals[(*np)++] = (uint64_t)(uintptr_t)pointer;
  } else if (o == Py_True || o == Py_False) {
    code = INTJ_B_U1;
    vals[(*np)++] = (uint64_t)(o == Py_True);
  } else if (PyLong_CheckExact(o)) {
    uint64_t bits;
    int kind = intj_as_int(o, &bits);
    if (INTJ_UNLIKELY(kind == INTJ_INT_TOO_BIG)) {
      PyErr_Format(PyExc_OverflowError,
                   "intj: integer argument '%s' is too large", pname);
      return -1;
    }
    int64_t value = (int64_t)bits;
    if (kind == INTJ_INT_I64 && value == 1) {
      code = INTJ_B_ONE;
    } else {
      uint32_t aligned = (bits & 15u) == 0;
      code = (kind == INTJ_INT_U64                       ? INTJ_B_U64
              : value >= INT32_MIN && value <= INT32_MAX ? INTJ_B_I32
                                                         : INTJ_B_I64) +
             aligned;
      vals[(*np)++] = bits;
    }
  } else if (PyFloat_CheckExact(o)) {
    float value = (float)INTJ_FLOAT_VALUE(o);
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    code = INTJ_B_FP32;
    vals[(*np)++] = bits;
  } else if (o == Py_None) {
    code = INTJ_B_NONE;
  } else {
    PyErr_Format(PyExc_TypeError,
                 "intj: unsupported argument '%s' of type %s; pass a "
                 "scalar int, float, bool or None",
                 pname, Py_TYPE(o)->tp_name);
    return -1;
  }
  *code_out = code;
  return 0;
}

static INTJ_ALWAYS_INLINE double intj_as_double(uint64_t bits) {
  double value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static INTJ_ALWAYS_INLINE uint32_t intj_infer_type(const intj_decoded *value) {
  switch (value->kind) {
  case INTJ_VALUE_TENSOR:
    return INTJ_B_PTR(value->dtype_index, 0, 0);
  case INTJ_VALUE_BOOL:
    return INTJ_B_U1;
  case INTJ_VALUE_I64:
    return (int64_t)value->bits >= INT32_MIN &&
                   (int64_t)value->bits <= INT32_MAX
               ? INTJ_B_I32
               : INTJ_B_I64;
  case INTJ_VALUE_U64:
    return INTJ_B_U64;
  case INTJ_VALUE_FP64:
    return INTJ_B_FP32;
  case INTJ_VALUE_NONE:
  case INTJ_VALUE_OBJECT:
    return INTJ_B_NONE;
  }
  return INTJ_B_NONE;
}

static INTJ_ALWAYS_INLINE uint32_t
intj_constexpr_type(const intj_decoded *value) {
  switch (value->kind) {
  case INTJ_VALUE_BOOL:
    return INTJ_B_CX_BOOL;
  case INTJ_VALUE_I64:
    return INTJ_B_CX_INT;
  case INTJ_VALUE_U64:
    return INTJ_B_CX_UINT;
  case INTJ_VALUE_FP64:
    return INTJ_B_CX_FLOAT;
  case INTJ_VALUE_OBJECT:
    return INTJ_B_CX_OBJECT;
  default:
    return INTJ_B_CX_NONE;
  }
}

static INTJ_ALWAYS_INLINE uint8_t intj_power_of_two_or_zero(uint64_t magnitude,
                                                            int negative) {
  if (magnitude == 0)
    return 0;
  uint8_t code = (uint8_t)(__builtin_ctzll(magnitude) + 1);
  return negative ? (uint8_t)(0x80u | code) : code;
}

static INTJ_ALWAYS_INLINE int intj_integer_type(uint32_t type) {
  return type == INTJ_B_I32 || type == INTJ_B_I64 || type == INTJ_B_U64 ||
         (type >= INTJ_B_I8 && type <= INTJ_B_U32);
}

static INTJ_ALWAYS_INLINE int intj_has_facts(const intj_decoded *value) {
  return value->kind == INTJ_VALUE_TENSOR || value->kind == INTJ_VALUE_I64 ||
         value->kind == INTJ_VALUE_U64;
}

static INTJ_ALWAYS_INLINE uint64_t intj_pack_value(uint64_t bits,
                                                   uint32_t type) {
  if (type == INTJ_B_FP32) {
    float value = (float)intj_as_double(bits);
    uint32_t packed;
    memcpy(&packed, &value, sizeof(packed));
    return packed;
  }
  return bits;
}

static INTJ_ALWAYS_INLINE void intj_key_store64(void *out, uint64_t value) {
  if (PY_BIG_ENDIAN)
    value = __builtin_bswap64(value);
  memcpy(out, &value, sizeof(value));
}
