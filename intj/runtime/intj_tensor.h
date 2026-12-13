#pragma once

#include <Python.h>
#include <stdint.h>

#include <c10/core/StorageImpl.h>
#include <c10/core/TensorImpl.h>

#include "cpython_abi.h"
#include "intj_compiler_hints.h"
#include "intj_thpvariable.h"

#define INTJ_NDTYPES 64

typedef struct {
  PyTypeObject *tensor_type;
  PyTypeObject *param_type;
  uint8_t dtype_index[INTJ_NDTYPES];
  PyObject *ptr_range_name;
  PyObject *int32_max;
} intj_torch;

static INTJ_ALWAYS_INLINE int intj_is_tensor(const intj_torch *t, PyObject *o) {
  return Py_TYPE(o) == t->tensor_type || Py_TYPE(o) == t->param_type;
}

namespace intj_rob {
template <typename Tag, typename Tag::type M> struct Rob {
  friend typename Tag::type get(Tag) { return M; }
};
#define INTJ_ROB(NAME, CLASS, MEMBER, ...)                                     \
  struct NAME {                                                                \
    using type = __VA_ARGS__ CLASS::*;                                         \
    friend type get(NAME);                                                     \
  };                                                                           \
  template struct Rob<NAME, &CLASS::MEMBER>;

INTJ_ROB(ti_storage, c10::TensorImpl, storage_, c10::Storage)
INTJ_ROB(ti_numel, c10::TensorImpl, numel_, int64_t)
INTJ_ROB(ti_storage_offset, c10::TensorImpl, storage_offset_, int64_t)
INTJ_ROB(ti_data_type, c10::TensorImpl, data_type_, caffe2::TypeMeta)
INTJ_ROB(si_size_bytes, c10::StorageImpl, size_bytes_, c10::SymInt)
INTJ_ROB(si_data_ptr, c10::StorageImpl, data_ptr_, c10::DataPtr)
#undef INTJ_ROB
} // namespace intj_rob

static INTJ_ALWAYS_INLINE int intj_read_tensor(PyObject *o, const char *pname,
                                               void **p, int32_t *dt,
                                               int want_size, int64_t *sz) {
  using namespace intj_rob;
  c10::TensorImpl *ti = intj_cdata(o).unsafeGetTensorImpl();

  const c10::Storage &storage = ti->*get(ti_storage());
  if (INTJ_UNLIKELY(!storage)) {
    PyErr_Format(PyExc_RuntimeError,
                 "intj: cannot read tensor argument '%s': tensor has no "
                 "storage (a sparse tensor?)",
                 pname);
    return -1;
  }
  c10::StorageImpl *si = storage.unsafeGetStorageImpl();

  caffe2::TypeMeta meta = ti->*get(ti_data_type());
  if (INTJ_UNLIKELY(!meta.isScalarType())) {
    PyErr_Format(PyExc_RuntimeError,
                 "intj: cannot read tensor argument '%s': tensor has no "
                 "scalar dtype",
                 pname);
    return -1;
  }
  *dt = (int32_t)meta.toScalarType();

  if (want_size)
    *sz = (si->*get(si_size_bytes())).as_int_unchecked();

  const int64_t itemsize = (int64_t)meta.itemsize();
  *p = (ti->*get(ti_numel())) == 0
           ? NULL
           : (void *)((uintptr_t)(si->*get(si_data_ptr())).get() +
                      (uintptr_t)((ti->*get(ti_storage_offset())) * itemsize));
  return 0;
}

static inline int intj_ptr_range(const intj_torch *t, PyObject *o,
                                 int64_t *storage_nbytes) {
  PyObject *probe;
  int found = PyObject_GetOptionalAttr(o, t->ptr_range_name, &probe);
  if (found <= 0)
    return found;
  Py_DECREF(probe);
  PyObject *range = PyObject_CallMethodNoArgs(o, t->ptr_range_name);
  if (!range)
    return -1;
  int within = PyObject_RichCompareBool(range, t->int32_max, Py_LE);
  Py_DECREF(range);
  if (within < 0)
    return -1;
  *storage_nbytes = within ? 0 : INT64_MAX;
  return 1;
}

static INTJ_ALWAYS_INLINE int
intj_read_tensor_dtype(const intj_torch *t, PyObject *o, int want_size,
                       const char *pname, void **pointer,
                       int64_t *storage_nbytes, uint32_t *dtype_index) {
  int32_t dtype = -1;
  if (INTJ_UNLIKELY(intj_read_tensor(o, pname, pointer, &dtype, want_size,
                                     storage_nbytes) != 0))
    return -1;

  uint32_t index =
      (dtype >= 0 && dtype < INTJ_NDTYPES) ? t->dtype_index[dtype] : 0xFFu;
  if (INTJ_UNLIKELY(index == 0xFFu)) {
    PyErr_Format(PyExc_RuntimeError,
                 "intj: tensor argument '%s' has dtype code %d, which "
                 "triton does not take",
                 pname, (int)dtype);
    return -1;
  }
  *dtype_index = index;
  return 0;
}
