#pragma once

#include <Python.h>
#include <ATen/core/Tensor.h>
#include <c10/util/MaybeOwned.h>
#include <torch/version.h>

#define INTJ_CDATA_IS_MAYBE_OWNED                                              \
  (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 10)

struct intj_THPVariable {
  PyObject_HEAD
#if INTJ_CDATA_IS_MAYBE_OWNED
  c10::MaybeOwned<at::Tensor> cdata;
#else
  at::Tensor cdata;
#endif
};

static inline const at::Tensor &intj_cdata(PyObject *o) {
#if INTJ_CDATA_IS_MAYBE_OWNED
  return *((intj_THPVariable *)o)->cdata;
#else
  return ((intj_THPVariable *)o)->cdata;
#endif
}
