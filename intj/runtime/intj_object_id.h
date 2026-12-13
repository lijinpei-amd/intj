#pragma once

#include <Python.h>
#include <stdint.h>

#include "intj_compiler_hints.h"
#include "intj_state.h"

static inline void intj_object_remember(intj_bound_launcher *bound,
                                        intj_memo *memo, PyObject *o,
                                        uint64_t value, int same, uint64_t tag,
                                        Py_hash_t hash, PyObject *key) {
  intj_objtab *t = &bound->objtab;
  Py_INCREF(o);
  if (same)
    Py_INCREF(o);
  INTJ_WRLOCK(&bound->lock);
  PyObject *old = memo->obj;
  memo->obj = o;
  memo->id = value;
  if (same && intj_objtab_add(t, &bound->refs, INTJ_OBJ_SAME,
                              intj_pointer_hash(o), o, value))
    same = 0;
  if (key && intj_objtab_add(t, &bound->refs, tag, hash, key, value))
    key = NULL;
  INTJ_RWUNLOCK(&bound->lock);
  if (same)
    Py_DECREF(o);
  Py_XDECREF(key);
  Py_XDECREF(old);
}

static inline int intj_object_id_slow(intj_bound_launcher *bound,
                                      intj_memo *memo, PyObject *o,
                                      const char *pname, uint64_t *id) {
  intj_objtab *t = &bound->objtab;
  uint64_t value = 0;
  uint64_t tag = INTJ_OBJ_SAME;
  PyObject *key = NULL;
  Py_hash_t hash = 0;
  if (PyUnicode_CheckExact(o)) {
    tag = INTJ_OBJ_STR;
    key = Py_NewRef(o);
  } else {
    if (intj_objtab_lookup(t, &bound->lock, INTJ_OBJ_SAME, intj_pointer_hash(o),
                           o, &value))
      goto hit;

    if (t->dtype_type && Py_IS_TYPE(o, (PyTypeObject *)t->dtype_type)) {
      key = PyObject_GetAttr(o, bound->dtype_name);
      if (!key)
        return -1;
      if (PyUnicode_CheckExact(key))
        tag = INTJ_OBJ_DTYPE;
      else
        Py_CLEAR(key);
    }
  }
  if (key) {
    hash = PyObject_Hash(key);
    if (hash == -1)
      goto fail;
    if (intj_objtab_lookup(t, &bound->lock, tag, hash, key, &value)) {
      Py_DECREF(key);
      goto hit;
    }
  }
  {

    PyObject *r = PyObject_CallFunctionObjArgs(bound->intern, o, NULL);
    if (!r)
      goto fail;
    if (r == Py_None) {
      Py_DECREF(r);
      PyErr_Format(PyExc_TypeError,
                   "intj: unsupported argument '%s' of type %s; pass a scalar "
                   "int, float, bool or None, a str, a tl.dtype or a "
                   "@triton.jit function",
                   pname, Py_TYPE(o)->tp_name);
      goto fail;
    }
    value = PyLong_AsUnsignedLongLong(r);
    Py_DECREF(r);
    if (value == (uint64_t)-1 && PyErr_Occurred())
      goto fail;
  }
  intj_object_remember(bound, memo, o, value, tag != INTJ_OBJ_STR, tag, hash,
                       key);
  *id = value;
  return 0;
hit:
  intj_object_remember(bound, memo, o, value, 0, 0, 0, NULL);
  *id = value;
  return 0;
fail:
  Py_XDECREF(key);
  return -1;
}

static INTJ_ALWAYS_INLINE int intj_object_id(intj_bound_launcher *bound,
                                             intj_memo *memo, PyObject *o,
                                             const char *pname, uint64_t *id) {
  INTJ_RDLOCK(&bound->lock);
  int hit = memo->obj == o;
  uint64_t value = memo->id;
  INTJ_RWUNLOCK(&bound->lock);
  if (INTJ_LIKELY(hit)) {
    *id = value;
    return 0;
  }
  return intj_object_id_slow(bound, memo, o, pname, id);
}
