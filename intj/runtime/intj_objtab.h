#pragma once

#include <Python.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "intj_launcher_base.h"
#include "intj_refs.h"

enum { INTJ_OBJ_EMPTY, INTJ_OBJ_SAME, INTJ_OBJ_STR, INTJ_OBJ_DTYPE };
typedef struct {
  PyObject *ref;
  Py_hash_t hash;
  uint64_t id;
  uint64_t tag;
} intj_objent;

typedef struct {
  intj_objent *e;
  size_t mask;
  size_t n;
  PyObject *dtype_type;
} intj_objtab;

static inline Py_hash_t intj_pointer_hash(PyObject *o) {
  return (Py_hash_t)((uintptr_t)o >> 4);
}

static inline int intj_str_equal(PyObject *a, PyObject *b) {
  Py_ssize_t n = PyUnicode_GET_LENGTH(a);
  int kind = (int)PyUnicode_KIND(a);
  return n == PyUnicode_GET_LENGTH(b) && kind == (int)PyUnicode_KIND(b) &&
         memcmp(PyUnicode_DATA(a), PyUnicode_DATA(b), (size_t)n * kind) == 0;
}

static inline intj_objent *intj_objtab_find(const intj_objtab *t, uint64_t tag,
                                            Py_hash_t hash, PyObject *key) {
  if (!t->e)
    return NULL;
  for (size_t i = (size_t)hash & t->mask;; i = (i + 1) & t->mask) {
    intj_objent *e = &t->e[i];
    if (e->tag == INTJ_OBJ_EMPTY)
      return NULL;
    if (e->tag == tag && e->hash == hash &&
        (e->ref == key ||
         (tag != INTJ_OBJ_SAME && intj_str_equal(e->ref, key))))
      return e;
  }
}

static inline int intj_objtab_add(intj_objtab *t, intj_refs *refs, uint64_t tag,
                                  Py_hash_t hash, PyObject *key, uint64_t id) {
  if (intj_objtab_find(t, tag, hash, key) || intj_refs_reserve(refs, 1) != 0)
    return 0;
  size_t cap = t->e ? t->mask + 1 : 0;
  if (2 * (t->n + 1) > cap) {
    size_t grown = cap ? 2 * cap : 8;
    intj_objent *e = (intj_objent *)PyMem_RawCalloc(grown, sizeof(intj_objent));
    if (!e)
      return 0;
    for (size_t j = 0; j < cap; j++) {
      if (t->e[j].tag == INTJ_OBJ_EMPTY)
        continue;
      size_t i = (size_t)t->e[j].hash & (grown - 1);
      while (e[i].tag != INTJ_OBJ_EMPTY)
        i = (i + 1) & (grown - 1);
      e[i] = t->e[j];
    }
    PyMem_RawFree(t->e);
    t->e = e;
    t->mask = grown - 1;
  }
  size_t i = (size_t)hash & t->mask;
  while (t->e[i].tag != INTJ_OBJ_EMPTY)
    i = (i + 1) & t->mask;
  t->e[i].ref = key;
  t->e[i].hash = hash;
  t->e[i].id = id;
  t->e[i].tag = tag;
  t->n++;
  intj_refs_push(refs, key);
  return 1;
}

static inline void intj_objtab_clear(intj_objtab *t) {
  intj_objent *e = t->e;
  size_t cap = e ? t->mask + 1 : 0;
  t->e = NULL;
  t->mask = t->n = 0;
  Py_CLEAR(t->dtype_type);
  for (size_t i = 0; i < cap; i++)
    if (e[i].tag != INTJ_OBJ_EMPTY)
      Py_DECREF(e[i].ref);
  PyMem_RawFree(e);
}

static inline int intj_objtab_lookup(const intj_objtab *t, intj_rwlock *lock,
                                     uint64_t tag, Py_hash_t hash,
                                     PyObject *key, uint64_t *value) {
  INTJ_RDLOCK(lock);
  intj_objent *e = intj_objtab_find(t, tag, hash, key);
  if (e)
    *value = e->id;
  INTJ_RWUNLOCK(lock);
  return e != NULL;
}
