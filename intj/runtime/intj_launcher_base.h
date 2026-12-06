#pragma once

#include <Python.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

typedef PyObject *(*intj_fast_fn)(PyObject *, PyObject *const *, Py_ssize_t);

#ifdef Py_GIL_DISABLED
#include <pthread.h>
typedef pthread_rwlock_t intj_rwlock;
#define INTJ_RWLOCK_INIT(l) pthread_rwlock_init((l), NULL)
#define INTJ_RWLOCK_DESTROY(l) pthread_rwlock_destroy(l)
#define INTJ_RDLOCK(l) pthread_rwlock_rdlock(l)
#define INTJ_WRLOCK(l) pthread_rwlock_wrlock(l)
#define INTJ_RWUNLOCK(l) pthread_rwlock_unlock(l)
#else
typedef char intj_rwlock;
#define INTJ_RWLOCK_INIT(l) ((void)(l))
#define INTJ_RWLOCK_DESTROY(l) ((void)(l))
#define INTJ_RDLOCK(l) ((void)(l))
#define INTJ_WRLOCK(l) ((void)(l))
#define INTJ_RWUNLOCK(l) ((void)(l))
#endif

#ifndef Py_BEGIN_CRITICAL_SECTION
#define Py_BEGIN_CRITICAL_SECTION(op) {
#define Py_END_CRITICAL_SECTION() }
#endif

typedef struct intj_launcher_ops {
  int (*traverse)(void *state, visitproc visit, void *arg);

  void (*release)(void *state);
  PyObject *(*spec_key)(void *state, PyObject *const *args, Py_ssize_t nargs);
} intj_launcher_ops;

typedef struct intj_launcher {
  PyObject_HEAD

  void *state;
  PyMethodDef def;
  PyObject *options;
  PyObject *module;
  PyObject *doc;
  PyThread_type_lock build_lock;
  unsigned long build_thread;
  const intj_launcher_ops *ops;
} intj_launcher;

static_assert(offsetof(intj_launcher, state) == sizeof(PyObject),
              "intj: state leads the object");
static_assert(offsetof(intj_launcher, def) + sizeof(PyMethodDef) <=
                  sizeof(PyObject) + 64,
              "intj: the hot path's state and def sit within 64 bytes after "
              "the object head");

static PyObject *intj_header_size(PyObject *self, PyObject *unused) {
  (void)self;
  (void)unused;
  return PyLong_FromSize_t(sizeof(intj_launcher));
}
