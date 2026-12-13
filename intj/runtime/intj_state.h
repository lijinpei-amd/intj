#pragma once

#include <Python.h>
#include <stddef.h>
#include <stdint.h>

#include "intj_launcher_base.h"
#include "intj_map.h"
#include "intj_objtab.h"
#include "intj_refs.h"
#include "intj_tensor.h"

INTJ_DEFINE_CACHE(intj_kernel)

static_assert(sizeof(intj_cache_slot) ==
                  8 * (INTJ_NWORDS + (INTJ_NWORDS > 2)) + sizeof(intj_kernel),
              "kernel-cache slot layout");

typedef int32_t (*intj_launch_t)(void *f, uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t bx, uint32_t by, uint32_t bz,
                                 uint32_t shared, void *stream, void **params,
                                 void **extra);
typedef const char *(*intj_error_string_ret_t)(int32_t);
typedef int32_t (*intj_error_string_out_t)(int32_t, const char **);

#define INTJ_MEMO_SLOTS (INTJ_NMEMO ? INTJ_NMEMO : 1)

typedef struct intj_launcher_state intj_bound_launcher;

typedef struct {
  PyObject *obj;
  uint64_t id;
} intj_memo;

struct intj_launcher_state {
  intj_cache cache;

  PyObject *intern;
  PyObject *dtype_name;
  intj_rwlock lock;
  PyObject *grid_py;
  PyObject *grid_hidden;
  intj_memo memo[INTJ_MEMO_SLOTS];
  intj_objtab objtab;
  intj_refs refs;
};

static inline int intj_refs_visit(intj_bound_launcher *bound, visitproc visit,
                                  void *arg) {
  INTJ_RDLOCK(&bound->lock);
  const intj_refchunk *c = bound->refs.head;
  size_t n = bound->refs.n;
  INTJ_RWUNLOCK(&bound->lock);
  for (size_t i = 0; i < n; i++) {
    if (i && i % INTJ_REFS_PER_CHUNK == 0)
      c = c->next;
    Py_VISIT(c->items[i % INTJ_REFS_PER_CHUNK]);
  }
  return 0;
}
static_assert(offsetof(struct intj_launcher_state, cache) +
                      sizeof(((struct intj_launcher_state *)0)->cache) <=
                  64,
              "intj: hot fields share the block's first 64 bytes (a span, "
              "not an aligned line)");

typedef struct {
  intj_bound_launcher bound;
  int bound_active;
  void *driver;
  PyObject *compile_name;
  intj_torch torch;
  intj_launch_t launch;
#if INTJ_ERROR_STYLE_RETURN
  intj_error_string_ret_t error_string;
#else
  intj_error_string_out_t error_string;
#endif
} intj_state;
