#pragma once

#include <Python.h>
#include <stddef.h>

#define INTJ_REFS_PER_CHUNK 31
typedef struct intj_refchunk {
  struct intj_refchunk *next;
  PyObject *items[INTJ_REFS_PER_CHUNK];
} intj_refchunk;
typedef struct {
  intj_refchunk *head;
  intj_refchunk *tail;
  intj_refchunk *spare;
  size_t n;
} intj_refs;

static inline int intj_refs_reserve(intj_refs *r, size_t k) {
  size_t room =
      r->n ? INTJ_REFS_PER_CHUNK - 1 - (r->n - 1) % INTJ_REFS_PER_CHUNK : 0;
  if (k <= room || r->spare)
    return 0;
  r->spare = (intj_refchunk *)PyMem_RawCalloc(1, sizeof(intj_refchunk));
  return r->spare ? 0 : -1;
}

static inline void intj_refs_push(intj_refs *r, PyObject *o) {
  size_t at = r->n % INTJ_REFS_PER_CHUNK;
  if (at == 0) {
    intj_refchunk *c = r->spare;
    r->spare = NULL;
    if (r->tail)
      r->tail->next = c;
    else
      r->head = c;
    r->tail = c;
  }
  r->tail->items[at] = o;
  r->n++;
}

static inline void intj_refs_free(intj_refs *r) {
  for (intj_refchunk *c = r->head; c;) {
    intj_refchunk *next = c->next;
    PyMem_RawFree(c);
    c = next;
  }
  PyMem_RawFree(r->spare);
}
