#pragma once

#include <Python.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

#define INTJ_ALWAYS_INLINE __attribute__((always_inline)) inline

#define INTJ_LIKELY(x) __builtin_expect(!!(x), 1)
#define INTJ_UNLIKELY(x) __builtin_expect(!!(x), 0)

#ifdef Py_GIL_DISABLED
#define INTJ_MEMO_LOAD(p) __atomic_load_n((p), __ATOMIC_RELAXED)
#define INTJ_MEMO_STORE(p, v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#define INTJ_MEMO_LOAD(p) (*(p))
#define INTJ_MEMO_STORE(p, v) ((void)(*(p) = (v)))
#endif

static inline uint64_t intj_mix(uint64_t a, uint64_t b) {
  __uint128_t r = (__uint128_t)a * b;
  return (uint64_t)(r >> 64) ^ (uint64_t)r;
}

static INTJ_ALWAYS_INLINE uint64_t intj_hash_n(const uint64_t *w, int nw) {
  if (nw == 1) {
    uint64_t x = w[0];
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
  }
  const uint64_t s0 = 0xa0761d6478bd642full, s1 = 0xe7037ed1a0b428dbull;
  if (nw == 2)
    return intj_mix(intj_mix(w[0] ^ s0, w[1] ^ s1), 2 * 8 + s1);
  uint64_t h0 = s0, h1 = s1;
  int i = 0;
  for (; i + 1 < nw; i += 2) {
    h0 = intj_mix(h0 ^ s1, w[i] ^ s0);
    h1 = intj_mix(h1 ^ s0, w[i + 1] ^ s1);
  }
  if (i < nw)
    h0 = intj_mix(h0 ^ s1, w[i] ^ s0);
  return intj_mix(h0 ^ h1, (uint64_t)nw * 8 + s1);
}

static inline uint64_t intj_hash(const uint64_t *w) {
  return intj_hash_n(w, INTJ_NWORDS);
}

typedef struct {
  void *function;
  uint32_t block_dim;
  uint32_t shared;
  uint32_t nparams;
#ifdef INTJ_RETURN_COMPILED
  PyObject *compiled;
#endif
} intj_kernel;
#ifdef INTJ_RETURN_COMPILED
static_assert(sizeof(intj_kernel) == 32, "intj_kernel layout");
#else
static_assert(sizeof(intj_kernel) == 24, "intj_kernel layout");
#endif
static inline int intj_kernel_live(const intj_kernel *k) {
  return k->block_dim != 0;
}

#define INTJ_DEFINE_MAP(P, NW, V, CAP)                                         \
  typedef struct {                                                             \
    uint64_t hash[(NW) > 2];                                                   \
    uint64_t key[NW];                                                          \
    V val;                                                                     \
  } P##_slot;                                                                  \
  static INTJ_ALWAYS_INLINE uint64_t P##_slot_hash(const P##_slot *s) {        \
    uint64_t h = 0;                                                            \
    memcpy(&h, s->hash, sizeof(s->hash));                                      \
    return (NW) > 2 ? h : intj_hash_n(s->key, (NW));                           \
  }                                                                            \
  typedef struct {                                                             \
    P##_slot *slots;                                                           \
    uint32_t mask;                                                             \
    uint32_t used;                                                             \
    P##_slot *last;                                                            \
  } P;                                                                         \
  static inline int P##_init(P *m) {                                           \
    m->slots = (P##_slot *)PyMem_RawCalloc((CAP), sizeof(P##_slot));           \
    m->mask = (CAP) - 1;                                                       \
    m->used = 0;                                                               \
    m->last = NULL;                                                            \
    return m->slots ? 0 : -1;                                                  \
  }                                                                            \
  static INTJ_ALWAYS_INLINE P##_slot *P##_find(const P *m, const uint64_t *k,  \
                                               uint64_t h) {                   \
    uint32_t i = (uint32_t)h & m->mask;                                        \
    for (;;) {                                                                 \
      P##_slot *s = &m->slots[i];                                              \
      if (INTJ_UNLIKELY(!V##_live(&s->val)))                                   \
        return NULL;                                                           \
      if (INTJ_LIKELY(((NW) <= 2 || P##_slot_hash(s) == h) &&                  \
                      memcmp(s->key, k, sizeof(s->key)) == 0))                 \
        return s;                                                              \
      i = (i + 1) & m->mask;                                                   \
    }                                                                          \
  }                                                                            \
  static INTJ_ALWAYS_INLINE V *P##_get(const P *m, const uint64_t *k,          \
                                       uint64_t h) {                           \
    P##_slot *s = P##_find(m, k, h);                                           \
    return s ? &s->val : NULL;                                                 \
  }                                                                            \
  static INTJ_ALWAYS_INLINE V *P##_lookup(P *m, const uint64_t *k) {           \
    P##_slot *s = INTJ_MEMO_LOAD(&m->last);                                    \
    if (s && memcmp(s->key, k, sizeof(s->key)) == 0)                           \
      return &s->val;                                                          \
    uint64_t h = intj_hash_n(k, (NW));                                         \
    s = P##_find(m, k, h);                                                     \
    if (!s)                                                                    \
      return NULL;                                                             \
    INTJ_MEMO_STORE(&m->last, s);                                              \
    return &s->val;                                                            \
  }                                                                            \
  static inline V *P##_put(P *m, const uint64_t *k, const V *val) {            \
    if ((m->used + 1) * 2 > m->mask + 1) {                                     \
      uint32_t cap = (m->mask + 1) * 2;                                        \
      P##_slot *grown = (P##_slot *)PyMem_RawCalloc(cap, sizeof(P##_slot));    \
      if (!grown)                                                              \
        return NULL;                                                           \
      for (uint32_t i = 0; i <= m->mask; i++) {                                \
        if (!V##_live(&m->slots[i].val))                                       \
          continue;                                                            \
        uint32_t j = (uint32_t)P##_slot_hash(&m->slots[i]) & (cap - 1);        \
        while (V##_live(&grown[j].val))                                        \
          j = (j + 1) & (cap - 1);                                             \
        grown[j] = m->slots[i];                                                \
      }                                                                        \
      PyMem_RawFree(m->slots);                                                 \
      m->slots = grown;                                                        \
      m->mask = cap - 1;                                                       \
    }                                                                          \
    uint64_t h = intj_hash_n(k, (NW));                                         \
    uint32_t i = (uint32_t)h & m->mask;                                        \
    while (V##_live(&m->slots[i].val))                                         \
      i = (i + 1) & m->mask;                                                   \
    P##_slot *s = &m->slots[i];                                                \
    memcpy(s->hash, &h, sizeof(s->hash));                                      \
    memcpy(s->key, k, sizeof(s->key));                                         \
    s->val = *val;                                                             \
    m->used++;                                                                 \
    INTJ_MEMO_STORE(&m->last, (P##_slot *)NULL);                               \
    return &s->val;                                                            \
  }                                                                            \
                                                                               \
  static inline void P##_free(P *m, void (*release)(V *)) {                    \
    P##_slot *slots = m->slots;                                                \
    uint32_t mask = m->mask;                                                   \
    m->slots = NULL;                                                           \
    m->used = 0;                                                               \
    m->last = NULL;                                                            \
    if (!slots)                                                                \
      return;                                                                  \
    for (uint32_t i = 0; i <= mask; i++)                                       \
      if (V##_live(&slots[i].val))                                             \
        release(&slots[i].val);                                                \
    PyMem_RawFree(slots);                                                      \
  }

#define INTJ_DEFINE_CACHE(V) INTJ_DEFINE_MAP(intj_cache, INTJ_NWORDS, V, 16)
