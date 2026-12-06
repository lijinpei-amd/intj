/* Static body shared by every rendered launcher module.
 *
 * `entry.c.jinja` defines the per-kernel `INTJ_*` constants, `intj_param_names`,
 * `intj_pack`, and optional `intj_range_params` / `intj_grid_py_map` /
 * `intj_eval_grid` before including this header, then exports `PyInit_<name>`.
 */
#pragma once

#define INTJ_KEY_BYTES (INTJ_NWORDS * 8)
#define INTJ_RANGE_LEN (INTJ_NRANGES ? INTJ_NRANGES : 1)
#ifdef INTJ_RETURN_COMPILED
#define INTJ_KERNEL_REFS 1
#else
#define INTJ_KERNEL_REFS 0
#endif
#ifdef INTJ_GRID_PY
#define INTJ_GRID_PY_ARGS 2
#else
#define INTJ_GRID_PY_ARGS 0
#endif

/* Outside any lock: dropping a CompiledKernel may run a finalizer. */
static void intj_kernel_release(intj_kernel *k) {
#ifdef INTJ_RETURN_COMPILED
  Py_XDECREF(k->compiled);
#endif
  (void)k;
}

/* Lists the references a stored record owns, in room reserved for them. */
static inline void intj_kernel_list(intj_refs *refs, const intj_kernel *k) {
#ifdef INTJ_RETURN_COMPILED
  intj_refs_push(refs, k->compiled);
#else
  (void)refs;
  (void)k;
#endif
}

#ifndef INTJ_GRID_CPP
/* Parse one grid dimension. Returns -1 on error. */
static INTJ_ALWAYS_INLINE int intj_grid_dim(PyObject *o, uint32_t *out) {
  int64_t v;
  if (INTJ_UNLIKELY(!PyLong_CheckExact(o) || intj_as_i64(o, &v) != 0))
    v = -1; /* refused below, with every other out-of-range dimension */
  return intj_grid_output(v, out);
}
#endif

#if defined(INTJ_GRID_OBJECT) || defined(INTJ_GRID_PY)
static INTJ_ALWAYS_INLINE int intj_grid_object(PyObject *g, uint32_t dims[3]) {
  if (PyLong_CheckExact(g))
    return intj_grid_dim(g, &dims[0]);
  if (!PyTuple_CheckExact(g) && !PyList_CheckExact(g)) {
    PyErr_SetString(PyExc_TypeError,
                    "intj: grid must be an int, tuple or list of ints");
    return -1;
  }
#ifdef Py_GIL_DISABLED
  /* Own a coherent snapshot if another thread can resize the list. */
  PyObject *snapshot = NULL;
  if (PyList_CheckExact(g)) {
    snapshot = PyList_AsTuple(g);
    if (!snapshot)
      return -1;
    g = snapshot;
  }
#endif
  int status = 0;
  int is_tuple = PyTuple_CheckExact(g);
  Py_ssize_t n = is_tuple ? PyTuple_GET_SIZE(g) : PyList_GET_SIZE(g);
  if (n < 1 || n > 3) {
    PyErr_SetString(PyExc_ValueError,
                    "intj: grid must have between 1 and 3 dimensions");
    status = -1;
  } else {
    PyObject **items =
        is_tuple ? ((PyTupleObject *)g)->ob_item : ((PyListObject *)g)->ob_item;
    if (intj_grid_dim(items[0], &dims[0]) != 0 ||
        (n > 1 && intj_grid_dim(items[1], &dims[1]) != 0) ||
        (n > 2 && intj_grid_dim(items[2], &dims[2]) != 0))
      status = -1;
  }
#ifdef Py_GIL_DISABLED
  Py_XDECREF(snapshot);
#endif
  return status;
}
#endif

#ifdef INTJ_GRID_PY
/* grid_py(meta), where meta maps every parameter's name to its value: the
 * call's, a dynamic value, or a fixed one. */
static int intj_grid_py(intj_bound_launcher *bound, PyObject *const *dyn,
                        PyObject *const *kargs, uint32_t dims[3]) {
  (void)dyn;
  PyObject *meta = PyDict_New();
  if (!meta)
    return -1;
  for (int i = 0; intj_grid_py_map[i].src != INTJ_GRID_SRC_END; i++) {
    intj_grid_py_entry e = intj_grid_py_map[i];
    PyObject *val = e.src == INTJ_GRID_SRC_KARG ? kargs[e.slot]
                    : e.src == INTJ_GRID_SRC_DYN
                        ? dyn[e.slot]
                        : PyTuple_GET_ITEM(bound->grid_hidden, e.slot);
    if (PyDict_SetItemString(meta, intj_param_names[i], val) != 0) {
      Py_DECREF(meta);
      return -1;
    }
  }
  PyObject *grid_args[1] = {meta};
  PyObject *g = PyObject_Vectorcall(bound->grid_py, grid_args, 1, NULL);
  Py_DECREF(meta);
  if (!g)
    return -1;
  int status = intj_grid_object(g, dims);
  Py_DECREF(g);
  return status;
}
#endif

/* Two trailing scratch slots are mandatory on AMD; intj refuses kernels that
 * need non-empty scratch, so they are always null. */
static INTJ_ALWAYS_INLINE int32_t intj_launch(intj_state *st,
                                              const intj_kernel *k, uint32_t gx,
                                              uint32_t gy, uint32_t gz,
                                              uint64_t stream, uint64_t *vals,
                                              int np) {
  void *params[INTJ_NSLOTS + 2];
  for (int i = 0; i < np; i++)
    params[i] = &vals[i];
  uint64_t scratch[2] = {0, 0};
  params[np] = &scratch[0];
  params[np + 1] = &scratch[1];
  return st->launch(k->function, gx, gy, gz, k->block_dim, 1, 1, k->shared,
                    (void *)(uintptr_t)stream, params, NULL);
}

/* Raises RuntimeError for a failed driver call, with the driver's message. */
static PyObject *intj_driver_error(intj_state *st, const char *call,
                                   int32_t status) {
  const char *message = NULL;
  if (st->error_string) {
#if INTJ_ERROR_STYLE_RETURN
    message = st->error_string(status);
#else
    st->error_string(status, &message);
#endif
  }
  PyErr_Format(PyExc_RuntimeError, "intj: %s failed: %s", call,
               message ? message : "unknown error");
  return NULL;
}

/* The key's record with the read lock held, or NULL with the lock released. */
static INTJ_ALWAYS_INLINE intj_kernel *intj_lookup(intj_bound_launcher *bound,
                                                   const uint64_t *key) {
  INTJ_RDLOCK(&bound->lock);
  intj_kernel *s0 = intj_cache_lookup(INTJ_BOUND_CACHE_OF(bound), key);
  if (INTJ_UNLIKELY(!s0))
    INTJ_RWUNLOCK(&bound->lock);
  return s0;
}

/* Miss: Python returns the record, stored unless another thread stored one for
 * this key first -- no lock is held while Python runs, so the put rechecks.
 * Returns 0, or -1 with an exception set; the caller then launches the stored
 * record. */
static int intj_fill(intj_state *st, intj_bound_launcher *bound,
                     const uint64_t *key, int np, int64_t device_ordinal,
                     PyObject *const *dyn, const int8_t *ranges,
                     PyObject *launcher) {
  PyObject *blob = PyBytes_FromStringAndSize((const char *)key, INTJ_KEY_BYTES);
  PyObject *nparams_obj = blob ? PyLong_FromLong(np) : NULL;
  PyObject *device_obj =
      nparams_obj ? PyLong_FromLongLong(device_ordinal) : NULL;
  PyObject *observed = NULL;
  PyObject *kwnames = NULL;
  PyObject *res = NULL;
  PyObject *compiled = NULL;
  if (!device_obj)
    goto fail;
  (void)ranges;
#if INTJ_NRANGES
  /* `ranges=`: what the key's range bits measured, by parameter index.  The
   * compile reuses it rather than calling a `ptr_range()` again, which may
   * answer differently. */
  observed = PyDict_New();
  if (!observed)
    goto fail;
  for (int i = 0; i < INTJ_NRANGES; i++) {
    if (ranges[i] >= 0) {
      PyObject *index = PyLong_FromLong(intj_range_params[i]);
      int bad = !index || PyDict_SetItem(observed, index,
                                         ranges[i] ? Py_True : Py_False) != 0;
      Py_XDECREF(index);
      if (bad)
        goto fail;
    }
  }
  kwnames = Py_BuildValue("(s)", "ranges");
  if (!kwnames)
    goto fail;
#endif
  {
    /* after the device: the dynamic values, then the public kernel arguments */
    PyObject *cb_args[5 + INTJ_NDYN + INTJ_NPARAMS];
    cb_args[0] = launcher;
    cb_args[1] = blob;
    cb_args[2] = nparams_obj;
    cb_args[3] = device_obj;
    for (int i = 0; i < INTJ_NDYN + INTJ_NPARAMS; i++)
      cb_args[4 + i] = dyn[i];
#if INTJ_NRANGES
    cb_args[4 + INTJ_NDYN + INTJ_NPARAMS] = observed;
#endif
    res = PyObject_VectorcallMethod(st->compile_name, cb_args,
                                    4 + INTJ_NDYN + INTJ_NPARAMS, kwnames);
  }
  Py_CLEAR(blob);
  Py_CLEAR(nparams_obj);
  Py_CLEAR(device_obj);
  Py_CLEAR(observed);
  Py_CLEAR(kwnames);
  if (!res)
    return -1;
  /* (function, block_dim, shared, nparams[, compiled]) */
  unsigned long long function;
  unsigned int block_dim, shared, nparams;
  if (!PyArg_ParseTuple(res, "KIII|O", &function, &block_dim, &shared, &nparams,
                        &compiled))
    goto fail;
  if (INTJ_UNLIKELY(block_dim == 0)) { /* marks an empty map slot */
    PyErr_SetString(PyExc_ValueError,
                    "intj: compile callback returned block_dim 0");
    goto fail;
  }
#ifdef INTJ_RETURN_COMPILED
  if (!compiled) {
    PyErr_SetString(PyExc_TypeError,
                    "intj: with return_compiled, a record's fifth item is its "
                    "CompiledKernel");
    goto fail;
  }
#endif
  {
    intj_kernel fresh = {
        (void *)(uintptr_t)function, block_dim, shared, nparams,
#ifdef INTJ_RETURN_COMPILED
        Py_NewRef(compiled),
#endif
    };
    Py_CLEAR(res);
    int taken = 0, failed = 0;
    intj_cache *cache = INTJ_BOUND_CACHE_OF(bound);
    INTJ_WRLOCK(&bound->lock);
    intj_kernel *stored = intj_cache_lookup(cache, key);
    if (!stored) {
      stored = intj_refs_reserve(&bound->refs, INTJ_KERNEL_REFS) == 0
                   ? intj_cache_put(cache, key, &fresh)
                   : NULL;
      taken = stored != NULL;
      failed = stored == NULL;
      if (taken)
        intj_kernel_list(&bound->refs, stored);
    }
    INTJ_RWUNLOCK(&bound->lock);
    if (!taken)
      intj_kernel_release(&fresh);
    if (failed) {
      PyErr_NoMemory();
      return -1;
    }
  }
  return 0;
fail:
  Py_XDECREF(blob);
  Py_XDECREF(nparams_obj);
  Py_XDECREF(device_obj);
  Py_XDECREF(observed);
  Py_XDECREF(kwnames);
  Py_XDECREF(res);
  return -1;
}

static INTJ_ALWAYS_INLINE int intj_parse_call(PyObject *const *args,
                                              Py_ssize_t nargs, int64_t *device,
                                              uint64_t *stream) {
  if (INTJ_UNLIKELY(nargs != INTJ_NCONTROLS + INTJ_NDYN + INTJ_NPARAMS)) {
    PyErr_Format(PyExc_TypeError,
                 "intj: %s takes exactly %d arguments (" INTJ_CONTROLS_DOC
                 ", %d dynamic values and %d kernel arguments), got %zd",
                 INTJ_KERNEL_REPR, INTJ_NCONTROLS + INTJ_NDYN + INTJ_NPARAMS,
                 INTJ_NDYN, INTJ_NPARAMS, nargs);
    return -1;
  }

  /* device / stream */
  /* One byte of the key holds this, so the upper bound is load-bearing: device
   * 256 would alias device 0 and launch on the wrong context.  It is checked
   * here, with the parse, rather than beside the key build -- a zero-volume
   * grid returns below, before any key exists. */
  if (INTJ_UNLIKELY(!PyLong_CheckExact(args[0]) ||
                    intj_as_i64(args[0], device) != 0 || *device < 0 ||
                    *device > 255)) {
    PyErr_SetString(PyExc_TypeError, "intj: device must be an int in [0, 256)");
    return -1;
  }
  int64_t s;
  if (INTJ_UNLIKELY(!PyLong_CheckExact(args[1]) ||
                    intj_as_i64(args[1], &s) != 0 || s < 0)) {
    PyErr_SetString(PyExc_TypeError,
                    "intj: stream must be a non-negative int handle");
    return -1;
  }
  *stream = (uint64_t)s;
  return 0;
}

/* args starts at grid controls, then dynamic values, then the public kernel
 * arguments. */
static PyObject *intj_call(intj_state *st, int64_t device_ordinal,
                           uint64_t stream, PyObject *const *args,
                           intj_bound_launcher *bound, PyObject *launcher) {
  PyObject *const *dyn = args + INTJ_GRID_COUNT;
  PyObject *const *kargs = dyn + INTJ_NDYN;
  /* grid */
  uint32_t dims[3] = {1, 1, 1};
#ifdef INTJ_GRID_DIMS
  for (int i = 0; i < INTJ_GRID_COUNT; i++) {
    if (intj_grid_dim(args[i], &dims[i]) != 0)
      return NULL;
  }
#elif defined(INTJ_GRID_CPP)
  if (intj_eval_grid(args, dims) != 0)
    return NULL;
#elif defined(INTJ_GRID_PY)
  if (intj_grid_py(bound, dyn, kargs, dims) != 0)
    return NULL;
#else
  if (intj_grid_object(args[0], dims) != 0)
    return NULL;
#endif
#ifndef INTJ_RETURN_COMPILED
  if (INTJ_UNLIKELY(dims[0] == 0 || dims[1] == 0 || dims[2] == 0))
    Py_RETURN_NONE;
#endif

  /* Key words are accumulated in registers and written once after decoding. */
  uint64_t key[INTJ_NWORDS];
  uint64_t vals[INTJ_NSLOTS];
  int np = 0;
  int8_t ranges[INTJ_RANGE_LEN];
  if (intj_pack(st, dyn, kargs, key, vals, &np, (uint32_t)device_ordinal, bound,
                ranges) != 0)
    return NULL;

  intj_kernel *kernel = intj_lookup(bound, key);
  if (INTJ_UNLIKELY(!kernel)) {
    if (intj_fill(st, bound, key, np, device_ordinal, dyn, ranges, launcher) !=
        0)
      return NULL;
    kernel = intj_lookup(bound, key);
  }

  /* Held through the launch: `kernel` lives in the map.  Errors are raised
   * after the unlock, because raising allocates and can run Python. */
#ifdef INTJ_RETURN_COMPILED
  PyObject *out = NULL;
#endif
  uint32_t recorded_np = kernel->nparams;
  int32_t status = 0;
  if (INTJ_LIKELY((uint32_t)np == recorded_np)) {
#ifdef INTJ_RETURN_COMPILED
    if (dims[0] && dims[1] && dims[2])
#endif
      status =
          intj_launch(st, kernel, dims[0], dims[1], dims[2], stream, vals, np);
#ifdef INTJ_RETURN_COMPILED
    if (!status)
      out = Py_NewRef(kernel->compiled);
#endif
  }
  INTJ_RWUNLOCK(&bound->lock);
  if (INTJ_UNLIKELY((uint32_t)np != recorded_np)) {
    PyErr_Format(PyExc_RuntimeError,
                 "intj: kernel argument count changed for an identical spec "
                 "key (%d vs %u); this is an intj bug",
                 np, recorded_np);
    return NULL;
  }
  if (INTJ_UNLIKELY(status != 0))
    return intj_driver_error(st, INTJ_LAUNCH_SYMBOL, status);
#ifdef INTJ_RETURN_COMPILED
  return out;
#else
  /* Not Py_NewRef(Py_None) under the lock: from 3.12 None is immortal and
   * Py_RETURN_NONE is a plain return, where Py_NewRef still tests the count. */
  Py_RETURN_NONE;
#endif
}

static PyObject *intj_bound_entry(PyObject *self, PyObject *const *args,
                                  Py_ssize_t nargs) {
  intj_state *st = (intj_state *)((intj_launcher *)self)->state;
  if (INTJ_UNLIKELY(!st)) {
    PyErr_SetString(PyExc_RuntimeError,
                    "intj: bound launcher has been cleared");
    return NULL;
  }
  int64_t device;
  uint64_t stream;
  if (intj_parse_call(args, nargs, &device, &stream) != 0)
    return NULL;
#ifdef INTJ_GRID_PY
  /* CPython's specialized builtin call bypasses its vectorcall recursion guard. */
  if (Py_EnterRecursiveCall(" while calling an intj launcher"))
    return NULL;
#endif
  /* No try/catch: nothing this module calls throws (intj_runtime.h reads
   * torch's fields rather than its throwing accessors). */
  PyObject *result = intj_call(st, device, stream, args + 2, &st->bound, self);
#ifdef INTJ_GRID_PY
  Py_LeaveRecursiveCall();
#endif
  return result;
}

static int intj_traverse_state(void *state, visitproc visit, void *arg) {
  intj_state *st = (intj_state *)state;
  intj_bound_launcher *bound = &st->bound;
  /* `_intj_launcher_base` visits the type and the object's members; never twice */
  Py_VISIT(bound->grid_py);
  Py_VISIT(bound->grid_hidden);
  Py_VISIT(bound->intern);
  Py_VISIT(bound->dtype_name);
  for (int k = 0; k < INTJ_NMEMO; k++)
    Py_VISIT(bound->memo[k].obj);
  /* dtype_type: set by _C_init, dropped only by release */
  Py_VISIT(bound->objtab.dtype_type);
  /* the kernel cache's and the object table's */
  return intj_refs_visit(bound, visit, arg);
}

static void intj_release(void *state) {
  intj_state *st = (intj_state *)state;
  intj_bound_launcher *bound = &st->bound;
  Py_CLEAR(bound->grid_py);
  Py_CLEAR(bound->grid_hidden);
  Py_CLEAR(bound->intern);
  Py_CLEAR(bound->dtype_name);
  for (int k = 0; k < INTJ_NMEMO; k++)
    Py_CLEAR(bound->memo[k].obj);
  intj_objtab_clear(&bound->objtab);
  intj_cache_free(INTJ_BOUND_CACHE_OF(bound), intj_kernel_release);
  intj_refs_free(&bound->refs);
  INTJ_RWLOCK_DESTROY(&bound->lock);
  memset(bound, 0, sizeof *bound);
  __atomic_store_n(&st->bound_active, 0, __ATOMIC_RELEASE);
}

/* Debug/test entry point: the spec key intj would compute for these arguments,
 * without compiling or launching anything.  Used by the differential tests to
 * assert that intj's key is never coarser than triton's specialization. */
static PyObject *intj_spec_key(void *state, PyObject *const *args,
                               Py_ssize_t nargs) {
  intj_state *st = (intj_state *)state;
  intj_bound_launcher *bound = &st->bound;
  int64_t device = 0;
  if (nargs != 1 + INTJ_NDYN + INTJ_NPARAMS || !PyLong_CheckExact(args[0]) ||
      intj_as_i64(args[0], &device) != 0 || device < 0 || device > 255) {
    PyErr_Format(PyExc_TypeError,
                 "intj: spec_key(device, *%d dynamic values, *%d public args)",
                 INTJ_NDYN, INTJ_NPARAMS);
    return NULL;
  }
  uint64_t key[INTJ_NWORDS];
  uint64_t vals[INTJ_NSLOTS];
  int np = 0;
  int8_t ranges[INTJ_RANGE_LEN];
  if (intj_pack(st, args + 1, args + 1 + INTJ_NDYN, key, vals, &np,
                (uint32_t)device, bound, ranges) != 0)
    return NULL;
  return Py_BuildValue("(y#i)", (const char *)key, (Py_ssize_t)INTJ_KEY_BYTES,
                       np);
}

static const intj_launcher_ops intj_ops = {intj_traverse_state, intj_release,
                                           intj_spec_key};

/* _C_init(launcher, launcher_type, dtype_index, interner[, grid_py, fixed])
 * -> the entry's address. Validates and installs the launcher type, dtype
 * index table, and bound module state in one call. A failure leaves the
 * module and launcher unchanged so the next call retries. */
static PyObject *intj_init(PyObject *self, PyObject *const *args,
                           Py_ssize_t nargs) {
  intj_state *st = intj_module_state(self);
  intj_bound_launcher *bound = &st->bound;
  PyObject *entry = NULL;
  if (nargs != 4 + INTJ_GRID_PY_ARGS) {
    PyErr_Format(PyExc_TypeError, "intj: _C_init takes %d arguments, got %zd",
                 4 + INTJ_GRID_PY_ARGS, nargs);
    return NULL;
  }
  PyObject *launcher_type = args[1];
  if (!PyType_Check(launcher_type) ||
      ((PyTypeObject *)launcher_type)->tp_basicsize <
          (Py_ssize_t)sizeof(intj_launcher) ||
      ((PyTypeObject *)launcher_type)->tp_itemsize != 0) {
    PyErr_SetString(PyExc_TypeError, "intj: _C_init needs a C launcher base");
    return NULL;
  }
  PyTypeObject *type = Py_TYPE(args[0]);
  intj_launcher *h = (intj_launcher *)args[0];
  if (!PyType_IsSubtype(type, (PyTypeObject *)launcher_type) ||
      type->tp_itemsize != 0 || h->state || h->module) {
    PyErr_SetString(PyExc_TypeError, "intj: _C_init needs an unbuilt launcher");
    return NULL;
  }
  Py_ssize_t ndtypes = PyBytes_Size(args[2]);
  if (ndtypes < 0)
    return NULL;
  if (ndtypes != INTJ_NDTYPES) {
    PyErr_Format(PyExc_ValueError,
                 "intj: dtype index table must be %d bytes, got %zd",
                 INTJ_NDTYPES, ndtypes);
    return NULL;
  }
  const uint8_t *index = (const uint8_t *)PyBytes_AS_STRING(args[2]);
  /* The key gives the index five bits; 0xFF means unsupported by triton. */
  for (int i = 0; i < INTJ_NDTYPES; i++) {
    if (index[i] >= 32u && index[i] != 0xFFu) {
      PyErr_Format(PyExc_ValueError,
                   "intj: dtype index table[%d] is %u; the spec key has five "
                   "bits for it",
                   i, (unsigned)index[i]);
      return NULL;
    }
  }
  PyObject *interner = args[3];
  if (!PyCallable_Check(interner)) {
    PyErr_SetString(PyExc_TypeError,
                    "intj: _C_init needs the launcher's interner");
    return NULL;
  }
#ifdef INTJ_GRID_PY
  if (!PyCallable_Check(args[4]) || !PyTuple_CheckExact(args[5]) ||
      PyTuple_GET_SIZE(args[5]) != INTJ_NHIDDEN) {
    PyErr_SetString(
        PyExc_TypeError,
        "intj: _C_init needs a callable grid_py and a fixed-value tuple");
    return NULL;
  }
#endif
  if (__atomic_exchange_n(&st->bound_active, 1, __ATOMIC_ACQ_REL)) {
    PyErr_SetString(PyExc_RuntimeError, "intj: module already has a launcher");
    return NULL;
  }
  memcpy(st->torch.abi.dtype_index, index, INTJ_NDTYPES);
  INTJ_RWLOCK_INIT(&bound->lock);
  bound->intern = Py_NewRef(interner);
  bound->dtype_name = PyUnicode_InternFromString("name");
  if (!bound->dtype_name)
    goto fail;
  {
    /* optional: the type the object table keys by `name` (tl.dtype) */
    PyObject *dtype_type = PyObject_GetAttrString(interner, "dtype_type");
    if (dtype_type && PyType_Check(dtype_type))
      bound->objtab.dtype_type = dtype_type;
    else if (dtype_type)
      Py_DECREF(dtype_type);
    else if (PyErr_ExceptionMatches(PyExc_AttributeError))
      PyErr_Clear();
    else
      goto fail;
  }
#ifdef INTJ_GRID_PY
  bound->grid_py = Py_NewRef(args[4]);
  bound->grid_hidden = Py_NewRef(args[5]);
#endif
  if (intj_cache_init(INTJ_BOUND_CACHE_OF(bound)) != 0) {
    PyErr_NoMemory();
    goto fail;
  }
  entry = PyLong_FromVoidPtr((void *)intj_bound_entry);
  if (!entry)
    goto fail;
  h->ops = &intj_ops;
  Py_BEGIN_CRITICAL_SECTION((PyObject *)h);
  h->module = Py_NewRef(self);
  Py_END_CRITICAL_SECTION();
  /* Last: the entry reads it with acquire ordering. */
  __atomic_store_n(&h->state, st, __ATOMIC_RELEASE);
  return entry;
fail:
  intj_release(st); /* drops whatever was filled; the launcher stays unbuilt */
  return NULL;
}

static PyObject *intj_create(PyObject *spec, PyModuleDef *def) {
  (void)def;
  PyObject *name = PyObject_GetAttrString(spec, "name");
  if (!name)
    return NULL;
  PyType_Slot type_slots[] = {{Py_tp_base, &PyModule_Type}, {0, NULL}};
  PyType_Spec type_spec = {
      INTJ_MODULE_NAME "._CKernelModule",
      (int)(intj_module_state_offset(alignof(intj_state)) + sizeof(intj_state)),
      0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE, type_slots};
  PyObject *type = PyType_FromSpec(&type_spec);
  PyObject *module = type ? PyObject_CallOneArg(type, name) : NULL;
  Py_XDECREF(type);
  Py_DECREF(name);
  return module;
}

static int intj_exec(PyObject *m) {
  intj_state *st = intj_module_state(m);

  PyObject *torch = PyImport_ImportModule("torch");
  if (!torch)
    return -1;
  PyObject *tensor = PyObject_GetAttrString(torch, "Tensor");
  PyObject *nn = tensor ? PyObject_GetAttrString(torch, "nn") : NULL;
  PyObject *parameter = nn ? PyObject_GetAttrString(nn, "Parameter") : NULL;
  Py_DECREF(torch);
  Py_XDECREF(nn);
  if (!parameter) {
    Py_XDECREF(tensor);
    return -1;
  }
  st->torch.tensor_type = (PyTypeObject *)tensor;
  st->torch.param_type = (PyTypeObject *)parameter;
  st->compile_name = PyUnicode_InternFromString("_compile_miss");
  if (!st->compile_name)
    return -1;

  st->torch.ptr_range_name = PyUnicode_InternFromString("ptr_range");
  if (!st->torch.ptr_range_name)
    return -1;
  st->torch.int32_max = PyLong_FromLong(INT32_MAX);
  if (!st->torch.int32_max)
    return -1;

  const char *driver_path = INTJ_DRIVER_PATH;
  st->driver = dlopen(driver_path, RTLD_LAZY | RTLD_GLOBAL);
  if (!st->driver) {
    PyErr_Format(PyExc_RuntimeError, "intj: cannot dlopen %s: %s", driver_path,
                 dlerror());
    return -1;
  }
  st->launch = (intj_launch_t)dlsym(st->driver, INTJ_LAUNCH_SYMBOL);
  if (!st->launch) {
    PyErr_SetString(PyExc_RuntimeError,
                    "intj: missing symbol " INTJ_LAUNCH_SYMBOL);
    return -1;
  }
  st->error_string =
      (decltype(st->error_string))dlsym(st->driver, INTJ_ERROR_SYMBOL);
  return 0;
}

static int intj_traverse(PyObject *m, visitproc visit, void *arg) {
  intj_state *st = intj_module_state(m);
  /* ModuleType's traversal leaves the heap type to the module hook. */
  Py_VISIT(Py_TYPE(m));
  Py_VISIT(st->torch.tensor_type);
  Py_VISIT(st->torch.param_type);
  Py_VISIT(st->torch.ptr_range_name);
  Py_VISIT(st->torch.int32_max);
  Py_VISIT(st->compile_name);
  return 0;
}

static int intj_clear(PyObject *m) {
  intj_state *st = intj_module_state(m);
  Py_CLEAR(st->torch.tensor_type);
  Py_CLEAR(st->torch.param_type);
  Py_CLEAR(st->torch.ptr_range_name);
  Py_CLEAR(st->torch.int32_max);
  Py_CLEAR(st->compile_name);
  return 0;
}

static void intj_free(void *m) {
  intj_state *st = intj_module_state((PyObject *)m);
  if (st->driver)
    dlclose(st->driver);
}

static PyMethodDef intj_methods[] = {
    {"_C_init", (PyCFunction)(void (*)(void))intj_init, METH_FASTCALL, NULL},
    {"_C_header_size", intj_header_size, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}};

static PyModuleDef_Slot intj_slots[] = {
    {Py_mod_create, (void *)intj_create},
    {Py_mod_exec, (void *)intj_exec},
#ifdef Py_mod_multiple_interpreters /* 3.12+; older CPython has no such slot */
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#ifdef Py_mod_gil /* 3.13+: a free-threaded build keeps the GIL off for it */
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};

/* The subtype stores intj_state inline, leaving md_state to the loader. */
static struct PyModuleDef intj_module = {PyModuleDef_HEAD_INIT,
                                         INTJ_MODULE_NAME,
                                         NULL,
                                         0,
                                         intj_methods,
                                         intj_slots,
                                         intj_traverse,
                                         intj_clear,
                                         intj_free};
