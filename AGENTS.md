# Conventions

Terminology is defined in [CONCETPS.md](CONCETPS.md).

Archtecture of source repo is defined in [ARCH.md](ARCH.md)

Coding style of this repo is defined in [CODING_STYLE.md](CODING_STYLE.md)

## Shared C/C++ and python definitions

Anything both sides need (enums, key layout, structs) is defined **once in C++**:

- `intj/runtime/<name>.h` — the C++ definition.
- `intj/runtime/<name>_python.h` — the nanobind wrapper exposing it to python.

Python imports it from there. Never re-declare a constant in `launcher.py` "kept in
sync" with a header; that copy goes stale silently. Nothing crosses the boundary yet,
so there is no `_python.h` and no nanobind dependency in the tree — add both with the
first thing that actually needs sharing.

`intj/runtime/` also holds the launcher runtime itself: `intj_runtime.h`, the helpers
included by every rendered module, and `cpython_abi.h`, the CPython layer it includes.

`intj/tools/cpp_detect.py` checks the THPVariable layout against Torch's C++
headers: `python -m intj.tools.cpp_detect`.

## Rendering lives in `intj/render/`

- `key.py`: `RenderKey`, everything a module depends on, and the values it holds.
- `context.py`: `RenderContext.from_key(key)`, what the template renders from.
- `entry.c.jinja`: the rendered entry point.
- `build.py`: build flags, compiling, and loading the `.so`.
- `module.py`: assembling the key, loading a module per launcher, and ABI checks.

`plan.py` runs every GPU-free check, in a fixed refusal order, and returns the
`BuildPlan` a build needs: the resolved option plus what is derived from it (key
layout, one `Grid`).
`launcher.py` owns the launcher object, `make_launcher` and the compile
callback; it passes its C stub to `module.py` for module initialization. `compiler.py` turns a
cache miss into the record C launches (`KernelCompiler`), and is the one place
Triton compiles (`triton_load`, the port tests replace). Both sides of the
invariant (key fields, call and key layout, compiler input) live in
`specialization.py`, and every question asked of a scalar type name (its kind,
key width, narrowness order, whether a value fits it, a torch dtype's name, code
and key index) in
`scalar_types.py`. Compile options live in `compile_options.py`: the knob
table (`KNOBS`, read by every launcher), parameter-fed
and forbidden options, the Triton compile hooks intj refuses (`COMPILE_HOOKS`),
and `resolve`, the one merge (base, then a call's
overlay, then knobs) and canonicalization every compile and module key goes
through. `UnsupportedKernel` is in `errors.py` (re-exported by `launcher.py`, as is
`override_compile`).

**`RenderContext` computes, the template writes C.** Every count, offset, slot, flag
and choice (which decoder, which checks, the order of type tests) is a
`RenderContext` field; `RenderContext` contains no C. The template branches on a
boolean, a `none` test, or one field against a literal, loops, interpolates, and
spells C names (`{% set d = 'decoded_' ~ i %}`). It does no arithmetic and uses no
filters, list building or `namespace`. A change to the template that needs a new
value adds a field. `grid_cpp`, lowered to C, reaches it as a `key.Step` list,
which the recursive `lowered` macro writes.

To check that a refactor of either side renders the same C, pickle the `RenderKey`s
a test run builds (wrap `intj.render.build.build`), then compare the old and new
renders of each with blank lines dropped.

## RenderKey is a value type

Frozen, every field immutable (tuples, never lists), so it compares by value, hashes,
and serializes to JSON (what `RenderKey.digest()` hashes). A list field anywhere in it
compares fine and blows up on `hash()`; `test_value_types_compare_hash_and_serialize`
guards that.

The digest covers intj's own Python by content (`intj_sources`), so a renderer
change needs no version bump. A build goes through triton's compile cache, which
sees only the source and the flags as strings: anything else the binary depends on,
such as the contents of a header, reaches a flag (`build._headers_flag`).

## Backends are data, not branches

Everything backend-specific lives in a `Backend` subclass in `backend.py`
(`HipBackend`, `CudaBackend`), and the template branches on its fields
(`error_style`), never on a backend name. Supporting another triton backend should be
a subclass plus `register()`.

`no_gpu=True` is one more backend, not a mode: `HostBackend` (`HOST`, never
registered) is a fake driver whose launch and error-string calls are no-op exports
of `_intj_launcher_base`, so a host module renders and runs the same C as a GPU one.
`backend.select` is the one place a build reads `no_gpu`; past it, "no triton
target" is what says nothing compiles.

## Modules stay out of the import system

Each launcher loads a fresh extension module by hand (`spec_from_file_location`,
`module_from_spec`, `exec_module`). Equal render keys reuse the cached `.so`.
The template uses multi-phase initialization (`PyModuleDef_Init`) to give
each load its own C state and keep it out of `sys.modules`.
`test_modules_stay_out_of_the_import_system` guards both properties.

`_intj_launcher_base` (`intj/launcher_base.py`, `runtime/intj_launcher_base.c`),
the C base every launcher uses, follows the same rule. `Launcher` is the
protocol for the `PyCFunction`. Its `__self__` is a `LauncherState` that embeds
the `PyMethodDef`, subclasses `_intj_launcher_base._CLauncherState`, and has a
Python `_compile_state` slot. The Python behavior base keeps `__slots__ = ()`;
`_over_stub` adds the slot to the
concrete class so the two bases remain layout-compatible. Subclasses may append
Python instance storage while preserving the C base layout. The first call runs
`_build_body`, called by name, and swaps its `ml_meth` from the build shim to
the rendered entry. C keeps only the build
lock and that swap: everything else Python does under the lock goes through
`_C_locked(fn)`, and `_C_set_options` refuses outside it or once built. Every
attribute and method the C type defines is `_C_*`; a public one in the
Python subclass backed by C wraps its `_C_foo`. Each option edit comes in two
forms: `foo` returns a new, unbuilt launcher, and the public `_foo` edits this
one in place (through `_C_locked`, under the build lock) until it is
built. No other private helper is named `_` + a public name. The launcher holds
one `MakeLauncherOptions`, `delayed` included, and nothing derived from it: the
build resolves `delayed`, checks (`build_plan` -> `BuildPlan`, a
return value only), renders, and returns `(entry, resolved options, signature)`.
C prepends the callable's name to the signature and publishes the options and
signature before swapping the entry in. The module's C state embeds the
launcher cache, cache lock and other native launch data. `_C_init` binds that
state to one launcher and caches its address in `state`. The launcher holds the
module reference and uses the `traverse`/`release` ops for the bound data, so
its cache and Python references follow the launcher's lifetime. CPython frees
the C storage with the module. `_C_set_launcher_type` installs the stub's C
base type so `_C_init` can validate the subtype before reading its fields.

The rendered C miss path calls `LauncherState._compile_miss(keyblob, nparams,
device, *dynamic, *args)` by name through the Python C API, the same call from
every module, and reads back `(function, block_dim, shared, nparams[,
compiled])`. When a `ptr_range=True` range is keyed, C also passes `ranges=`,
a dict of the pointer ranges the key measured, by parameter index. `_build_body` stores the Python compile state in the launcher's
`_compile_state` slot after `_C_init` succeeds, before C publishes the rendered
entry: a `KernelCompiler` (the private compiled-kernel cache, specialization
check map, compile options, and miss override). `LauncherState._compile_miss` hands
the miss to `KernelCompiler.miss`, which applies the current compile override
or compiles; C stores the returned record and launches it. C neither stores
nor exposes Python compile state; Python's slot traversal and clearing manage
its lifetime. `override_compile(launcher, fn)` builds the launcher if needed
and returns a no-argument function restoring its previous override. Siblings
are unaffected; replacing an override keeps the private compiler alive.
The native module cache stores launch records. A hit skips the Python compiler.

## The kernel cache is one interface over intj's own table

`intj_cache_{init,lookup,get,put,free}`, instantiated by
`INTJ_DEFINE_CACHE(V)` in `runtime/intj_map.h`, is the whole interface; the entry
template never names the table behind it. Records are stored by value,
so a record pointer is valid only while the launcher's read lock is held; `lookup`
checks a one-entry memo before hashing or probing, and a put clears it. The
cache owns the records it is given (`intj_cache_free` hands each to a release
function). GC never iterates the cache: a stored record's references are
listed in the launcher's `intj_refs` (`runtime/intj_runtime.h`), whose
traverse cannot fail. Every value stored by `INTJ_DEFINE_MAP` must read as occupied
(`block_dim >= 1`); a zeroed slot is what "empty" means,
so a value type or insert path that can store all-zero-but-live breaks every
map. Map-only numbers come from `tests/bench_kernel_cache.cpp`, built by hand
(the command is in its header). `benchmarks/bench_launch.py --last-key`
measures the full host launch path.

## triton and torch are imported on first use, through `_imports`

`import intj` loads neither, so nothing in `intj/` imports them at module top. A
function calls `_imports.ensure_triton_imported()` (or `ensure_torch_imported()`),
then reads the cached name as `_imports.knobs`, `_imports.torch`, ... -- never
`from ._imports import knobs`, which copies the None it starts as. A new name goes
in `_imports.py`. Three modules are imported locally, each site commented:
Gluon's runtime and `torch.utils.cpp_extension` cost tens of ms, and
`triton.backends.amd` is absent from a triton built without it.
`test_importing_intj_imports_neither_triton_nor_torch` guards the rule. Only a
build and `tools/cpp_detect.py` import `cpp_extension`: `cxx_lib_dirs` decides
`check()`'s toolchain refusal and the digest without it wherever it can be
certain. Where it then cannot import, the build raises `UnsupportedKernel`.
`triton.runtime.interpreter` (~4 ms) is never imported: only code that imported
it can hold an `InterpretedFunction`, so `_imports.interpreted_function()` reads
it from `sys.modules`. `test_warm_first_call_skips_unneeded_imports` guards both.

## CPython internals live in `runtime/cpython_abi.h`

Every read past CPython's public API (a struct field, an `_Py` macro, a
`PyUnstable_` call) and every shim for a call 3.10 or 3.11 lacks goes in
`runtime/cpython_abi.h`, never inline in `intj_runtime.h` or the template: one
place to audit when a CPython changes a layout. A shim is guarded by the
version that added its call. Never define `Py_LIMITED_API`: each module is
built for, and loaded into, one interpreter, and the stable ABI would turn the
inline int, float and refcount reads into calls.

intj runs on CPython 3.10 to 3.14, default and free-threaded builds;
`_PYTHONS` in `plan.py` lists them and `check()` refuses any other. 3.13t is
admitted but untested: triton has no wheel for it and no CI cell runs it. To
add a version, run `tests/test_python_compat.py` and `tests/test_runtime.py` on
both of its builds, and recheck what the entry swap relies on: CPython reads
`PyCFunctionObject.m_ml->ml_meth` at every call, specialized call sites
included (`test_first_call_builds_and_swaps_for_old_references`), and
`meth_dealloc` does not read `m_ml` after dropping `m_self` (checked by a
throwaway probe, not a test).

On a free-threaded build, modules declare `Py_MOD_GIL_NOT_USED`. A launcher's
`intj_rwlock` (`runtime/intj_launcher_base.h`, compiled out with the GIL) is
held shared across a launch's lookups and the GPU launch, exclusive by a put,
and never while Python runs; a miss checks again under the write lock before
inserting, since another thread may have filled the key while it compiled.
The publication order (`_C_init` release-stores `state`, then the shim the
entry) is untested on non-TSO hosts.

## Refusals are loud and early

Anything intj cannot do raises `UnsupportedKernel`, preferably in `check()` (at
the latest on the first call; `make_launcher` itself checks nothing about the
kernel: it records its keywords, after importing triton and loading the C
launcher base on its first call in a process), otherwise on the first cache
miss. Never fall back to `JITFunction` silently — a silent fallback turns a
0.3 us call into a 14 us one with no signal.

## The invariant

> same intj spec key ⟹ same triton specialization

A key finer than triton's costs a redundant compile. A key coarser than triton's
launches the wrong binary and does not crash. Every change to argument decoding or
key layout must keep `test_spec_key_is_never_coarser_than_triton` passing, and that
test must be able to fail: mutate the change away and check the test catches it.
`tests/test_invariant_host.py` checks the invariant on `no_gpu=True` builds
with CPU tensors, so it needs Triton but no GPU: the GPU test's kernels plus
seeded random annotations, each under the host driver against CUDA's rules and
under a host driver keying the pointer range against HIP's. Its
`test_host_invariant_catches_*` tests are the mutation proofs. Its binder cases `untyped_dns` and
`typed_int_dns` fail if `spec_default` ever outranks `do_not_specialize`.
To see it, delete the `do_not_specialize` line of `annotation._fixed_facts`.

## Types

`intj/` is pyright-strict (settings in `pyproject.toml`); `tests/` and `benchmarks/`
carry a `# pyright: standard` header. The `reportUnknown*` and `reportMissingTypeStubs`
rules are off project-wide because triton, torch and jinja2 ship no type information —
they say nothing about intj's own code. Values coming out of triton are annotated
`Any` (`JitFunction`, `CompiledKernel`); reaching into a private triton name is fine
where triton has no public equivalent, with a targeted
`# pyright: ignore[reportPrivateUsage]` and a reason.

    pyright   # 0 errors, keep it that way

## Testing

Mark anything untested as untested in the docs.

```
PYTHONPATH=$PWD /tmp/gb2/bin/python -m pytest tests -q     # triton 3.8.0, torch 2.14+rocm7.2, gfx942
PYTHONPATH=$PWD /tmp/gb2/bin/python benchmarks/bench_launch.py
```

The same checks, as CI runs them, are `ninja -C ci` targets (`ci/AGENTS.md`):

```
PYTHON=<venv>/bin/python ninja -C ci            # lint, typecheck, test-cpu
PYTHON=<venv>/bin/python ninja -C ci test-gpu
```

On the NVIDIA machine, `.venv` (uv, CPython 3.12, torch 2.14.1+cu130, triton
3.8.0, RTX 4080 SUPER / sm_89):

```
PYTHONPATH=$PWD .venv/bin/python -m pytest tests -q
PYTHONPATH=$PWD .venv/bin/python benchmarks/bench_launch.py --readme
.venv/bin/pyright --pythonpath .venv/bin/python
```

A backend-conditional test keys off a `Backend` field, not a target name:
`knob_helpers.POINTER_RANGE` / `needs_pointer_range` gate what only a backend
with AMD's `S` bit does, the same way the renderer branches on
`spec_pointer_range`. `needs_hip` stays for what is genuinely HIP-only, such as
the `waves_per_eu` compile option and `knobs.amd.*`.
