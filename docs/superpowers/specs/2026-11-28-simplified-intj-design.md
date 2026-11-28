# Simplified intj

## Goal

The same users, with fewer moving parts to maintain. Branch `simplified`, cut
from `develop` at `376e6ca`. Removing features is the point; the hot launch
path, the invariant, and every kept feature behave as on `develop`, except the
annotation layer, which is redesigned (below).

Line counts are estimates from a read-only survey of `develop`; `intj/` is
about 12.2k lines.

## Scope

Dropped:

| Feature | `intj/` lines |
|---|---|
| `intj.compat` (`launch`, `launch_or_interpret`) | ~330 |
| Autotune and heuristics (`tuning.py`, `heuristic.py`, `TunedLauncher`) | ~1,960 |
| `bind_args`, `bind_device`, `BindValue` and the bind methods | ~470 |
| `kernel_cache` TSL/ABSL backends | ~560 |
| `TorchAccessMode.RUNTIME_SHIM` and `INTERPRETER` | ~1,000, plus 999 lines of TOML |
| Python < 3.10 and the CPython ABI layer | ~260 |

Together about 4,550 lines (37%). Everything else is kept, including
`no_gpu`, which `tests/test_invariant_host.py` needs for the GPU-free
invariant proof.

## Public interface after the change

`make_launcher` keywords:

- removed: `bind_device`, `bind_args`, `torch_access_mode`, `kernel_cache`,
  `extra_annotation`;
- added: `annotations` (replaces `extra_annotation`), `spec_default`;
- kept: `jit_func`, `options`, `dynamic_options`, `grid_arg_num`, `grid_cpp`,
  `grid_py`, `no_gpu`, `verify_annotation`, `return_compiled`,
  `assume_constant_globals`, `ndebug`, `delayed`.

A `jit_func` wrapped in `@triton.autotune` or `@triton.heuristics` raises
`UnsupportedKernel` at `check()`.

Launcher members (`k.__self__`): `bind_args`, `bind_device_args`,
`unbind_args`, `unbind_device_args`, their in-place `_` twins, and `key_chain`
are removed (with one lookup level, `key_chain` repeats `spec_key`). `options`,
`check`, `build`, `spec_key`, and the `*_delayed` methods and their twins stay.

Exports:

- removed: `Argument`, `Constexpr`, `Annotation`, `SpecializationPolicy`,
  `AUTO`, `Assume`, `Exactly`, `Fact`, `EqualTo`, `Aligned`, `PointerRange`,
  `BindValue`, `KernelCache`, `TorchAccessMode`;
- added: `Arg`, `RUNTIME`, `ASSUME`, `ONE`, `DIV16`, `RANGE32`;
- kept: `make_launcher`, `MakeLauncherOption`, `ClassGlobalWarning`, `NEVER`,
  `INT_TYPES`, `FLOAT_TYPES`.

Modules removed: `intj.compat`, `intj.tuning`, `intj.heuristic`,
`intj.kernel_cache` (and its CLI), `intj.render.deps`, `intj.torch_intf`,
`intj.python_intf`, `intj/tools/check.py`, `intj/tools/abi_detect.py`.
`intj/tools/cpp_detect.py` keeps only the THPVariable layout check.

Platform:

- `STATIC_COMPILE` is the only tensor access mode: every module, `no_gpu` ones
  included, compiles as C++ against torch's headers. With no C++ compiler or no
  torch headers, `check()` raises `UnsupportedKernel` naming what is missing;
  `CppExtensionUnavailable` and the mode fallback go.
- `requires-python = ">=3.10"`; pyright's `pythonVersion` becomes 3.10.

## Annotation design

```python
from intj import Arg, RUNTIME, ASSUME, NEVER, ONE, DIV16, RANGE32

make_launcher(
    kernel,
    spec_default=RUNTIME,
    annotations={
        "x": Arg(type=tl.pointer_type(tl.float16), spec={DIV16: ASSUME}, ptr_range=True),
        "n": Arg(spec={ONE: NEVER}),
        "BLOCK": Arg(value=128),
    },
)
```

Facts are the three properties Triton compiles differently; no other value can
be one:

| Fact | Holds when | Applies to | Compiles as |
|---|---|---|---|
| `ONE` | the value is 1 | integers | a constexpr 1 |
| `DIV16` | the value or data pointer is a multiple of 16 | integers, pointers | `tt.divisibility = 16` |
| `RANGE32` | the tensor's storage is under 2 GiB | pointers | `tt.pointer_range = 32`, per backend as today |

Behaviors, one per (argument, fact):

| Behavior | Compiled in | Keyed | Internal mode |
|---|---|---|---|
| `RUNTIME` | when the call's value has it | yes | `"auto"` |
| `ASSUME` | always; a promise unless `verify_annotation=True` | no | `"assume"` |
| `NEVER` | never | no | `"never"` |

`Arg` fields, all optional:

| Field | Parameter kind | Meaning |
|---|---|---|
| `type` | both | one dtype, or a tuple allowlist (`INT_TYPES`); omitted keeps Triton's inference |
| `spec` | runtime | mapping of fact to behavior |
| `value` | both | bakes the value into the module and removes the parameter from the call |
| `ptr_range` | runtime pointer | reads a tensor's `ptr_range()` as Triton does |
| `power_of_two_or_zero` | constexpr | keys the integer in one byte |

The kernel signature decides the kind (`tl.constexpr` or runtime); a field
given for the other kind raises `ValueError` at `check()`.

Resolution, per (argument, fact):

1. the fact's entry in that argument's `spec`;
2. Triton's `do_not_specialize` (`NEVER` for all three facts) and
   `do_not_specialize_on_alignment` (`NEVER` for `DIV16`);
3. `spec_default`, which is `RUNTIME` (the default) or `NEVER`. `ASSUME` is
   refused: it would compile every integer as the constant 1.

An entry overrides `do_not_specialize`; this is safe because a fact holds for
the value, so specializing on it never changes what the kernel computes, and
the key and the compiler input both come from the resolved modes. The cost is
a compile-cache entry not shared with Triton's own launch. The default fills
only facts that apply to the argument's type; a fact listed in `spec` for a
type it does not apply to raises `ValueError` at `check()`; with no declared
or Triton type, an argument may be an integer or a pointer, so any fact may be
listed (today's rule). Assuming both
`ONE` and `DIV16` on an integer stays refused.

Annotation sources:

- intj annotations come only from `annotations=`. An `Arg` written in the
  kernel signature raises `UnsupportedKernel` pointing at `annotations=`.
- Triton's own signature annotations keep Triton's meaning: `tl.constexpr`,
  and Triton types (`n: int`, `"tl.int64"`, `x: tl.pointer_type(...)`), with
  Triton's launcher conversions.
- `torch.Tensor`, `tl.tensor` and `Optional[...]` hints are ignored, as Triton
  ignores them.

A Triton-typed parameter's type is semantics, not a hint, so for it:

- `Arg(type=...)` is refused;
- `ONE` must be `NEVER` (Triton never folds a typed 1: an `int64` 1 folded to
  a constant would make `x * n` compute in `int32`);
- `DIV16` and `RANGE32` follow the resolution above.

`CanonicalAnnotation` keeps its per-fact modes, so the key layout and the
renderer do not change.

## Commits

Each commit passes the verification below and updates the docs it touches
(`README.md`, `docs/Usage.md`, `AGENTS.md`, `MIGRATION_GAP.md`, `TODO.md`,
`ci/AGENTS.md`), the benchmarks and the CI scripts. There is no separate docs
commit.

1. Drop `intj.compat`, its tests (`test_compat.py`,
   `test_tensor_wrapper_compat.py`, the compat cases in
   `test_compile_options.py`) and its `_imports` entries.
2. Drop autotune and heuristics: `tuning.py`, `heuristic.py`,
   `TunedLauncher`, `TunedCompileState`, the multi-level lookup in the
   template, `key_chain`, `test_tuned.py`, `test_tuning.py`. Add the
   `UnsupportedKernel` refusal for tuner-wrapped kernels.
3. Drop binding: `BindValue`, `bind_device`, `bind_args`, the bind methods and
   their twins, and the keyless fixed-device path (the device is always keyed).
4. Drop TSL/ABSL: `render/deps.py`, `kernel_cache.py`, `KernelCache`, the C++
   map path in `intj_map.h`, `test_kernel_cache.py`, the TSL/ABSL parts of
   `tests/bench_kernel_cache.cpp`.
5. Keep only `STATIC_COMPILE`: drop `torch_intf/`, `abi_detect.py`, most of
   `cpp_detect.py`, the `RUNTIME_SHIM` and `INTERPRETER` readers,
   `TorchAccessMode` and mode selection; `CppExtensionUnavailable` becomes
   `UnsupportedKernel`; tests using `INTERPRETER` move to the only mode;
   `ci/image.py` loses its torch-table check and `ci/matrix.json` its
   `torch_skip_modes`.
6. Python >= 3.10: drop `python_intf/` (`cpython_abi.h` moves to `runtime/`),
   `tools/check.py`, the 3.8/3.9 branches, `tests/run_python_matrix.sh`, and
   the py3.8/py3.9 CI cells; raise `requires-python` and pyright's
   `pythonVersion`.
7. The annotation redesign above, written test-first.

Commit 7 comes last because commits 1-3 delete most of the tests it would
otherwise rewrite.

## Verification

Every commit:

1. `pyright` reports 0 errors.
2. `PYTHONPATH=$PWD VIRTUAL_ENV=../workspace/intj/venv uv run --active --no-sync
   python -m pytest tests -q` passes on gfx942, holding a GPU lock.
3. `ninja -C ci lint typecheck test-cpu` passes.
4. Same rendered C: wrap `intj.render.build.build` to dump each rendered
   source by test id and kernel, on the parent and on the commit. For commits
   1-6, every surviving kernel renders identically with blank lines dropped.
   For commit 7, an old annotation and its new spelling resolve to the same
   `CanonicalAnnotation` and render the same C.
5. `test_spec_key_is_never_coarser_than_triton`, `test_invariant_host.py` and
   its `test_host_invariant_catches_*` mutation proofs pass. The tuned
   invariant tests leave with commit 2.

Commit 7 adds tests for: an entry overriding `do_not_specialize` with
`RUNTIME` and with `ASSUME`; `spec_default=NEVER`; refusing
`spec_default=ASSUME`, `Arg(type=)` on a Triton-typed parameter, `ONE` other
than `NEVER` on one, a fact listed for a type it does not apply to, and an
`Arg` in the kernel signature. Its mutation proof: reverse the resolution order
and check that the invariant test fails.

Once at the end: `benchmarks/bench_launch.py` on `develop` and on the branch;
the hit path is unchanged, so results match within noise (about +-2 ns).

## Untested

- CUDA (sm_89): this machine has no NVIDIA GPU. One run on the NVIDIA machine
  before merging.
- The CI image rebuild after the `ci/matrix.json` changes in commits 5 and 6.

## Risks

- Every module compiles as C++: a first build takes ~2.3 s instead of ~1.3 s
  (MI308X), so the test suite gets slower, by an unmeasured amount.
- A machine without torch headers or a C++ compiler cannot use intj.
- Annotation call sites of existing users change spelling
  (`extra_annotation={"x": Argument(specialize=Assume(Aligned(16)))}` becomes
  `annotations={"x": Arg(spec={DIV16: ASSUME})}`).
