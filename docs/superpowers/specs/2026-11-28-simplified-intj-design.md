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

## Globals and Triton's cache

intj's global policy covers what `check()`'s dependency walk records, as on
`develop`. That is Triton's own walk, run on intj's copies of the kernel and of
each JIT function it reaches, with three corrections:

- Triton 3.7's callee order is fixed: each callee is walked before its globals
  merge.
- A closure's names shadow the module's, as codegen sees them.
- A `module.attr` read is recorded as a global of that module.

Those globals are refused by default. Under `assume_constant_globals=True`
their values key the module.

Nothing runs at compile time to extend that policy, and Triton compiles with
its own `ASTSource` under its own identity. This drops about 700 lines that
the Task 7 review rounds added:

- recording what codegen reads beyond the walk: `getattr`/`hasattr` on a
  module, a module alias, a JIT function reached only through `getattr`, a
  local alias or an argument, a callee default written as an expression, and a
  JIT function used as data;
- the static analysis of `triton.constexpr_function` bodies for dynamic reads
  (`intj/constexpr_reads.py`);
- intj's IR-keyed compile identity, and the MLIR comparison of Triton cache
  hits.

Known limitations, as in native Triton:

- A read the walk does not record is neither refused nor keyed: the value it
  has at the first compile is baked into the binary.
- Triton's disk cache key does not tell some inputs apart: such a read's value,
  a plain global's value under the promise (on Triton 3.7, a constexpr
  global's too), and constexprs such as `7` and `"7"`. A compile can then load
  a binary another compile stored under the same key. A private
  `TRITON_CACHE_DIR` per configuration avoids it.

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

| Behavior | Compiled in | Keyed |
|---|---|---|
| `RUNTIME` | when the call's value has it | yes |
| `ASSUME` | always; a promise unless `verify_annotation=True` | no |
| `NEVER` | never | no |

The behaviors are one type used everywhere: `class Spec(str, enum.Enum)` with
members `RUNTIME`, `ASSUME`, `NEVER` (values `"runtime"`, `"assume"`,
`"never"`), exported as the three constants. `CanonicalAnnotation`'s per-fact
fields hold a `Spec`, replacing the strings `"auto"`, `"assume"`, `"never"`;
being a `str` enum, it keeps `RenderKey` serializable, and the template
compares against the new names.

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

1. Triton's `do_not_specialize` fixes all three facts at `NEVER`, and
   `do_not_specialize_on_alignment` fixes `DIV16` at `NEVER`. A `spec` entry
   setting such a fact to `RUNTIME` or `ASSUME` raises `ValueError` at
   `check()`; an entry of `NEVER` agrees and is accepted.
2. Otherwise, the fact's entry in that argument's `spec`.
3. Otherwise, `spec_default`, which is `RUNTIME` (the default) or `NEVER`.
   `ASSUME` is refused: it would compile every integer as the constant 1.

The default fills only facts that apply to the argument's type; a fact listed in `spec` for a
type it does not apply to raises `ValueError` at `check()`; with no declared
or Triton type, an argument may be an integer or a pointer, so any fact may be
listed (today's rule). Assuming both
`ONE` and `DIV16` on an integer stays refused.

Annotation sources:

- intj annotations come only from `annotations=`. An `Arg` written in the
  kernel signature raises `UnsupportedKernel` pointing at `annotations=`, and
  so does an inline `x: None` (formerly intj's shorthand for a per-call
  `None`).
- Triton's own signature annotations keep Triton's meaning: `tl.constexpr`,
  and Triton types (`n: int`, `"tl.int64"`, `x: tl.pointer_type(...)`), with
  Triton's launcher conversions.
- `torch.Tensor` and `tl.tensor` hints, plain, quoted or written
  `torch.Tensor | None`, are ignored, as Triton ignores them. A hint written
  through a global name (`from torch import Tensor`, `Hint = torch.Tensor`) is
  a global that Triton's walk records and its code generator cannot read, so it
  meets the global refusal like any other global.
- `typing.Optional[...]` and `typing.Union[...]` hints, written unquoted,
  directly or through an alias (`Hint = Optional[torch.Tensor]`), raise
  `UnsupportedKernel` at `check()` on the kernel or on any JIT function
  `check()`'s walk reaches. Triton's dependency walk refuses them
  (`Unsupported function referenced: typing.Optional`, Triton 3.7 and 3.8), so
  native Triton cannot compile such a kernel either; write
  `torch.Tensor | None` instead. A quoted one is text Triton's walk never
  reads, and is ignored. intj finds them in the signature before Triton's walk
  runs: a failed walk leaves a recursion placeholder as the function's hash,
  and a later walk accepts that placeholder with no globals recorded. A
  function only codegen selects (through `getattr`, a local alias or an
  argument) meets Triton's own walk, and fails as in Triton. intj compiles the
  user's JIT functions as written and never rewrites one to get past Triton's
  walk.

A Triton-typed parameter (`n: tl.int64`, `n: int`, `x: tl.pointer_type(...)`)
gets its signature type from the annotation, not from the value. The type
decides what the kernel computes, so for such a parameter:

- `Arg(type=...)` is refused (`ValueError` at `check()`).
- `ONE` is `NEVER`, and a `spec` entry setting it to `RUNTIME` or `ASSUME` is
  refused. Triton's binder never folds a typed 1 (`jit.py:414-421` keeps the
  annotated type and drops the constexpr): folded, `n` would become a constant
  that Triton types as `int32`, so `tl.program_id(0) * n` compiles as `int32`
  instead of `int64` (checked by compiling both signatures on gfx942), and
  arithmetic declared 64-bit could overflow.
- `DIV16` and `RANGE32` follow the resolution above: they are attributes
  (`tt.divisibility`, `tt.pointer_range`) that change no type, and Triton
  keeps them for typed parameters.
- A typed float or bool gets no specialization from Triton, and no fact
  applies to it.

The key layout does not change. The rendered C changes only where a typed
parameter loses dead blocks for facts its type cannot hold, and where a tensor
hint no longer selects a tensor-only decoder.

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
4. Same rendered C: a test plugin dumps the render of every module a test
   resolves, by test id and kernel, on the parent and on the commit. Every
   surviving kernel renders identically or with deletions only (blank lines
   dropped, driver paths normalized). A commit whose removal must edit lines
   every module renders (dead state, a removed C entry point) lists those
   exact changes in its plan task and checks them mechanically. For commit 7,
   an old annotation and its new spelling render the same C, except dead
   blocks for facts that cannot apply to a typed parameter.
5. `test_spec_key_is_never_coarser_than_triton`, `test_invariant_host.py` and
   its `test_host_invariant_catches_*` mutation proofs pass. The tuned
   invariant tests leave with commit 2.

Commit 7 adds tests for: `spec_default=NEVER`; a `NEVER` entry on a
`do_not_specialize` parameter; refusing a `RUNTIME` or `ASSUME` entry on a
fact `do_not_specialize` or `do_not_specialize_on_alignment` fixes,
`spec_default=ASSUME`, `Arg(type=)` on a Triton-typed parameter, `ONE` other
than `NEVER` on one, a fact listed for a type it does not apply to, and an
`Arg` in the kernel signature. Its mutation proof: let `spec_default` win over
`do_not_specialize`, and check that a test comparing intj's compiler input
with Triton's own launch of a `do_not_specialize` kernel fails (add that test
if none covers it).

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
