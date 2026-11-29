# Simplified intj Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove six features from intj (compat bridge, autotune/heuristics, binding, TSL/ABSL caches, two of three torch access modes, Python < 3.10) and replace the annotation layer with `Arg` / `Spec`, one commit each, without changing the launch hot path or the spec-key invariant.

**Architecture:** Seven removal/redesign commits on branch `simplified`, preceded by a test plugin that dumps every rendered C source so each commit can prove it only deleted dead branches. Removals go leaves first (compat, tuning, binding), then alternative implementations, then the annotation redesign last, when the fewest tests remain to migrate.

**Tech Stack:** Python 3.10+, Triton 3.8, torch 2.14 (ROCm 7), Jinja2 C templates, CPython C API, pytest, pyright (strict on `intj/`), ninja CI targets.

**Spec:** `docs/superpowers/specs/2026-11-28-simplified-intj-design.md`

## Global Constraints

- Every task is one commit on `simplified`, and every commit passes the verification gate below before it is made.
- The invariant holds after every commit: same intj spec key ⟹ same triton specialization. `tests/test_launcher.py::test_spec_key_is_never_coarser_than_triton`, `tests/test_invariant_host.py` and its `test_host_invariant_catches_*` mutation proofs run (not skipped) and pass.
- `no_gpu=True` / `HostBackend` stays.
- From Task 5 on, `STATIC_COMPILE` is the only tensor access mode; a missing C++ compiler or torch headers raises `UnsupportedKernel` at `check()`.
- From Task 6 on, `requires-python = ">=3.10"` and pyright `pythonVersion = "3.10"`.
- Each commit updates the docs, benchmarks and CI scripts its removal touches (`README.md`, `docs/Usage.md`, `AGENTS.md`, `MIGRATION_GAP.md`, `TODO.md`, `CONCETPS.md`, `ci/AGENTS.md`); no separate docs commit.
- CUDA (sm_89) is untested on this branch: the docs say so until it is run on the NVIDIA machine.
- `AGENTS.md` rules apply: `RenderContext` computes and the template writes C; `RenderKey` stays a frozen value type; triton/torch are imported through `_imports`; refusals are loud (`UnsupportedKernel`); `pyright` reports 0 errors; no new docstrings on private functions under ~10 lines.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### Verification gate

Run from the repo root. `DUMP` is the task's dump name (`task-0` ... `task-7`), `PREV` the previous one.

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
export DUMPS=/tmp/intj-render-dumps
```

1. Types: `pyright --pythonpath $V/bin/python` → `0 errors`.
2. Full suite with render dump, holding a GPU lock per the `locking-gpus` skill:
   ```bash
   rm -rf $DUMPS/$DUMP
   INTJ_RENDER_DUMP=$DUMPS/$DUMP \
     PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -p render_dump tests -q -rs
   ```
   → all pass; the `-rs` skip summary lists neither `test_spec_key_is_never_coarser_than_triton` nor `test_invariant_host.py`.
3. CI: `PYTHON=$V/bin/python ninja -C ci lint typecheck test-cpu` → succeeds.
4. Renders: `$V/bin/python tests/render_dump.py $DUMPS/$PREV $DUMPS/$DUMP`. Passing means every surviving kernel is `same` or `deletions-only` (exit 0), except where the task's "expected render result" step lists other changes; that step's own check must then pass. An unlisted `changed` file is a bug in the task, not a reason to update the expectation. `only-old` files are tests the task deletes or renames, and must match its list.

## Review Focus

These inputs are implied by the spec but not exercised by any task's own tests; each has a test added to the owning task (Task 7).

1. `Arg(spec={DIV16: "assume"})` — a plain string where a `Spec` belongs. `Spec` is a `str` enum, so the string compares equal and could slip through; expected: `TypeError` at construction.
2. `@triton.jit(do_not_specialize=[1])` — by index, not name — with `annotations={"n": Arg(spec={DIV16: RUNTIME})}`; expected: the same `ValueError` as the by-name case.
3. `annotations={"nn": Arg(...)}` — a misspelled parameter; expected: `ValueError` naming the unknown parameter.
4. `make_launcher(k, extra_annotation=..., bind_args=..., kernel_cache=..., torch_access_mode=...)` — a caller not yet migrated; expected: `TypeError` for each removed keyword.
5. `@triton.jit(do_not_specialize_on_alignment=["n"])` with `Arg(spec={ONE: ASSUME})`; expected: accepted, because only `DIV16` is fixed.

## Planning decisions

Decided while writing this plan; the spec was updated to match where it said otherwise.

- **Renders.** Gate step 4 accepts `same` and `deletions-only`. Tasks 2, 3, 5 and 7 must edit lines every module renders (Task 2: `key_chain` and the one-level lookup, 46 enumerated added lines; Task 3: dead binding state; Task 5: the `INTJ_TORCH_ACCESS_*` define and `_set_torch_abi`'s layout argument; Task 7: dead fact blocks of typed parameters, tensor hints, `want_size`), and each lists those changes and checks them with its own script. Driver paths in `intj_dlopen("...")` are normalized by the comparer.
- **Task 2** also removes the tuned-only miss protocol: `_compile_miss` loses `stream`/`controls`, the record loses `deps`/`computed`/`meta`.
- **Task 4** moves the only tests of the `block_dim 0` refusal, of records surviving a rehash, and of the one-word map from `tests/test_kernel_cache.py` into `tests/test_launcher.py`; `tests/bench_kernel_cache.cpp` becomes a hand build.
- **Task 5:** removing `torch_skip_modes` from `ci/matrix.json` changes no CI image tag (`ci/image.py` `tag()` hashes `ci/dockerfiles/`, the cell and `PINS`).
- **Task 6** keeps the refusal of untested CPythons (today in `python_intf/`) as `plan._PYTHONS` (3.10-3.14).
- **Task 7:** a fact the parameter's type cannot hold is `NEVER` whatever `spec_default` is; tensor hints are ignored (the tensor-only decoder and its `TypeError` go); an inline `x: None` raises `UnsupportedKernel` like an inline `Arg`; `Arg(type=)` on a Triton-typed parameter and `ONE` other than `NEVER` on one raise `ValueError` at `check()`; a parameter's kind comes only from the kernel signature. `Fact` is `class Fact(str, enum.Enum)` with values `equal_to_one`, `aligned_16`, `pointer_range_32` (the existing field names); `Fact` and `Spec` live in `intj.annotation`, and only their members are exported.

---

### Task 0: Render-dump test plugin and baseline

**Files:**
- Create: `tests/render_dump.py` — pytest plugin that dumps every rendered C source, and a comparer.

**Interfaces:**
- Consumes: `intj.render.module._LOADED` (the process module cache; `_build_module` calls `_LOADED.get(key)` on every module resolution, hit or miss), `intj.render.context.render(key) -> str`, `RenderKey.module_name` (the kernel's name).
- Produces: `-p render_dump` with `INTJ_RENDER_DUMP=<dir>` writes `<test id>__<kernel>__<n>.c`; `python tests/render_dump.py OLD NEW` prints one line per file (`same`, `deletions-only`, `changed`, `only-old`, `only-new`) and a summary, exiting 1 on any `changed` or `only-new`.

- [ ] **Step 1: Write the plugin**

`tests/render_dump.py`:

```python
# pyright: standard
"""Dumps the C source of every module intj resolves, and compares two dumps.

With `-p render_dump` and `INTJ_RENDER_DUMP=<dir>` (tests/ on PYTHONPATH),
every module lookup, cache hit or miss, writes the key's render to
`<dir>/<test id>__<kernel>__<n>.c`, so the files a test produces do not depend
on which earlier test first built a module.

`python tests/render_dump.py OLD NEW` compares two dumps, with blank lines
dropped and driver paths in `intj_dlopen("...")` normalized.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
from pathlib import Path
from typing import Any

_test = "session"
_counts: dict[str, int] = {}


def pytest_configure(config: Any) -> None:
    out = os.environ.get("INTJ_RENDER_DUMP")
    if not out:
        return
    from intj.render import context, module

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)

    class Dumping(dict):
        def get(self, key: Any, default: Any = None) -> Any:
            stem = f"{_test}__{key.module_name}"
            n = _counts.get(stem, 0)
            _counts[stem] = n + 1
            (root / f"{stem}__{n}.c").write_text(context.render(key))
            return super().get(key, default)

    module._LOADED = Dumping(module._LOADED)


def pytest_runtest_setup(item: Any) -> None:
    global _test
    _test = re.sub(r"[^A-Za-z0-9_.-]+", "_", item.nodeid)


# A module dlopens its driver by absolute path: the launcher base's digest
# directory, or a pytest tmp dir. Neither says anything about the render.
_DLOPEN = re.compile(r'intj_dlopen\("[^"]*"\)')


def _lines(path: Path) -> list[str]:
    return [
        _DLOPEN.sub('intj_dlopen("<path>")', line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _verdict(old: Path, new: Path) -> str:
    a, b = _lines(old), _lines(new)
    if a == b:
        return "same"
    ops = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    if all(tag in ("equal", "delete") for tag, *_ in ops):
        return "deletions-only"
    return "changed"


def main(old_dir: str, new_dir: str) -> int:
    old, new = Path(old_dir), Path(new_dir)
    old_names = {p.name for p in old.iterdir()}
    new_names = {p.name for p in new.iterdir()}
    counts: dict[str, int] = {}
    for name in sorted(old_names | new_names):
        if name not in new_names:
            verdict = "only-old"
        elif name not in old_names:
            verdict = "only-new"
        else:
            verdict = _verdict(old / name, new / name)
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict != "same":
            print(verdict, name)
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if counts.get("changed") or counts.get("only-new") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
```

- [ ] **Step 2: Check the comparer on a known pair**

```bash
mkdir -p /tmp/rd-a /tmp/rd-b && printf 'a\n\nb\nc\n' > /tmp/rd-a/x.c && printf 'a\nc\n' > /tmp/rd-b/x.c
printf 'a\n' > /tmp/rd-a/y.c && printf 'z\n' > /tmp/rd-b/y.c
$V/bin/python tests/render_dump.py /tmp/rd-a /tmp/rd-b; echo "exit=$?"
```
Expected:
```
deletions-only x.c
changed y.c
changed=1 deletions-only=1
exit=1
```

- [ ] **Step 3: Check the plugin dumps renders**

```bash
rm -rf /tmp/rd-probe
INTJ_RENDER_DUMP=/tmp/rd-probe \
  PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -p render_dump tests/test_grid.py -q -m 'not gpu'
ls /tmp/rd-probe | head -3; ls /tmp/rd-probe | wc -l
```
Expected: tests pass; file names like `tests_test_grid.py_test_..__<kernel>__0.c`; a nonzero count. Run the same command a second time into `/tmp/rd-probe2` (warm caches) and check `$V/bin/python tests/render_dump.py /tmp/rd-probe /tmp/rd-probe2` reports only `same=<n>`: dumps must not depend on the cache state.

- [ ] **Step 4: Baseline dump**

Run gate step 2 with `DUMP=task-0`. This dump is the baseline Task 1 compares against. Gate step 4 is skipped for Task 0.

- [ ] **Step 5: Run gate steps 1 and 3, then commit**

```bash
git add tests/render_dump.py
git commit -m "test: dump rendered C sources to compare two commits

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 1: Drop `intj.compat`

**Files:**
- Delete: `intj/compat.py`
- Delete: `tests/test_compat.py`
- Delete: `tests/test_tensor_wrapper_compat.py`
- Modify: `intj/_imports.py:28,31,36-37,51-53,64,69-74` — drop `TensorWrapper`, `canonicalize_dtype`, `is_compile_warmup` (only `compat.py` reads them; `scalar_types.py` keeps `type_canonicalisation_dict`)
- Modify: `intj/compile_options.py:43-44` — `KNOBS` comment drops "compat keys its launchers on all of them"
- Modify: `ci/test-cpu.sh:12` — drop `test_compat.py`
- Modify: `docs/Usage.md:637-672` (section deleted), `:696-699`; `AGENTS.md:46`; `MIGRATION_GAP.md:23,26,29,50-51` + one new row
- Test: `tests/test_compile_options.py` — delete `test_compat_keys_on_every_knob_in_the_table` (88-100), the `compat.launch` lines in `test_a_compile_hook_is_refused_at_check` (117-118), the `compat` and `Knob` imports (15, 17)
- Test: `tests/test_launcher.py:5352` — `intj.compat` leaves `test_importing_intj_imports_neither_triton_nor_torch`'s import list

**Interfaces:**
- Consumes: nothing (Task 0 only adds `tests/render_dump.py`).
- Produces: `intj._imports` without `TensorWrapper`, `canonicalize_dtype`, `is_compile_warmup`; `Autotuner` and `Heuristics` stay (Task 2's refusal reads them).

- [ ] **Step 1: Delete the module and its tests**

```bash
git rm intj/compat.py tests/test_compat.py tests/test_tensor_wrapper_compat.py
```

- [ ] **Step 2: Drop compat's names from `intj/_imports.py`**

Delete the declarations `TensorWrapper: Any = None` (28), `canonicalize_dtype: Any = None` (31), and the two lines `#: stays None on a triton without the compile-warmup test runtime` / `is_compile_warmup: Any = None` (36-37). Then in `ensure_triton_imported`:

```python
# before (51-53)
    global JITFunction, TensorWrapper, Autotuner, Heuristics
    global canonicalize_dtype, type_canonicalisation_dict
    global native_specialize_impl, cdiv, is_compile_warmup
# after
    global JITFunction, Autotuner, Heuristics, type_canonicalisation_dict
    global native_specialize_impl, cdiv
```

```python
# before (64, 69-74)
    from triton._utils import canonicalize_dtype, type_canonicalisation_dict
    ...
    from triton.runtime.jit import JITFunction, TensorWrapper

    try:
        from triton._compile_warmup_state import is_compile_warmup  # pyright: ignore[reportMissingImports]  # optional Triton test runtime
    except ImportError:  # Triton versions without compile-warmup mode
        is_compile_warmup = None
    cdiv = found.cdiv
# after
    from triton._utils import type_canonicalisation_dict
    ...
    from triton.runtime.jit import JITFunction

    cdiv = found.cdiv
```

- [ ] **Step 3: Fix the `KNOBS` comment in `intj/compile_options.py:43-44`**

```python
# before
#: Every knob Triton turns into a compile option. A launcher reads them at its
#: first call, and compat keys its launchers on all of them.
# after
#: Every knob Triton turns into a compile option. A launcher reads them at its
#: first call.
```

- [ ] **Step 4: Edit the tests that named compat**

`tests/test_compile_options.py`:
- line 15: `from intj import compat, compile_options  # noqa: E402` -> `from intj import compile_options  # noqa: E402`
- line 17: delete `    Knob,` from the `intj.compile_options` import (its only user is the deleted test)
- delete `test_compat_keys_on_every_knob_in_the_table` (88-100)
- in `test_a_compile_hook_is_refused_at_check` delete

```python
    with pytest.raises(UnsupportedKernel, match=f"knobs.runtime.{hook}"):
        compat.launch(k, (1,), None, 32)
```

`tests/test_launcher.py:5352`:

```python
# before
        "import sys, intj, intj.compat, intj.grid, intj.heuristic, intj.tuning, "
# after
        "import sys, intj, intj.grid, intj.heuristic, intj.tuning, "
```

`ci/test-cpu.sh:12`: `tests+=(test_annotation.py test_compat.py test_compile_options.py test_delayed.py` -> `tests+=(test_annotation.py test_compile_options.py test_delayed.py`.

- [ ] **Step 5: Run the edited tests**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_compile_options.py -q
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_launcher.py::test_importing_intj_imports_neither_triton_nor_torch -q
```

Expected: all pass (`test_compile_options.py`: 12 passed).

- [ ] **Step 6: Grep for leftovers**

```bash
grep -rnE "intj\.compat|compat\.launch|launch_or_interpret|test_compat|tensor_wrapper_compat|_knob_key|is_compile_warmup|_imports\.TensorWrapper|_imports\.canonicalize_dtype|migration bridge" \
  intj tests benchmarks ci docs/Usage.md README.md AGENTS.md TODO.md CONCETPS.md \
  --exclude-dir=out --exclude-dir=__pycache__ --exclude-dir=render_expect
```

Expected: no output; it prints 56 lines on 377e2fb. `MIGRATION_GAP.md` is left out on purpose: it records the removal (Step 7). `docs/superpowers/` holds the historical plans.

- [ ] **Step 7: Docs**

`docs/Usage.md`:
- Delete the section `## Triton-style migration bridge: \`intj.compat\`` (637-672, up to `## Not supported`).
- In "Not supported", the compile-hook bullet (696-699):

```markdown
<!-- before -->
  on them nor calls them. Refused at `check()` and before every compile
  (`intj.compat.launch`: every call); a hook set later does not stop the
  launches of kernels already compiled.
<!-- after -->
  on them nor calls them. Refused at `check()` and before every compile; a
  hook set later does not stop the launches of kernels already compiled.
```

`AGENTS.md:46`: `table (\`KNOBS\`, read by both launchers and compat's launcher key), parameter-fed` -> `table (\`KNOBS\`, read by every launcher), parameter-fed`.

`MIGRATION_GAP.md`:
- Row "Dynamic option with the same name as a constexpr parameter" (23):
  - `**Closed** in \`8df1e41\` (plain launchers, \`compat.launch\`) and \`0be1991\` (autotune/heuristics).` becomes `**Closed** in \`8df1e41\` (plain launchers) and \`0be1991\` (autotune/heuristics).`
  - Its last sentence ends at `...sets the option too (see [Options passing](docs/Usage.md#options-passing)).`, dropping `; through \`compat.launch\` a keyword sets both, as in Triton (see [the bridge](...))`.
- Delete the row "**`compat.launch` has no `assume_constant_globals`**" (26).
- Row "`TensorWrapper` arguments" (29):

```markdown
| **`TensorWrapper` arguments** | `make_launcher` refuses `TensorWrapper`; `intj.compat`, which unwrapped one, is removed. | triton: 14 sites, formerly through `intj.compat` |
```

- In "Gaps that intj refuses by design today", add after the `Iris multi-GPU helpers` row:

```markdown
| Triton's call spelling `kernel[grid](*args, **kwargs)`: `intj.compat` (`launch`, `launch_or_interpret`) is removed, so each site makes a launcher with `make_launcher` | triton: every former `intj.compat` site |
```

- In "Not intj gaps" (50-51): `- compile-warmup interception (triton: 20 bridge sites + 10);` becomes `- compile-warmup interception (triton: 30 sites);`. Delete `- tests that expect the bridge's own errors;`.

README.md, TODO.md, CONCETPS.md, ci/AGENTS.md and the benchmarks never mention compat. Nothing to change there.

- [ ] **Step 8: Run the verification gate (Global Constraints) with DUMP=task-1**

Expected render dump (compare against task-0, `intj_dlopen` paths normalized):
- Every file both dumps hold reports `same`. Task 1 touches no renderer code and no runtime header.
- Files only in task-0: the `test_compat.py` and `test_tensor_wrapper_compat.py` dumps. In the CPU-suite dry run that was one file, `tests_test_compat.py_test_callable_grid_bridge_reuses_kernel_cache__unused_pointer__0.c`; the GPU suite adds more.
- If a deleted compat test was the first to build a module another test reuses, that module's dump moves to the later test's id. The file then exists only in task-1. Accept it only if its content equals an only-in-task-0 file's.

- [ ] **Step 9: Commit**

```bash
git add -A intj tests ci docs/Usage.md AGENTS.md MIGRATION_GAP.md
git commit -F - <<'EOF'
refactor!: drop intj.compat

intj.compat.launch and launch_or_interpret, the Triton-style call bridge,
go with their tests and the _imports names only they read (TensorWrapper,
canonicalize_dtype, is_compile_warmup). Call sites make a launcher with
make_launcher instead; MIGRATION_GAP.md records the gap.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
```

### Task 2: Drop autotune and heuristics; refuse tuner-wrapped kernels; drop `key_chain`

Task 2 removes three things:

- the multi-level lookup;
- the tuned-only miss protocol: the `stream`/`controls` arguments of
  `_compile_miss`, the `deps`/`computed`/`meta` record items, and the result
  `intj_fill` returned for a tuned launch;
- every helper that only tuning used.

The keyless fixed-device path (`nwords == 0`, `bound->fixed_kernel`) stays for
Task 3.

**Files:**
- Delete: `intj/tuning.py`
- Delete: `intj/heuristic.py`
- Delete: `tests/test_tuned.py`
- Delete: `tests/test_tuning.py`
- Modify: `intj/plan.py`
  - 38, 45: the `TuningRender` / `Tuned` imports
  - 88-89: `BuildPlan.tuned`
  - 107-109: `is_chain`
  - 113-202: `build_plan`
  - 276-293: `_checked_kernel`, which now refuses `Autotuner`/`Heuristics`
  - 296-330: `_annotate` loses `chain`, `options` and the `plan_tuning` call
  - 386-412: `_grid` loses `deps`
  - 557-620: `_check_dynamic` loses `tuned` and the autotune-config check
  - 636-640: `_check_kernel`'s message
- Modify: `intj/specialization.py`
  - 33-66: `_cache_key_fields`, no `tuned`, no `exact_key`
  - 69-76: `_dynamic_key_fields`, docstring only
  - 132-152: `call_layout`, no `tuned`
  - 155-238: `KeyLayout.computed_fields` and `key_layout`'s `computed0` go
- Modify: `intj/annotation.py:316-317,321-322` — delete `CanonicalAnnotation.tuned` and `.exact_key`
- Modify: `intj/grid.py`
  - 36-37, 57-59: docstrings
  - 48: the `compile_grid` `deps` parameter
  - 180-192: the `grid_input_dep` branch
- Modify: `intj/compiler.py`
  - 3-6, 153-156, 233, 403: docstrings
  - 250-265: `KernelCompiler.for_candidates`
  - 375-397: `KernelCompiler.candidate`
  - 413-420: `override_compile`'s `TypeError` branch
  - `split_call` and `record` stay: `compile_miss` still uses both.
- Modify: `intj/compile_options.py:3-7` — module docstring (no candidates, no config checks)
- Modify: `intj/launcher.py`
  - 19: `is_chain` import
  - 88: `_compile_state` type
  - 98, 127-133: `_C_key_chain`, `key_chain`
  - 328, 336-338: `_check_target`
  - 340: `_new_compile_state` return type
  - 344-363: `_compile_miss` loses `stream`, `controls`
  - 376-378: `_unbuilt_launcher`
  - 413-422, 444-446: docstring
  - 525, 563-575: `_tuned_loaded`, `_tuned_type`
- Modify: `intj/render/key.py`
  - 24-31: `Operand` docstring
  - 34-70: `Step` docstring and fields `out2`, `c`, `d`, `negate`
  - 74-87: `TuningRender`
  - 176: `RenderKey.tuning`
- Modify: `intj/render/module.py:68,82-83,103,130` — no `tuning`; `nwords=layout.nwords`
- Modify: `intj/render/context.py`
  - delete `ComputedWrite`, `Level`, `_levels`
  - delete `ParamView.exact`, `.exact_kind`, `.meta_slot`
  - delete `RenderContext.tuning`, `tuned`, `tuned_meta`, `tuned_level0`, `grid_eval`, `launch_guard`, `computed_writes`, `levels`, `nlevels`, `inner_levels`, `later_levels`, `ndeps`, `ncomp`, `dep_len`, `comp_len`, `computed_names_len`, `computed_names`, `nmeta`
  - `final_refs` becomes `int(key.return_compiled)`
- Modify: `intj/render/entry.c.jinja` — the regions are in Steps 13-15
- Modify: `intj/runtime/intj_launcher_base.h:51-52` — the `key_chain` op
- Modify: `intj/runtime/intj_launcher_base.c:251-257,356,370-371` — `intj_launcher_base_key_chain`, `_C_key_chain`
- Modify: `intj/runtime/intj_runtime.h` — delete these helpers:
  - 80-91: `intj_grid_input_dep`
  - 137-157: `intj_heur_arg`
  - 159-167: `intj_grid_mod`
  - 169-182: `intj_grid_next_pow2`
  - 235-264: `intj_heur_tensor`
  - 266-282: `intj_heur_dtype`
- Modify: `intj/runtime/intj_map.h:1-8,104-107,222` — comments only
- Modify: `benchmarks/bench_launch.py` — `bench_tuned` (345-377), `--tuned`; `benchmarks/AGENTS.md:16`
- Modify: `ci/test-cpu.sh:13`, `ci/AGENTS.md:46`, `docs/Usage.md`, `AGENTS.md`, `CONCETPS.md`, `TODO.md`, `MIGRATION_GAP.md` (Step 22)
- Test: `tests/test_launcher_object.py` — add `test_tuner_wrapped_kernels_are_refused_at_check`
- Test: `tests/test_launcher.py`
  - 78: imports
  - delete `test_key_chain_of_a_keyless_launcher_is_one_empty_key` (379-389)
  - 517-528, 572-587, 1478-1495: `intj_walk` markers
  - 5074-5100: `_TUNING` replaced
  - 5352: import list
  - 6309, 6319: `intj.tuning` check
- Test: `tests/test_runtime.py`
  - delete `test_key_chain_of_an_ordinary_launcher_is_its_spec_key` (1659-1666)
  - rewrite `test_ordinary_miss_gets_stream_and_grid_controls` (1669-1690)
- Test: `tests/knob_helpers.py:2`, `tests/test_invariant_host.py:14-16` (docstrings), `tests/bench_kernel_cache.cpp:47,54,159-180,187` (`bench_child`, `hit_child`)

**Interfaces:**
- Consumes: Task 1's `intj._imports`, which still has `Autotuner` and `Heuristics`.
- Produces:
  - Refusals:
    - `intj.plan._checked_kernel(option: MakeLauncherOption) -> JitFunction` raises `UnsupportedKernel("intj: @triton.autotune and @triton.heuristics are not supported, got <type>; ...")`.
    - `_check_kernel`'s non-JIT message is `"intj: expected a @triton.jit function, got <type>"`.
  - Layout:
    - `intj.specialization.key_layout(call, device_binding, dynamic=()) -> KeyLayout`, and `KeyLayout(params, device_offset, nwords, dynamic)`.
    - The `"exact_kind"`/`"exact"` field kinds remain, for dynamic values only.
  - Grid: `intj.grid.compile_grid(fn, params, baked, dynamic=()) -> GridCode`.
  - Value types (Task 7 edits `CanonicalAnnotation`):
    - `CanonicalAnnotation` without `tuned`/`exact_key`.
    - `RenderKey` without `tuning`.
    - `BuildPlan` without `tuned`.
    - `Step(op, out, a, b, fn, name, index, then, orelse)`.
  - Miss protocol:
    - `Launcher._compile_miss(keyblob, nparams, device, /, *args, ranges=None)`; C calls it with the dynamic values, then the public arguments, after `device`.
    - The record is `(function, block_dim, shared, nparams[, compiled])`.
    - `intj_launcher_ops = {traverse, release, spec_key}`.
  - Rendered C:
    - `intj_lookup(bound, key)`.
    - `static int intj_fill(st, bound, key, np, device_ordinal, dyn, ranges, launcher)`.
    - Both keep the `{% if nwords %}` / keyless branches, which Task 3 deletes.

- [ ] **Step 1: Write the failing test**

In `tests/test_launcher_object.py`, insert before `def test_decoration_imports_no_torch(kern_dir):` (line 130):

```python
@pytest.mark.parametrize(
    "wrap",
    [
        lambda k: triton.autotune(configs=[triton.Config({})], key=[])(k),
        lambda k: triton.heuristics({})(k),
        lambda k: triton.autotune(configs=[triton.Config({})], key=[])(
            triton.heuristics({})(k)
        ),
    ],
    ids=["autotune", "heuristics", "nested"],
)
def test_tuner_wrapped_kernels_are_refused_at_check(wrap):
    launch = make_launcher(wrap(store))  # decoration refuses nothing
    for run in (launch.__self__.check, lambda: launch(0, 0, 1, 0, 4)):
        with pytest.raises(
            UnsupportedKernel,
            match="@triton.autotune and @triton.heuristics are not supported",
        ):
            run()
    assert not launch.__self__._C_built
```

- [ ] **Step 2: Run it and see it fail**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_launcher_object.py::test_tuner_wrapped_kernels_are_refused_at_check -q
```

Expected: `3 failed`, each `Failed: DID NOT RAISE UnsupportedKernel` at the
`check()` iteration. That iteration fails before the first call runs, so
nothing launches.

- [ ] **Step 3: Refuse tuner wrappers in `intj/plan.py`**

In `_checked_kernel`, insert right after `render_module._verified_cpython_header()  # pyright: ...` (line 283):

```python
    if isinstance(option.jit_func, (_imports.Autotuner, _imports.Heuristics)):
        raise UnsupportedKernel(
            "intj: @triton.autotune and @triton.heuristics are not supported, got "
            f"{type(option.jit_func).__name__}; make the launcher for the @triton.jit "
            "function inside, with every value they would choose given"
        )
```

- [ ] **Step 4: Run it and see it pass**

Same command as Step 2. Expected: `3 passed`.

- [ ] **Step 5: Delete the tuning modules and their tests**

```bash
git rm intj/tuning.py intj/heuristic.py tests/test_tuned.py tests/test_tuning.py
```

- [ ] **Step 6: Finish `intj/plan.py`**

Delete:
- `from .render.key import Param, TuningRender` -> `from .render.key import Param` (38)
- `    from .tuning import Tuned` (45)
- `tuned: Tuned | None  # its render complete` (89); line 88's comment becomes `jit_func: JitFunction  # checked`
- `is_chain` (107-109)
- `tuned=tuned,` in `BuildPlan(...)` (189)

`build_plan` docstring (115-118): `In order: the option's own values; \`TRITON_INTERPRET=1\` and the kernel; its annotations and tuning plan; ...` becomes `In order: the option's own values; \`TRITON_INTERPRET=1\`, tuner wrappers and the kernel; its annotations; ...`.

`build_plan` body, lines 136-173, after:

```python
    dynamic = _check_values(option)
    kernel = _checked_kernel(option)
    options = dict(sorted((option.options or {}).items()))
    kernel = _check_kernel(kernel, options, option.assume_constant_globals)
    if not option.no_gpu:  # a host build compiles nothing
        refuse_compile_hooks()
    global_values = _global_values(kernel) if option.assume_constant_globals else ()
    baked_options = _baked_options(options, kernel, option.extra_annotation)
    resolved = _annotate(option, kernel, baked_options)
    _check_dynamic(dynamic, options, kernel)
    resolved = _mark_dynamic(resolved, dynamic)
    options = {n: v for n, v in options.items() if n not in baked_options}
    # unbound: binding below changes no parameter's place in the call
    numbered = call_layout(resolved)
    grid = _grid(option, resolved, numbered, dynamic)
    access = render_module._resolve_torch_access_mode(option.torch_access_mode)  # pyright: ignore[reportPrivateUsage]  # shared access checks
    _warn_unverifiable(option, resolved, kernel, global_values)
    params, device_binding, args, hidden = _bind(option, resolved)
    if grid.mode == "py":
        grid = dataclasses.replace(grid, hidden=hidden)
    layout = key_layout(call_layout(params), device_binding, dynamic)
    doc = _launch_doc(
```

`_checked_kernel` (276-293), after, which replaces Step 3's insertion:

```python
def _checked_kernel(option: MakeLauncherOption) -> JitFunction:
    """Returns `option.jit_func` unless it is interpreted or a tuner wrapper."""
    _imports.ensure_triton_imported()
    # Decoration never gets here, so a module-level `@make_launcher` still
    # imports under the interpreter; check() and the first call refuse.
    if _imports.knobs.runtime.interpret:
        raise UnsupportedKernel("intj: TRITON_INTERPRET=1 is not supported")
    render_module._verified_cpython_header()  # pyright: ignore[reportPrivateUsage]  # shared ABI check
    kernel = option.jit_func
    if isinstance(kernel, (_imports.Autotuner, _imports.Heuristics)):
        raise UnsupportedKernel(
            "intj: @triton.autotune and @triton.heuristics are not supported, got "
            f"{type(kernel).__name__}; make the launcher for the @triton.jit "
            "function inside, with every value they would choose given"
        )
    interpreted = _imports.interpreted_function()
    if interpreted is not None and isinstance(kernel, interpreted):
        # decorated under `TRITON_INTERPRET=1` and called with it off:
        # `@triton.jit` returned an InterpretedFunction, not a JITFunction,
        # with none of the attributes the analysis below needs
        raise UnsupportedKernel("intj: TRITON_INTERPRET=1 is not supported")
    return kernel
```

`_annotate` (296-330): the signature becomes `(option, kernel, baked_options) -> tuple[ResolvedParam, ...]`, with docstring `"""Returns the kernel's merged annotations.` plus the existing `baked_options` sentence. Delete the `tuned: Tuned | None = None` / `if chain is not kernel: ... plan_tuning(...)` block (314-320). Return `resolved`.

`_grid` (386-412): delete the `deps: Mapping[str, int] | None,` parameter and the `deps,` argument of `compile_grid(...)`.

`_check_dynamic` (557-620):
- Delete the `tuned: Tuned | None,` parameter.
- The `Raises:` line becomes `UnsupportedKernel: A repeated, unknown, forbidden or overwritten name, a runtime parameter, or a name also in \`options\`.`
- Delete the `owned = ...` block (616-620).

`_check_kernel` (636-640):

```python
# before
            "intj: expected a @triton.jit function, optionally wrapped in "
            f"@triton.autotune / @triton.heuristics, got {type(jit_func).__name__}"
# after
            f"intj: expected a @triton.jit function, got {type(jit_func).__name__}"
```

- [ ] **Step 7: `intj/specialization.py` and `intj/annotation.py`**

`_cache_key_fields`:
- Drop `annotation.tuned or` from the first `if` (38).
- The tail (62-66) becomes `return (CacheKeyField("descriptor", 1),) if descriptor else ()`.

`_dynamic_key_fields`: drop the docstring sentence `Laid out like an exact key.`.

`call_layout`: drop `and not annotation.tuned` (142).

`KeyLayout`: delete the field `computed_fields` and its `Attributes:` line.

`key_layout`, after:

```python
def key_layout(
    call: Sequence[Param],
    device_binding: DeviceBinding,
    dynamic: Sequence[str] = (),
) -> KeyLayout:
    """Places the key fields of `call` and of its dynamic values.

    A dynamic value is keyed by its exact value, and its memo follows the
    parameters'.
    """
    fields = tuple(
        (p.index, field) for p in call for field in _cache_key_fields(p.annotation)
    )
    fields += tuple(
        (-1 - j, field)
        for j, name in enumerate(dynamic)
        for field in _dynamic_key_fields(name)
    )
    placement = _layout_fields(fields, device_binding)
    params = ...  # unchanged
    placed = ...  # unchanged
    memo = sum(p.memo is not None for p in call)
    slots = tuple(
        DynamicSlot(
            name,
            placed.get((-1 - j, "exact")),
            placed.get((-1 - j, "exact_kind")),
            memo + j,
        )
        for j, name in enumerate(dynamic)
    )
    return KeyLayout(params, placement.device_offset, placement.nwords, slots)
```

With `computed0 == 0`, as on every ordinary launcher, the old code emitted
the same fields in the same order. So every key layout is unchanged.

`intj/annotation.py`: delete the fields
`#: assigned by an autotune/heuristics layer: never passed, never keyed` /
`tuned: bool = False` (316-317) and
`#: a caller var an autotune layer keys on: keyed by its exact value` /
`exact_key: bool = False` (321-322). Both sit after the nine positional
fields, so `CanonicalAnnotation(...)` calls in tests are unaffected.

- [ ] **Step 8: `intj/grid.py`**

- `GridCode` docstring (36-37): `steps: The evaluator's body.`
- `compile_grid`: delete the parameter `deps: Mapping[str, int] | None = None,` (48) and its `Args:` entry (57-59).
- In the parameter loop, delete the `if deps is not None and name in deps:` branch (180-192). The next branch becomes `if param.annotation.dynamic:`.

- [ ] **Step 9: `intj/compiler.py` and `intj/compile_options.py`**

Delete `KernelCompiler.for_candidates` (250-265) and `KernelCompiler.candidate` (375-397).

Docstrings:
- Module docstring (3-6): ``KernelCompiler` turns a miss into a record. Triton reaches it through one port, `triton_load`: tests replace it to count or fake compiles, and intj's own refusals still apply to whatever it returns.`
- Class docstring (153-156): `A launcher stores one in \`_compile_state\` (\`for_build\`). It holds the compiled kernels, their lock, the identity each key compiled, and the launcher's compile override.`
- `for_build` (233): `"""Returns the compiler of a launcher's misses, for its checked build."""`
- `override_compile` (403): `"""Overrides one launcher's misses and returns a restore function.`

`override_compile` body, after (the `Raises:` section goes too):

```python
    holder = launcher.__self__
    holder.build()
    state = holder._compile_state  # pyright: ignore[reportPrivateUsage]  # launcher internals
    previous = state.override
```

`intj/compile_options.py` module docstring, paragraph 2 (3-7), after:

```
A compile's options are the launcher's `options=`, overlaid by what one call
sets (parameter-fed or dynamic values), then by the knobs Triton derives
options from (`KNOBS`). `resolve` merges them and canonicalizes the result for
a target; everything that compiles or keys a module goes through it.
```

- [ ] **Step 10: `intj/launcher.py`**

- `from .plan import BuildPlan, build_plan, is_chain` becomes `from .plan import BuildPlan, build_plan`.
- `_compile_state: object` becomes `_compile_state: KernelCompiler`.
- Delete the `_C_key_chain` stub (98) and `Launcher.key_chain` (127-133).
- In `_build_body`, delete `self._check_target(b)`. Delete `_check_target` (336-338).
- `def _new_compile_state(self, b: BuildPlan) -> object:` becomes `-> KernelCompiler:`.
- Delete `_tuned_loaded` (525) and `_tuned_type` (563-575).

`_compile_miss` and `_unbuilt_launcher`, after:

```python
    def _compile_miss(
        self,
        keyblob: bytes,
        nparams: int,
        device: int,
        /,
        *args: Any,
        ranges: Mapping[int, bool] | None = None,
    ) -> Any:
        """Returns the record for C to launch on a cache miss.

        `args` are the dynamic values, then the public kernel arguments.
        `ranges`, passed when a `ptr_range=True` range is keyed, are the
        pointer ranges the key measured, by parameter index.
        """
        return self._compile_state.miss(keyblob, nparams, device, *args, ranges=ranges)
```

```python
def _unbuilt_launcher(options: MakeLauncherOption) -> LaunchFunction:
    stub, plain = _stub_and_type()
    return stub.new_launcher(plain, options)
```

`make_launcher` docstring:
- 413-422: `...so a kernel can be decorated directly:`, with the example losing its `@triton.autotune(...)` line.
- 444-446:

```
        jit_func: A `@triton.jit` kernel; `check()` refuses one wrapped in
            `triton.autotune` or `triton.heuristics`. Omit it for the
            decorator factory form.
```

- [ ] **Step 11: `intj/render/key.py` and `intj/render/module.py`**

`key.py`: delete `TuningRender` (74-87) and `RenderKey.tuning` (176).

`Operand.kind` comment: `"temp" (a step's result), "int" (a literal), "int64_min", or "arg" (a call argument)`. Its `index` comment: `the temp's number, the literal or the argument`.

`Step`, after:

```python
@dataclasses.dataclass(frozen=True)
class Step:
    """One statement of a lowered `grid_cpp`.

    `grid.compile_grid` lowers the grid function to steps; the `lowered` macro
    in entry.c.jinja writes each as C.  `op` says what it does and which
    fields it reads:

    - "declare": `out`, `= a` if set.  "assign": `out = a`.
    - "min": `out`, the smaller of `a` and `b`.
    - "checked": `out = intj_grid_<fn>(a, b)`, Python's integer arithmetic.
    - "grid_input": argument `a`, named `name`, as an `fn` ("int" or "bool").
    - "grid_output": `a` as grid dimension `index`.
    - "if": `then` if `a`, else `orelse` if set.
    """

    op: str
    out: Operand | None = None
    a: Operand | None = None
    b: Operand | None = None
    fn: str = ""
    name: str = ""
    index: int = 0
    then: tuple[Step, ...] = ()
    orelse: tuple[Step, ...] | None = None
```

`grid.py` passes at most `op, out` positionally, so dropping `out2` (the old
third field) breaks no call.

`module.py`:
- Delete `tuning = b.tuned.render if b.tuned is not None else None` (68).
- Delete `# tuned levels always use a map` / `nwords = max(...) ...` (82-83).
- `nwords=nwords,` becomes `nwords=layout.nwords,` (103).
- Delete `tuning=tuning,` (130).

- [ ] **Step 12: `intj/render/context.py`**

- Import (17): `from .key import DynamicSlot, Param, RenderKey, Step`.
- `ParamView.decoded` comment (96): `#: \`intj_pack\` decodes it: dynamic values and baked constexprs are not`.
- Delete `ParamView.exact`, `.exact_kind` (136-137) and `.meta_slot` (141), and classes `ComputedWrite`, `Level` (155-179).
- In `RenderContext` delete:
  - `tuning` (209)
  - `tuned`, `tuned_meta`, `tuned_level0` (216-218)
  - `grid_eval` and its comment (221-223)
  - `launch_guard` (235)
  - `computed_writes` (240)
  - `levels` through `nmeta` (250-262), keeping `nranges` and `range_len`
- `final_refs`'s comment becomes `# references a record owns: its CompiledKernel`.

`from_key`:
- Delete `tuning = key.tuning` / `tuned = tuning is not None` (267-268).
- `auto_decode` (288-292) becomes one line, without the ponytail comment:

```python
        auto_decode = not any(_needs_generic_decode(p.annotation) for p in key.params)
```

- `hidden` (297-303) and `meta_names` (305):

```python
        hidden = [
            p for p in key.params if p.call_index is None and not p.annotation.dynamic
        ]
```

  `meta_names` and the `meta_slot=` argument (323) go.
- Delete the block from `levels = _levels(tuning)` through `tuned_meta = ...` (328-333).
- In `cls(...)` delete these keywords:
  - `tuning`, `tuned`, `tuned_meta`, `tuned_level0`, `grid_eval`, `launch_guard`, `computed_writes`
  - `levels`, `nlevels`, `inner_levels`, `later_levels`, `ndeps`, `ncomp`, `dep_len`, `comp_len`
  - `computed_names_len`, `computed_names`, `nmeta`
- Two keywords change:

```python
            guarded=fixed_device or bool(bound) or key.grid_py_mode,
            final_refs=int(key.return_compiled),
```

Delete `_levels` (491-512).

In `_param_view`:
- Delete the `meta_slot` parameter (534) and its keyword (623), and `exact=` / `exact_kind=` (618-619).
- `decoded=` becomes `decoded=not a.dynamic and (not constexpr or not a.baked_value),`.


- [ ] **Step 13: Template, part A: the record, the cache, the lowered language, `intj_pack`, `intj_grid_py`**

In `intj/render/entry.c.jinja`.

Lines 44-94: the macros `rec_type`/`rec_release`, the tuned fields of
`intj_final`, the `tuned_meta` release, the `{% for l in inner_levels %}`
nested-map block, the `{% if not tuned %}` wrapper and `INTJ_V0_RELEASE`.
After:

```jinja
/* One compiled kernel's record, stored by value in the kernel cache. */
typedef struct {
  intj_kernel k;
} intj_final;
static inline int intj_final_live(const intj_final *f) { return intj_kernel_live(&f->k); }

/* Outside any lock: dropping a CompiledKernel may run a finalizer. */
static void intj_final_release(intj_final *f) {
{% if return_compiled %}
  Py_XDECREF(f->k.compiled);
{% endif %}
  (void)f;
}

INTJ_DEFINE_CACHE(intj_final)
#ifdef INTJ_CACHE_INTJ
/* the key, the hash above two words, and the record with no padding */
static_assert(sizeof(intj_cache_slot) == 8 * (INTJ_NWORDS + (INTJ_NWORDS > 2)) + sizeof(intj_kernel),
              "kernel-cache slot layout");
#endif
```

Lines 126-182: the `operand` macro loses `dep`/`comp`, and the `compare`
macro goes. `lowered` keeps only the ops `grid.compile_grid` emits.
`heur_arg`, `heur_tensor`, `heur_dtype`, `grid_input_dep`, `not`, `compare`,
`is_none` and `pick` go, along with the `out2`/`negate` pieces and the
optional `b` of `checked`. The `{% if tuned %}` block of
`intj_tuned_level_<n>` functions (172-182) goes. After:

```jinja
{# o: an Operand of a lowered Step; t: the function's temp prefix #}
{% macro operand(o, t) -%}
{% if o.kind == 'temp' %}{{ t }}_{{ o.index }}{% elif o.kind == 'int' %}{{ o.index }}{% elif o.kind == 'int64_min' %}INT64_MIN{% else %}args[{{ o.index }}]{% endif %}
{%- endmacro %}

{# steps: a lowered grid (key.Step documents each op); pad: indentation #}
{% macro lowered(steps, t, pad) -%}
{% for s in steps -%}
{% if s.op == 'declare' -%}
{{ pad }}int64_t {{ operand(s.out, t) }}{% if s.a is not none %} = {{ operand(s.a, t) }}{% endif %};
{% elif s.op == 'assign' -%}
{{ pad }}{{ operand(s.out, t) }} = {{ operand(s.a, t) }};
{% elif s.op == 'min' -%}
{{ pad }}{{ operand(s.out, t) }} = {{ operand(s.a, t) }} < {{ operand(s.b, t) }} ? {{ operand(s.a, t) }} : {{ operand(s.b, t) }};
{% elif s.op == 'checked' -%}
{{ pad }}if (intj_grid_{{ s.fn }}({{ operand(s.a, t) }}, {{ operand(s.b, t) }}, &{{ operand(s.out, t) }}) != 0) return -1;
{% elif s.op == 'grid_input' -%}
{{ pad }}if (intj_grid_input_{{ s.fn }}({{ operand(s.a, t) }}, "{{ s.name }}", &{{ operand(s.out, t) }}) != 0) return -1;
{% elif s.op == 'grid_output' -%}
{{ pad }}if (intj_grid_output({{ operand(s.a, t) }}, &dims[{{ s.index }}]) != 0) return -1;
{% elif s.op == 'if' -%}
{{ pad }}if ({{ operand(s.a, t) }}) {
{{ lowered(s.then, t, pad ~ '  ') }}{% if s.orelse is not none %}{{ pad }}} else {
{{ lowered(s.orelse, t, pad ~ '  ') }}{% endif %}{{ pad }}}
{% endif -%}
{% endfor -%}
{%- endmacro %}
```

`intj_pack` signature (353-354):

```jinja
                                       uint32_t device, intj_bound_launcher *bound, int8_t *ranges) {
```

Also delete from the template:
- The `{% if p.exact is not none %}` block, "autotune key must be a scalar" plus its two `key_accumulate` lines (497-511).
- The `{% if tuned_level0 %} ... {% else %}  (void)comp;{% endif %}` block (539-548).
- The `{% if tuned_meta %}  intj_refs_push(refs, f->meta);{% endif %}` lines in `intj_final_list` (641-643).

`intj_grid_py` (607-612, 618), after:

```jinja
/* grid_py(meta), where meta maps every parameter's name to its value: the
 * call's, a dynamic value, or a fixed one. */
static int intj_grid_py(intj_bound_launcher *bound, PyObject *const *dyn,
                        PyObject *const *kargs,
                        uint32_t *gx, uint32_t *gy, uint32_t *gz) {
  (void)dyn;
```

In its dict loop, drop `{% elif p.meta_slot is not none %}PyTuple_GET_ITEM(tuned, {{ p.meta_slot }})` from the value expression.

- [ ] **Step 14: Template, part B: one lookup, and a fill that only stores**

Replace lines 676-1053 with the block below. The replaced range runs from
`/* The final record with the read lock held, ...` through the end of
`intj_tuned_grid_py_launch`. It covers `intj_walk`, `intj_computed_names`,
`intj_dep_value`, `intj_fill` and `intj_tuned_grid_py_launch`.

The miss call drops `stream` and the grid `controls`, and takes the dynamic
values directly. The record parse drops `deps`, `computed` and `meta`.
`intj_fill` returns 0/-1, since only a tuned launch used its result.

```jinja
/* The key's record with the read lock held, or NULL with the lock released. */
static INTJ_ALWAYS_INLINE intj_final *intj_lookup(intj_bound_launcher *bound, const uint64_t *key) {
  (void)key;
  INTJ_RDLOCK(&bound->lock);
{% if nwords %}
  intj_final *s0 = intj_cache_lookup(INTJ_BOUND_CACHE_OF(bound), key);
{% else %}
  intj_final *s0 = (intj_final *)bound->fixed_kernel;
{% endif %}
  if (INTJ_UNLIKELY(!s0))
    INTJ_RWUNLOCK(&bound->lock);
  return s0;
}

/* Miss: Python returns the record, stored unless another thread stored one for
 * this key first -- no lock is held while Python runs, so the put rechecks.
 * Returns 0, or -1 with an exception set; the caller then launches the stored
 * record. */
static int intj_fill(intj_state *st, intj_bound_launcher *bound, const uint64_t *key,
                     int np, int64_t device_ordinal, PyObject *const *dyn,
                     const int8_t *ranges, PyObject *launcher) {
  PyObject *blob = PyBytes_FromStringAndSize((const char *)key, INTJ_KEY_BYTES);
  PyObject *nparams_obj = blob ? PyLong_FromLong(np) : NULL;
  PyObject *device_obj = nparams_obj ? PyLong_FromLongLong(device_ordinal) : NULL;
  if (!device_obj) {
    Py_XDECREF(blob); Py_XDECREF(nparams_obj);
    return -1;
  }
  (void)ranges;
  PyObject *kwnames = NULL;
{% if nranges %}
  /* `ranges=`: what the key's range bits measured, by parameter index.  The
   * compile reuses it rather than calling a `ptr_range()` again, which may
   * answer differently. */
  PyObject *observed = PyDict_New();
  int unbuilt = !observed;
{% for p in params if p.range_slot is not none %}
  if (!unbuilt && ranges[{{ p.range_slot }}] >= 0) {
    PyObject *index = PyLong_FromLong({{ p.index }});
    unbuilt = !index || PyDict_SetItem(observed, index,
                                       ranges[{{ p.range_slot }}] ? Py_True : Py_False) != 0;
    Py_XDECREF(index);
  }
{% endfor %}
  kwnames = unbuilt ? NULL : Py_BuildValue("(s)", "ranges");
  if (!kwnames) {
    Py_XDECREF(observed);
    Py_DECREF(blob); Py_DECREF(nparams_obj); Py_DECREF(device_obj);
    return -1;
  }
{% endif %}
  /* after the device: the dynamic values, then the public kernel arguments */
  PyObject *cb_args[5 + INTJ_NDYN + INTJ_NPARAMS];
  cb_args[0] = launcher;
  cb_args[1] = blob; cb_args[2] = nparams_obj; cb_args[3] = device_obj;
  for (int i = 0; i < INTJ_NDYN + INTJ_NPARAMS; i++)
    cb_args[4 + i] = dyn[i];
{% if nranges %}
  cb_args[4 + INTJ_NDYN + INTJ_NPARAMS] = observed;
{% endif %}
  PyObject *res = PyObject_VectorcallMethod(st->compile_name, cb_args,
                                            4 + INTJ_NDYN + INTJ_NPARAMS, kwnames);
  Py_DECREF(blob); Py_DECREF(nparams_obj); Py_DECREF(device_obj);
{% if nranges %}
  Py_DECREF(observed); Py_DECREF(kwnames);
{% endif %}
  if (!res)
    return -1;
  /* (function, block_dim, shared, nparams[, compiled]) */
  unsigned long long function;
  unsigned int block_dim, shared, nparams;
  PyObject *compiled = NULL;
  if (!PyArg_ParseTuple(res, "KIII|O", &function, &block_dim, &shared, &nparams,
                        &compiled)) {
    Py_DECREF(res);
    return -1;
  }
  if (INTJ_UNLIKELY(block_dim == 0)) { /* marks an empty map slot */
    Py_DECREF(res);
    PyErr_SetString(PyExc_ValueError, "intj: compile callback returned block_dim 0");
    return -1;
  }
{% if return_compiled %}
  if (!compiled) {
    Py_DECREF(res);
    PyErr_SetString(PyExc_TypeError,
                    "intj: with return_compiled, a record's fifth item is its CompiledKernel");
    return -1;
  }
{% endif %}
  intj_final fresh;
  memset(&fresh, 0, sizeof(fresh));
  fresh.k.function = (void *)(uintptr_t)function;
  fresh.k.block_dim = block_dim;
  fresh.k.shared = shared;
  fresh.k.nparams = nparams;
{% if return_compiled %}
  fresh.k.compiled = Py_NewRef(compiled);
{% endif %}
  Py_DECREF(res);
  int taken = 0, failed = 0;
{% if nwords %}
  intj_cache *cache = INTJ_BOUND_CACHE_OF(bound);
{% endif %}
  INTJ_WRLOCK(&bound->lock);
{% if not nwords %}
  /* keyless: the launcher's one record, on the heap */
  intj_final *stored = (intj_final *)bound->fixed_kernel;
  if (!stored) {
    stored = intj_refs_reserve(&bound->refs, INTJ_FINAL_REFS) == 0
                 ? (intj_final *)PyMem_RawMalloc(sizeof(intj_final))
                 : NULL;
    if (stored) {
      *stored = fresh;
      bound->fixed_kernel = stored;
      intj_final_list(&bound->refs, stored);
      taken = 1;
    } else {
      failed = 1;
    }
  }
{% else %}
  intj_final *stored = intj_cache_lookup(cache, key);
  if (!stored) {
    stored = intj_refs_reserve(&bound->refs, INTJ_FINAL_REFS) == 0
                 ? intj_cache_put(cache, key, &fresh)
                 : NULL;
    taken = stored != NULL;
    failed = stored == NULL;
    if (taken)
      intj_final_list(&bound->refs, stored);
  }
{% endif %}
  (void)stored;
  INTJ_RWUNLOCK(&bound->lock);
  if (!taken)
    intj_final_release(&fresh);
  if (failed) {
    PyErr_NoMemory();
    return -1;
  }
  return 0;
}
```

- [ ] **Step 15: Template, part C: `intj_eval_grid`, `intj_call`, `intj_release`, `intj_ops`, `intj_spec_key`, `intj_key_chain`**

`intj_eval_grid` (1056-1058): `static int intj_eval_grid(PyObject *const *args, uint32_t dims[3]) {`. Drop both `{% if tuned %}` pieces.

`intj_call`:
- `{% if grid_eval == 'dims' %}` / `'cpp'` / `'py'` become `grid_mode` (1116, 1122, 1127).
- The py branch calls `intj_grid_py(bound, dyn, kargs, &gx, &gy, &gz)` (1132).
- The `{% elif grid_eval == 'deferred' %}` branch goes (1134-1135).

`intj_call`, lines 1145-1199 (from the key comment to the launch comment),
after:

```jinja
  /* Key words are accumulated in registers and written once after decoding. */
  uint64_t key[INTJ_NWORDS];
  uint64_t vals[INTJ_NSLOTS];
  int np = 0;
  int8_t ranges[{{ range_len }}];
  if (intj_pack(st, dyn, kargs, key, vals, &np, (uint32_t)device_ordinal, bound, ranges) != 0)
    return NULL;

  intj_final *kernel = intj_lookup(bound, key);
  if (INTJ_UNLIKELY(!kernel)) {
    if (intj_fill(st, bound, key, np, device_ordinal, dyn, ranges, launcher) != 0)
      return NULL;
    kernel = intj_lookup(bound, key);
  }

  /* Held through the launch: `kernel` lives in the map.  Errors are raised
```

Rest of `intj_call`:
- `{% if launch_guard %}` becomes `{% if return_compiled %}` (1209); the two are equal once nothing is tuned.
- Delete the closing `{% endif %}` of the old `{% if not tuned_meta %}` (1235).

Elsewhere:
- `intj_release` (1310): `intj_cache_free(INTJ_BOUND_CACHE_OF(bound), intj_final_release);`.
- The ops table (1326-1328): delete the `intj_key_chain` forward declaration. The initializer becomes

```jinja
static const intj_launcher_ops intj_ops = {intj_traverse_state, intj_release, intj_spec_key};
```

- `intj_spec_key` (1517-1519): delete `int64_t comp[{{ comp_len }}];`, and the `intj_pack(...)` call ends `..., bound, ranges) != 0)`.
- Delete `intj_key_chain` and its comment (1524-1573).

- [ ] **Step 16: Runtime C**

`intj/runtime/intj_launcher_base.h`: delete
`/* every level's key a call walks; an ordinary launcher's one */` and the
`key_chain` member (51-52).

`intj/runtime/intj_launcher_base.c`:
- Delete `intj_launcher_base_key_chain` (251-257) and the `{"_C_key_chain", ...}` method entry (370-371).
- The comment (355-356) reads ``intj.launcher.Launcher exposes the public ones as `options`, `build()` and `spec_key()`, and runs `check()` and its `_foo` edits``.

`intj/runtime/intj_runtime.h`: delete these helpers, which nothing renders
any more:
- `intj_grid_input_dep` (80-91)
- `intj_heur_arg` (137-157)
- `intj_grid_mod` (159-167)
- `intj_grid_next_pow2` (169-182)
- `intj_heur_tensor` (235-264)
- `intj_heur_dtype` (266-282)

`grid_cpp` lowers only `+ - * //`, `triton.cdiv` and `min`, so
`intj_grid_floor` and the rest stay.

`intj/runtime/intj_map.h`, comments only:
- Lines 1-8: `...instantiated per key width and value type, and the swappable kernel cache.` The lock sentence reads `...holds the module's read lock across its lookup and the launch; a put holds the write lock.` Delete `A value that must not move -- a record owning a child map -- is stored by pointer.`
- Lines 105-106: `fresh slot holds -- a kernel's block_dim.`
- Line 222: `/* The kernel cache behind one interface, ...`

- [ ] **Step 17: `tests/test_launcher.py`**

- Line 78: `from intj.render.key import DynamicSlot, Operand, RenderKey, Step`.
- Delete `test_key_chain_of_a_keyless_launcher_is_one_empty_key` (379-389).
- In `test_repeated_key_uses_last_lookup_before_hash` (517-528) and `test_bind_device_no_map_compiles_once_and_has_no_hash_lookup` (572-587), the slice becomes (ruff-formatted):

```python
    walk_body = source[
        source.index(
            "static INTJ_ALWAYS_INLINE intj_final *intj_lookup"
        ) : source.index("static int intj_fill")
    ]
```

  Then `"intj_walk(" in call` becomes `"intj_lookup(" in call` (525), and `"intj_walk(" in call_body` becomes `"intj_lookup(" in call_body` (587).
- In `test_binding_checked_source_checks_only_where_values_change` (1482-1486, 1492): the same slice markers, indented one level more. `call.index("intj_walk(")` becomes `call.index("intj_lookup(")`.
- Replace `_TUNING` (5074-5084) with

```python
_GRID_CPP = (
    Step("declare", Operand("temp", 0), a=Operand("int", 1)),
    Step("grid_output", a=Operand("temp", 0)),
)
```

  In `test_value_types_compare_hash_and_serialize`, the fourth `differing`
  case (5092) becomes `{"grid_cpp": (Step("grid_output", a=Operand("int", 2)),)}`
  and the builder (5100) becomes
  `build = functools.partial(_make_render_key, grid_cpp=_GRID_CPP)`. A nested
  frozen dataclass stays in the value-type check.
- Line 5352: `"import sys, intj, intj.grid, "`, which drops `intj.heuristic, intj.tuning`.
- In `test_warm_first_call_skips_unneeded_imports`, delete the script line `print("intj.tuning" in sys.modules)` (6309). The assertion (6319) becomes `assert run.stdout.split() == [path, path, "False", "False"]`.

- [ ] **Step 18: `tests/test_runtime.py`, helpers, the C++ map benchmark, CI list**

`tests/test_runtime.py`: delete
`test_key_chain_of_an_ordinary_launcher_is_its_spec_key` (1659-1666).
Replace `test_ordinary_miss_gets_stream_and_grid_controls` (1669-1690) with:

```python
def test_miss_gets_the_device_then_the_arguments(built, stub_module):
    """Every module misses through one call: the device, then the arguments."""
    module, _, _ = built
    calls = []

    def compile_miss(self, keyblob, nparams, device, *args):
        calls.append((device, args))
        return launcher.Launcher._compile_miss(self, keyblob, nparams, device, *args)

    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(module, h, _compile_state(built[2]), _interner())
        ),
        compile_miss=compile_miss,
    )
    args = _args()
    assert launch(*args) is None
    assert [device for device, _ in calls] == [_CALL[0]]
    public = args[len(_CALL) :]
    assert len(calls[0][1]) == len(public)
    assert all(got is passed for got, passed in zip(calls[0][1], public))
```

The old protocol's extra `stream`/`controls` would fail the length assertion.

Docstrings:
- `tests/knob_helpers.py:2`: `"""Helpers for test_launcher.py (not a test module)."""`
- `tests/test_invariant_host.py:14-16`, end of the module docstring: `GPU, against Triton's own per-device binder; dynamic options need a GPU too` / `(\`no_gpu=True\` refuses them).`

`tests/bench_kernel_cache.cpp`: delete
- `INTJ_DEFINE_MAP(bench_child, 2, intj_kernel, 4)` (47)
- `static_assert(sizeof(bench_child_slot) == 40, "slot layout");` (54)
- `hit_child` with its comment (159-180)
- `BENCHMARK(hit_child);` (187)

`ci/test-cpu.sh:13`: `test_grid.py test_invariant_host.py test_launcher_object.py)`, which drops `test_tuning.py`.

- [ ] **Step 19: Benchmarks**

`benchmarks/bench_launch.py`:
- Delete `bench_tuned` (345-377) and the `--tuned` option (432-436).
- Delete `elif options.tuned: bench_tuned(...)` (455-456).
- The GPU check (447-448) becomes

```python
    if (options.readme or options.dynamic) and options.no_gpu:
        parser.error("--readme and --dynamic need the GPU; drop --no-gpu")
```

- Module docstring (7-11): the usage line is `[--no-gpu | --readme | --sweep | --last-key | --dynamic]`, followed by ``...host-only decoding and cache work). `--readme` and `--dynamic` need a GPU; `--sweep` and `--last-key` run on the host only.``

`benchmarks/AGENTS.md:16`: delete the `--tuned` line.

- [ ] **Step 20: Type-check and run the GPU-free tests**

```bash
pyright --pythonpath $V/bin/python
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -q -m 'not gpu' tests/test_runtime.py tests/test_launcher_object.py tests/test_grid.py tests/test_invariant_host.py tests/test_annotation.py tests/test_delayed.py tests/test_compile_options.py
```

Expected: `0 errors`; every test passes. `test_runtime.py` compiles a module
with `-Wall -Werror`, which catches an unused local in the new template.

- [ ] **Step 21: Grep for leftovers**

```bash
grep -rnE 'TunedLauncher|TunedCompileState|intj\.tuning|intj\.heuristic|intj/tuning|intj/heuristic|tuning\.py|heuristic\.py|key_chain|test_tuned|test_tuning|TuningRender|tuned_meta|tuned_level|intj_tuned|exact_key|for_candidates|is_chain|_tuned_type|bench_tuned|--tuned|intj_walk|intj_computed_names|intj_dep_value|intj_heur_|grid_input_dep|intj_grid_next_pow2|intj_grid_mod|hit_child|bench_child|computed_fields|plan_tuning|tuning_render|_check_target|autotune-and-heuristics|INTJ_V0_RELEASE' \
  intj tests benchmarks ci docs/Usage.md README.md AGENTS.md MIGRATION_GAP.md TODO.md CONCETPS.md \
  --exclude-dir=out --exclude-dir=__pycache__ --exclude-dir=journals --exclude-dir=render_expect
```

Expected: no output; it prints 219 lines on 377e2fb. `docs/superpowers/` and
`benchmarks/journals/` are history and are left out.

- [ ] **Step 22: Docs**

`docs/Usage.md`:
- Delete the `k.key_chain(...)` line of the member list (61).
- "Options passing": `Compile options reach a compile in four ways:` becomes `three ways:` (104). Delete the bullet `- an autotune config or heuristic that assigns the option.` (118). Lines 129-131 end at `[Per-call compile options and knobs](#per-call-compile-options-and-knobs-dynamic_options).`, dropping `and [Autotune and heuristics](...)`.
- `no_gpu` (222-224): `...It accepts only default compile options, and refuses \`dynamic_options\` and \`return_compiled\`.`
- "Build on first call" (288): drop `analyzes an autotune/heuristics chain,`.
- `dynamic_options` refusals (332): `... instead), and \`no_gpu=True\`.`, dropping `a name an autotune config sets,`.
- Delete the section `## Autotune and heuristics` (373-440, up to `## Argument annotations`).
- In "Not supported", after the bullet `- Unsupported parameter annotations, \`*args\`/\`**kwargs\`, keyword-only parameters.`, add:

```markdown
- `@triton.autotune` and `@triton.heuristics` wrappers. Make the launcher for
  the `@triton.jit` function inside, and give it the values they would choose:
  compile options through `options=` or `dynamic_options`, a `tl.constexpr`
  as a kernel argument or a baked annotation.
```

`AGENTS.md`:
- Line 37: `is derived from it (key layout, one \`Grid\`).`
- Lines 48-50: `...overlay, then knobs) and canonicalization every compile and module key goes through.`
- Lines 62-64: `` value adds a field. `grid_cpp`, lowered to C, reaches it as a `key.Step` list, which the recursive `lowered` macro writes.``
- Lines 108-115:

```markdown
Python `_compile_state` slot). The Python behavior base keeps `__slots__ = ()`;
`_over_stub` adds the slot to the
concrete class so the two bases remain layout-compatible. Subclasses may append
Python instance storage while preserving the C base layout. The first call runs
`_build_body`, called by name, and swaps its `ml_meth` from the build shim to
the rendered entry. C keeps only the build
```

- Lines 134-153, the miss paragraph:

```markdown
The rendered C miss path calls `Launcher._compile_miss(keyblob, nparams,
device, *dynamic, *args)` by name through the Python C API, the same call from
every module, and reads back `(function, block_dim, shared, nparams[,
compiled])`. `_build_body` stores the Python compile state in the launcher's
`_compile_state` slot after `_init` succeeds, before C publishes the rendered
entry: a `KernelCompiler` (the private compiled-kernel cache, specialization
check map, compile options, and miss override). `Launcher._compile_miss` hands
the miss to `KernelCompiler.miss`, which applies the current compile override
or compiles; C stores the returned record and launches it. C neither stores
nor exposes Python compile state; Python's slot traversal and clearing manage
its lifetime. `override_compile(launcher, fn)` builds the launcher if needed
and returns a no-argument function restoring its previous override. Siblings
are unaffected; replacing an override keeps the private compiler alive.
Rendered modules hold no Python compiler or compiled-kernel cache. A cache hit
skips this method.
```

- Line 167: `(a non-null pointer, or \`block_dim >= 1\`)` becomes `(\`block_dim >= 1\`)`.
- Lines 219-222: delete the sentence `For tuned launchers the same holds for ... shows it can fail.`

`CONCETPS.md`:
- 41: `...the key fields of the parameters and dynamic values, then the device byte unless the launcher is bound to a device.`
- 42: `| key field | One piece of the spec key: a parameter's \`descriptor\` (type and facts) or \`payload\` (a constexpr's value), or a dynamic value's \`exact_kind\`/\`exact\`. |`
- 43: `(\`call_index\`, None when baked, bound or dynamic)`
- 53: `` `(function, block_dim, shared, nparams[, compiled])`. ``
- 65: `| overlay | What one call sets over the base: parameter-fed and dynamic values. Validation keeps their names disjoint. |`

`TODO.md`: delete the bullets
- **Multi-GPU on NVIDIA.** (23-24). Its only skipped case was `test_tuned.py`'s; `test_launcher.py:770` handles one card itself.
- **`Autotuner.cache` is not mirrored.** (64-67)
- `Tuned launches decode arguments on the generic path...` (124-125)

`MIGRATION_GAP.md`:
- Row 23 starts `**Closed** in \`8df1e41\`. A \`tl.constexpr\` parameter ... also sets that option on every call, passed or baked;`.
- Row 24: `...is the \`JITFunction\` it launches, so aiter's AOT compile tools and the tests that read \`arg_names\` or source, or launch a Triton reference, ...`
- After Task 1's `Triton's call spelling` row, add:

```markdown
| `@triton.autotune` / `@triton.heuristics` kernels, refused at `check()`: each site gives the values they would choose as options, arguments or baked annotations | triton and aiter: every tuned launcher |
```

`ci/AGENTS.md:46`: `` `test_launcher.py` stays out: collecting it queries the GPU (`knob_helpers`).``

README.md never mentions tuning.

- [ ] **Step 23: Run the verification gate (Global Constraints) with DUMP=task-2**

`test_spec_key_is_never_coarser_than_triton`, `test_invariant_host.py` and its
`test_host_invariant_catches_*` proofs must pass. The tuned invariant tests
are gone with `test_tuned.py`.

Expected render dump against task-1:
- Files only in task-1: those of `test_tuned.py` and `test_tuning.py`.
- Every other file reports `changed`: every module loses `intj_key_chain` and
  the one-level walk scaffolding. No file is `same` or deletions-only.
- The changes are exactly the 46 distinct added lines below; everything else
  is deleted lines. Step 24 checks that.

- [ ] **Step 24: Check the render-dump changes are exactly the expected ones**

`OLD` and `NEW` are the dump directories the gate wrote for DUMP=task-1 and
DUMP=task-2.

```bash
python3 - "$OLD" "$NEW" <<'EOF'
import difflib, pathlib, re, sys
old, new = map(pathlib.Path, sys.argv[1:3])
def lines(p):
    return [re.sub(r'intj_dlopen\("[^"]*"\)', 'intj_dlopen("<driver>")', l.rstrip())
            for l in p.read_text().splitlines() if l.strip()]
EXPECTED = set(r"""
                                            4 + INTJ_NDYN + INTJ_NPARAMS, kwnames);
                                       uint32_t device, intj_bound_launcher *bound, int8_t *ranges) {
                        &compiled)) {
                        PyObject *const *kargs,
                     const int8_t *ranges, PyObject *launcher) {
                     int np, int64_t device_ordinal, PyObject *const *dyn,
    PyErr_NoMemory();
    Py_DECREF(blob); Py_DECREF(nparams_obj); Py_DECREF(device_obj);
    Py_XDECREF(blob); Py_XDECREF(nparams_obj);
    cb_args[4 + i] = dyn[i];
    if (intj_fill(st, bound, key, np, device_ordinal, dyn, ranges, launcher) != 0)
    intj_cache_free(INTJ_BOUND_CACHE_OF(bound), intj_final_release);
    kernel = intj_lookup(bound, key);
    return -1;
    return NULL;
  (void)dyn;
  (void)key;
  /* (function, block_dim, shared, nparams[, compiled]) */
  /* after the device: the dynamic values, then the public kernel arguments */
  PyObject *cb_args[5 + INTJ_NDYN + INTJ_NPARAMS];
  PyObject *compiled = NULL;
  Py_DECREF(blob); Py_DECREF(nparams_obj); Py_DECREF(device_obj);
  cb_args[4 + INTJ_NDYN + INTJ_NPARAMS] = observed;
  if (!PyArg_ParseTuple(res, "KIII|O", &function, &block_dim, &shared, &nparams,
  if (!device_obj) {
  if (!stored) {
  if (INTJ_UNLIKELY(!s0))
  if (failed) {
  if (intj_grid_py(bound, dyn, kargs, &gx, &gy, &gz) != 0)
  if (intj_pack(st, args + 1, args + 1 + INTJ_NDYN, key, vals, &np, (uint32_t)bound->device_ordinal, bound, ranges) != 0)
  if (intj_pack(st, args + 1, args + 1 + INTJ_NDYN, key, vals, &np, (uint32_t)device, bound, ranges) != 0)
  if (intj_pack(st, dyn, kargs, key, vals, &np, (uint32_t)device_ordinal, bound, ranges) != 0)
  int taken = 0, failed = 0;
  intj_final *kernel = intj_lookup(bound, key);
  return 0;
  }
 * Returns 0, or -1 with an exception set; the caller then launches the stored
 * call's, a dynamic value, or a fixed one. */
 * record. */
 * this key first -- no lock is held while Python runs, so the put rechecks.
/* Miss: Python returns the record, stored unless another thread stored one for
/* One compiled kernel's record, stored by value in the kernel cache. */
/* The key's record with the read lock held, or NULL with the lock released. */
static INTJ_ALWAYS_INLINE intj_final *intj_lookup(intj_bound_launcher *bound, const uint64_t *key) {
static const intj_launcher_ops intj_ops = {intj_traverse_state, intj_release, intj_spec_key};
static int intj_fill(intj_state *st, intj_bound_launcher *bound, const uint64_t *key,
""".strip("\n").split("\n"))
added = set()
for name in sorted({p.name for p in old.iterdir()} & {p.name for p in new.iterdir()}):
    for l in difflib.unified_diff(lines(old / name), lines(new / name), lineterm="", n=0):
        if l.startswith("+") and not l.startswith("+++"):
            added.add(l[1:])
print("unexpected:", sorted(added - EXPECTED))
print("never seen:", sorted(EXPECTED - added))
EOF
```

Expected: `unexpected: []` and `never seen: []`. The dry run reproduced this
set from both the CPU-suite dumps and a 72-key matrix: every grid mode,
keyed/fixed/keyless device, `return_compiled`, `ptr_range`, `dynamic_options`.
An `unexpected` line is a real change to review.

- [ ] **Step 25: Commit**

```bash
git add -A intj tests benchmarks ci docs/Usage.md AGENTS.md CONCETPS.md TODO.md MIGRATION_GAP.md
git commit -F - <<'EOF'
refactor!: drop autotune and heuristics; refuse tuner-wrapped kernels

make_launcher on a @triton.autotune or @triton.heuristics kernel now
raises UnsupportedKernel at check() (the first call at the latest),
instead of building a TunedLauncher.

Removed:
- intj.tuning and intj.heuristic.
- The multi-level lookup and its nested key maps.
- The heuristic lowering ops and their runtime helpers.
- key_chain (Python, C base and template).
- The tuned-only miss protocol: _compile_miss loses stream and controls,
  and the record loses deps, computed and meta.

Every module now does one lookup (intj_lookup) and stores misses through
intj_fill. Key layouts are unchanged.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
```

### Task 3: Drop binding (`bind_args`, `bind_device`, `BindValue`, the keyless fixed-device path)

> **Render note.** Every module renders binding code even with nothing bound (`#define INTJ_NBOUND 0`, an owners loop in `intj_traverse_state` and in `intj_release`, and ` + INTJ_NBOUND` in `_init`'s argument check). Removing the state-block fields those lines touch means deleting the lines, and two of them are edits rather than deletions. Step 18 therefore compares against a normalized copy of the Task 2 dump: the known dead lines are dropped, and renamed test ids are mapped. After that, every surviving kernel must report `same`.

**Files:**
- Modify: `intj/annotation.py`. Delete `BindValue` (152-162), `Argument.bind_value` (field 207, docstring 190-191 and 198-201, checks 220-225), `DeviceBinding` (287-292) and `CanonicalAnnotation.bind_value` (313). Delete every `bind_value` branch of `_merge_annotations` (638, 646-657, 683, 747, 778-798, 799-808, 821-830, 839). Delete `import enum`, which is now unused.
- Modify: `intj/__init__.py`. Delete the `BindValue` import, its `__all__` entry and its docstring mention (10, 28, 77).
- Modify: `intj/options.py`. Delete `bind_device` and `bind_args` from `MakeLauncherOption` (30-31) and `MakeLauncherKwargs` (64-65), and drop `"bind_args"` from the snapshot loop in `__post_init__` (48).
- Modify: `intj/launcher.py`. Delete `Launcher._bind_args`, `bind_args`, `_bind_device_args`, `bind_device_args`, `_unbind_args`, `unbind_args`, `_unbind_device_args` and `unbind_device_args` (135-219). Stop passing `*b.args` in `_build_body` (332). Edit the `make_launcher` docstring (441, 454-457, 465-467, 492-495).
- Modify: `intj/plan.py`. Delete `_bind` (444-514), the `BuildPlan.device_binding` and `BuildPlan.args` fields (101-102), the bound-pointer warning in `_warn_unverifiable` (415-431), and the `fixed_device` parameter of `_launch_doc` (517-541). `grid_py` now gets its fixed values (the baked ones) from `_grid` (386-397). Edit the `build_plan` body and docstring (113-201), and drop the `DeviceBinding` and `triton_name` imports.
- Modify: `intj/specialization.py`. Remove `DeviceBinding` from `_layout_fields` (108-125) and `key_layout` (176-238). Make `device_offset` an `int` in `_Placement` and `KeyLayout`. Delete the `bind_value` tests in `_cache_key_fields` (41), `call_layout` (141), `compiler_input` (343-344 docstring, 357-360) and `_lists_attrs` (462).
- Modify: `intj/grid.py`. Delete the bound-parameter refusal in `compile_grid` (205-206).
- Modify: `intj/compiler.py`. Fix the keyless-key comment (366).
- Modify: `intj/backend.py`. Delete `Backend.device_symbol` (26-27) and its three values (49, 71, 91).
- Modify: `intj/render/key.py`. Delete `RenderKey.device_binding` (137) and `device_symbol` (144), make `device_offset: int` (138), and drop the `DeviceBinding` import (10).
- Modify: `intj/render/module.py`. Delete `device_binding=` and `device_symbol=` from `RenderKey(...)` (99, 110).
- Modify: `intj/render/context.py`. Delete these `ParamView` fields: `bound_range_check`, `bound_checks`, `bound_slot` and `init_arg` (118, 125, 138-139); also update its `decoder` doc (98-99). Delete these `RenderContext` fields: `device_symbol`, `bound_params`, `fixed_device`, `lead_args`, `stream_arg`, `init_extra`, `nbound` and `key_words` (197, 213, 215, 226-227, 230, 241, 247). Make `device_write` a plain `KeyWrite` (239). Delete `_bound_checks` (700-708). Edit `from_key` (266-415), `_needs_generic_decode`, `_auto_parts`, `_launch_signature`, `_controls_doc`, `_param_view`, `_decoder` and `_checks`.
- Modify: `intj/render/entry.c.jinja`. The changes:
  - Delete: `INTJ_NBOUND` (35), the `fixed_device` typedef and `device_get` state field (104-106, 114-115), the `bound_type`/`bound_aligned_16` checks (225-226), the bound guard in `intj_pack` (356-361) and the bound decoders (392-398).
  - Delete: the `device_write is none` branch (530), the keyless walk (689-693), the keyless store in `intj_fill` (907-926), the owner loops (1286-1287, 1300-1306), the fixed-kernel release (1307-1319), the ordinal check and device lookup in `_init` (1373-1380, 1407-1414), the bound loop in `_init` (1423-1451) and the `device_get` dlsym (1786-1790).
  - Edit: `INTJ_NWORDS` now reads `nwords`; `stream_arg` becomes `1` and `lead_args` becomes `2` (1095-1096, 1246, 1259-1260); `_init`'s argument count, comment and catch message (1330, 1339-1341, 1468); `spec_key` passes `device` (1519).
- Modify: `intj/runtime/intj_runtime.h`. Delete `INTJ_NBOUND` and `INTJ_BOUND_SLOTS` (843-845, 849). Delete the state-block fields `device_ordinal`, `fixed_kernel`, `owners`, `pointer_bits` and `tensors` (951, 954-955, 963-965), and move the hot-field `static_assert` onto `cache` (984-988). Delete `intj_bind_tensor` (1220-1242), `intj_decode_bound_tensor` (1244-1266) and `intj_decode_pointer` (1268-1294).
- Modify: `intj/runtime/intj_launcher_base.c`. Delete `intj_host_device_get` (440-443) and the `hipDeviceGet` mention in the comment above (426-428).
- Modify: `benchmarks/bench_launch.py`. Delete the `bound tensor`, `bound pointer`, `fixed device map` and `fixed device no-map` rows (320-342), the binding parts of `row` (241-301) and the `bind ms` column. Drop the `BindValue` import (40).
- Modify: `benchmarks/bench_ffi_compare.py`, `benchmarks/bench_hip_module_launch.py` and `benchmarks/bench_intj_ffi_paths.py`. The fixed-device launchers become per-call-device ones.
- Modify: `docs/Usage.md`, `CONCETPS.md` and `TODO.md` (Step 16).
- Test: `tests/test_launcher.py`. Delete 38 binding tests and helpers, convert 8 tests that only used binding as a vehicle, and edit 11 others (Steps 1-2).
- Test: `tests/test_launcher_object.py`, `tests/test_delayed.py`, `tests/test_grid.py`, `tests/test_return_compiled.py`, `tests/test_annotation.py`, `tests/test_runtime.py` and `tests/test_invariant_host.py` (Steps 3-6).

**Interfaces:**
- Consumes these Task 2 results:
  - The template has one lookup level: no `levels` or `later_levels` loops and no `intj_key_chain`.
  - `RenderContext` has no `tuned*` fields.
  - `build_plan` has no tuning stage.
  - `Launcher.key_chain` and its tests are gone. That includes `test_key_chain_of_a_keyless_launcher_is_one_empty_key`; Step 1 deletes it if Task 2 left it.
  - Line hints below are as of 377e2fb. Where Task 2 already rewrote a block, apply only the binding part of the edit.
- Consumes from Task 0: `tests/render_dump.py` and `$DUMPS/task-2`.
- Produces (exact):
  - `intj.annotation.Argument(type=UNSET, specialize=UNSET, value=UNSET, ptr_range=False)`.
  - `CanonicalAnnotation(kind, types, equal_to_one, aligned_16, pointer_range_32, facts, power_of_two_or_zero, baked_value, key_fields=(), ...)`, with no `bind_value`.
  - `specialization._layout_fields(fields) -> _Placement` and `specialization.key_layout(call, ..., dynamic=())`, with no `device_binding` argument and with `KeyLayout.device_offset: int`.
  - `RenderKey` without `device_binding` and `device_symbol`, with `device_offset: int`.
  - `BuildPlan` without `device_binding` and `args`; `BuildPlan.params` is the resolved parameters.
  - `MakeLauncherOption` and `MakeLauncherKwargs` without `bind_device` and `bind_args`.
  - `Backend` without `device_symbol`.
  - The rendered `_init(launcher, interner[, grid_py, fixed values])`.
  - `intj_launcher_state` without `device_ordinal`, `fixed_kernel`, `owners`, `pointer_bits` and `tensors`.
  - Task 5 relies on `intj_runtime.h` no longer containing `intj_bind_tensor`'s `INTJ_TORCH_ACCESS_STATIC_COMPILE` branch.
  - Task 7 relies on `_merge_annotations` having no `bind_value` merge.

- [ ] **Step 1: Delete the binding tests in `tests/test_launcher.py`**

Delete these top-level definitions (377e2fb line ranges, decorators included):

| Lines | Definition |
|---|---|
| 297-313 | `test_bind_device_takes_one_positional_ordinal` |
| 316-330 | `test_bind_device_validates_exact_nonnegative_int32` |
| 333-376 | `test_bind_device_host_ordinals_share_artifact_without_gpu_lookup` |
| 379-388 | `test_key_chain_of_a_keyless_launcher_is_one_empty_key` (if Task 2 left it) |
| 391-417 | `test_bind_device_accepts_every_bound_parameter_name` |
| 420-435 | `test_bind_device_signature_avoids_public_control_names` |
| 438-454 | `test_fixed_device_handles_own_independent_caches` |
| 457-487 | `test_bind_device_dynamic_constexpr_uses_each_handles_map` |
| 530-587 | `test_bind_device_no_map_compiles_once_and_has_no_hash_lookup` |
| 625-655 | `test_bound_handles_each_own_a_cache` |
| 658-710 | `test_bind_device_releases_selected_state_and_owners` |
| 784-804 | `test_bind_device_reports_driver_lookup_failure` |
| 807-826 | `test_bind_device_launches_annotated_ast_source_on_gpu` |
| 829-851 | `test_bind_requires_every_bound_name_once` |
| 854-880 | `test_bound_launcher_is_fastcall_and_hides_bound_parameters` |
| 918-945 | `test_bind_validates_names_before_loading` |
| 948-981 | `test_bind_uses_declaration_order_and_accepts_method_parameter_names` |
| 1030-1062 | `test_bind_tensor_infers_effective_type_and_shares_modules` |
| 1065-1112 | `test_bind_none_materializes_triton_constexpr` |
| 1115-1125 | `class _BoundPointer` |
| 1128-1155 | `test_binding_null_and_structural_rules` |
| 1158-1193 | `test_bind_nulls_and_structural_safety` |
| 1196-1224 | `test_bind_checked_dtype_and_unchecked_promises` |
| 1227-1281 | `test_bind_tensor_rechecks_storage_after_set` |
| 1284-1331 | `test_bind_pointer_checks_once_and_warns_at_check` |
| 1334-1377 | `test_binding_warnings_are_per_parameter_at_check` |
| 1380-1417 | `test_binding_unchecked_assumptions_keep_structural_safety` |
| 1420-1513 | `test_binding_checked_source_checks_only_where_values_change` |
| 1608-1662 | `test_bind_gpu_storage_and_owner_lifetime` |
| 1665-1685 | `test_bind_pointer_snapshots_data_ptr_object_on_gpu` |
| 1688-1709 | `test_bind_null_pointer_reaches_gpu` |
| 1712-1726 | `test_bind_inferred_none_reaches_gpu_as_constexpr` |
| 1729-1761 | `test_bind_mixed_and_baked_values_follow_declaration_order_on_gpu` |
| 1764-1787 | `test_bind_no_gpu_never_uses_target_driver_or_compiler` |
| 1790-1834 | `test_bind_retains_extension_and_collects_owner_cycles` |
| 1837-1876 | `test_bind_native_failure_releases_partial_owners` |
| 2696-2704 | `test_binding_refusals_come_before_provisioning` |
| 4092-4094 | `bound_apply_store` (the `@triton.jit` kernel) |
| 4097-4148 | `test_bind_device_bound_tensor_dynamic_num_warps_object_constexprs` |

Also remove `BindValue,` from the `from intj import (...)` list (51). Keep the `bound_kernel`, `device_kernel` and `pointer_kernel` fixtures: surviving tests use all three, and their kernel names are part of the render-dump file names.

- [ ] **Step 2: Edit the `tests/test_launcher.py` tests that used binding as a vehicle**

`test_benchmark_matrix_runs_without_gpu` (110-148). The label loop becomes:
```python
    for label in ("auto map", "reduced key", "verify off", "verify on", "baked"):
        assert label in run.stdout
```

`test_repeated_key_uses_last_lookup_before_hash` (490-527). Drop the parametrization. The head becomes:
```python
def test_repeated_key_uses_last_lookup_before_hash(device_kernel):
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        extra_annotation={"x": Constexpr(type=tl.int32)},
        torch_access_mode=TorchAccessMode.INTERPRETER,
    )
    module = module_of(launch)
    compiled = []

    def compile_key(key, nparams, device, value):
        compiled.append(value)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for value in (7, 7, 9, 9, 7):
        launch(0, 0, 1, value)
    assert compiled == [7, 9]
```
The source assertions below it stay as Task 2 left them.

`test_bind_device_retry_and_reentrant_miss` (590-622) is replaced by:
```python
def test_retry_and_reentrant_miss(device_kernel):
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        extra_annotation={"x": Constexpr(type=tl.int32)},
        torch_access_mode=TorchAccessMode.INTERPRETER,
    )
    calls = []

    def compile_reentrant(key, nparams, device, value):
        calls.append(value)
        if len(calls) == 1:
            raise ValueError("compile failed")
        if len(calls) == 2:
            launch(0, 0, 1, value)
        return 0, 1, 0, nparams

    override_compile(launch, compile_reentrant)
    assert launch(0, 0, 0, 7) is None
    assert calls == []
    with pytest.raises(ValueError, match="compile failed"):
        launch(0, 0, 1, 7)
    assert launch(0, 0, 1, 7) is None
    assert launch(0, 0, 1, 7) is None
    assert calls == [7, 7, 7]
    with pytest.raises(TypeError, match="stream"):
        launch(0, -1, 1, 7)
```

`test_bind_device_cuda_template_backend_branches_compile` (713-763) is replaced by:
```python
@pytest.mark.parametrize(
    "backend_name,return_compiled",
    [("hip", False), ("hip", True), ("cuda", False), ("cuda", True), ("host", False)],
)
def test_template_backend_branches_compile(
    tmp_path, device_kernel, backend_name, return_compiled
):
    from intj.annotation import _merge_annotations
    from intj.backend import BACKENDS, HOST
    from intj.specialization import call_layout, key_layout

    backend = BACKENDS.get(backend_name, HOST)
    layout = key_layout(
        call_layout(
            _merge_annotations(
                device_kernel, {"x": Argument(type=tl.int32, specialize=NEVER)}
            )
        )
    )
    key = _make_render_key(
        params=layout.params,
        nwords=layout.nwords,
        device_offset=layout.device_offset,
        torch_access_mode="interpreter",
        driver_path="/intj-test-no-driver.so",
        launch_symbol=backend.launch_symbol,
        error_symbol=backend.error_symbol,
        error_style=backend.error_style,
        return_compiled=return_compiled,
    )
    binary = tmp_path / "m.so"
    build(binary, key)  # Build both real-driver branches, but load neither driver.
    assert binary.is_file()
    source = binary.with_suffix(".c").read_text()
    assert f'intj_dlsym(gpu, "{backend.launch_symbol}")' in source
```

`test_bind_device_resolves_without_changing_current_and_checks_first_compile` (766-781) is replaced by the only test of `compiler._check_device`:
```python
def test_first_compile_refuses_a_device_that_is_not_current(device_kernel, monkeypatch):
    current = torch.cuda.current_device()
    launch = make_launcher(device_kernel, torch_access_mode=TorchAccessMode.INTERPRETER)
    monkeypatch.setattr("intj.backend.current_device", lambda: current + 1)
    with pytest.raises(
        UnsupportedKernel,
        match="make the target device current before the first launch",
    ):
        launch(current, 0, 1, 7)
```

`test_bound_launchers_are_fastcall_builtins` (883-915) is replaced by:
```python
def test_launchers_are_fastcall_builtins(scalar_kernel):
    launch = make_launcher(
        scalar_kernel, no_gpu=True, torch_access_mode=TorchAccessMode.INTERPRETER
    )
    assert isinstance(launch, types.BuiltinFunctionType)
    flags = ctypes.pythonapi.PyCFunction_GetFlags
    flags.argtypes = [ctypes.py_object]
    flags.restype = ctypes.c_int
    assert flags(launch) == 0x80  # METH_FASTCALL without METH_KEYWORDS.

    def call():
        return launch(0, 0, 1, 7)

    for _ in range(100):
        assert call() is None
    if sys.version_info[:2] == (3, 12):
        assert "CALL_NO_KW_BUILTIN_FAST" in {
            instruction.opname
            for instruction in dis.get_instructions(call, adaptive=True)  # pyright: ignore[reportCallIssue]  # adaptive= is 3.11+
        }
```

`test_bind_signature_control_names_avoid_kernel_names` (984-1027) is the only test of `_launch_doc`'s renaming. Keep its parametrize list unchanged and replace the function with:
```python
def test_signature_control_names_avoid_kernel_names(
    tmp_path, public_names, control_names
):
    kernel = _kernel_from_source(tmp_path, "control_names", ", ".join(public_names))
    launch = make_launcher(
        kernel, no_gpu=True, torch_access_mode=TorchAccessMode.INTERPRETER
    )
    launch.__self__.build()  # the build sets the signature
    signature = inspect.signature(launch)
    assert tuple(signature.parameters) == (*control_names, *public_names)
    assert all(
        p.kind is inspect.Parameter.POSITIONAL_ONLY
        for p in signature.parameters.values()
    )
    assert launch(0, 0, 1, *range(4, 4 + len(public_names))) is None
```

`test_checked_failures_precede_cold_and_hot_lookup` (1516-1573). Delete the `@pytest.mark.parametrize("bind_device", ...)` decorator and the `bind_device` parameter. The body becomes:
```python
    monkeypatch.setattr("intj.render.module._LOADED", {})
    launch = make_launcher(
        scalar_kernel,
        extra_annotation={"x": annotation},
        no_gpu=True,
        verify_annotation=True,
    )
    calls = []

    def record(key, slots, device, value):
        calls.append(key)
        return 0, 1, 0, slots

    override_compile(launch, record)
    good = 16 if constraint == "aligned_16" else 1
    for warm in (False, True):
        if warm:
            launch(0, 0, 1, good)
        with pytest.raises(error, match=f"x.*{constraint}"):
            launch(0, 0, 1, bad)
        assert len(calls) == int(warm)
```

`test_bind_hot_fastcall_creates_no_python_frame` (1879-1905) is replaced by:
```python
def test_hot_fastcall_creates_no_python_frame(pointer_kernel):
    launch = make_launcher(
        pointer_kernel,
        extra_annotation={
            "x": Argument(type=tl.pointer_type(tl.float32), specialize=NEVER)
        },
        no_gpu=True,
        torch_access_mode=TorchAccessMode.INTERPRETER,
    )
    launch(0, 0, 1, 4096)
    calls = []

    def profile(frame, event, arg):
        if event == "call":
            calls.append(frame.f_code.co_name)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        launch(0, 0, 1, 4096)
    finally:
        sys.setprofile(previous)
    assert calls == []
```

`test_spec_key_is_never_coarser_than_triton` (3394-3482). Delete the `bind_device` parametrize decorator (3394-3396) and the parameter. The launcher selection becomes:
```python
def test_spec_key_is_never_coarser_than_triton(axpy_launcher, kernel):
    ...  # docstring, jit and extra unchanged
    launch = (
        axpy_launcher
        if kernel == "plain"
        else make_launcher(jit, extra_annotation=extra)
    )
    module = module_of(launch)
```

`_recording_input_launcher` (4648-4702):
```python
def _recording_input_launcher(kernel, annotation, *, no_gpu, monkeypatch):
    """Builds a launcher of `kernel` whose cache misses record the compiler input.

    `annotation` annotates parameter `x`.  Each miss appends `(key, source)` to
    the returned list, `source` being the ASTSource Triton would compile; with
    `no_gpu` nothing is compiled.

    Returns:
        A `(launcher, compiler_input, calls)` tuple: the launcher, a function
        mapping public arguments to their ASTSource, and the list of recorded
        misses.
    """
    from intj.backend import current_target
    from intj.compiler import KernelCompiler
    from intj.specialization import compiler_input
    from triton.backends.compiler import GPUTarget
    from triton.compiler import make_backend

    monkeypatch.setattr("intj.render.module._LOADED", {})
    native = make_launcher(
        kernel,
        extra_annotation={"x": annotation},
        no_gpu=no_gpu,
        verify_annotation=True,
        torch_access_mode=TorchAccessMode.INTERPRETER,
    )
    module = _launcher_module(native)
    # Use the placed, resolved annotations.
    from intj.render.module import _LOADED
    ...  # from `params = next(...)` on: unchanged
```

`test_runtime_compiler_input_invariant` (4705-4790). Delete the `bind_device` parametrize (4706) and parameter, then:
```python
    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, monkeypatch=monkeypatch
    )
    controls = (0, 0, 1)
```

`test_runtime_pointer_compiler_input_invariant` (4793-4823). Delete the `bind_device` parametrize (4793) and parameter. The signature becomes `(pointer_kernel, monkeypatch, fact)` and the last call becomes:
```python
    test_runtime_compiler_input_invariant(
        pointer_kernel, monkeypatch, False, Argument(), groups, field
    )
```

`test_no_map_compiler_input_invariant` (4846-4922) is replaced by the device-keyed form. Keep `_attrs_for_backend`.
```python
@pytest.mark.parametrize("no_gpu", [True, False], ids=["host", "gpu"])
@pytest.mark.parametrize(
    "annotation,values,signature,constants,attrs",
    [
        (Argument(type=tl.int32, specialize=NEVER), (7, 9), "i32", (), ()),
        (Argument(type=tl.float64, specialize=NEVER), (1.25, 2.5), "fp64", (), ()),
        (
            Argument(
                type=tl.pointer_type(tl.float32),
                specialize=Assume(Aligned(16), PointerRange(32)),
            ),
            (None, 0),
            "*fp32",
            (),
            (((0,), (("tt.divisibility", 16), ("tt.pointer_range", 32))),),
        ),
        (Constexpr(type=None), (None, None), "constexpr", (((0,), ("none",)),), ()),
    ],
)
def test_device_only_key_compiler_input_invariant(
    scalar_kernel, monkeypatch, no_gpu, annotation, values, signature, constants, attrs
):
    """A key holding only the device byte compiles once, with the declared input."""
    from intj.specialization import CompilerInput

    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, monkeypatch=monkeypatch
    )
    expected = CompilerInput(
        (("x", signature),), constants, _attrs_for_backend(attrs, no_gpu), ()
    )
    for value in values:
        assert native(0, 0, 1, value) is None
        # every accepted call, the hit included
        assert compiler_input(value) == calls[0][1] == expected
        assert calls == [(bytes(8), expected)]
```

`test_spec_key_layout_and_call_indexes` (4925-4964). Drop `DeviceBinding` from the import, call `layout = key_layout(call_layout(_merge_annotations(module.k, None)))`, and delete `assert device_offset is not None`.

`_make_render_key` (4967-5022). Drop `DeviceBinding` from the import. The annotations lose the `bind_value` slot:
```python
    ordinary = CanonicalAnnotation("argument", None, "auto", "auto", "auto", (), False, ())
    constexpr = CanonicalAnnotation("constexpr", None, "auto", "auto", "auto", (), False, ())
    layout = key_layout(
        call_layout(
            (ResolvedParam("x", 0, ordinary), ResolvedParam("BLOCK", 1, constexpr))
        )
    )
```
Delete the `device_binding=DeviceBinding.NOT_FIXED,` and `device_symbol="device_get",` entries of `fields`.

`test_rendered_key_puts_every_byte_where_python_says`. Delete `assert key.device_offset is not None` (6031).

`test_bindings_share_a_launcher_type_with_private_state` (6574-6596) is replaced by:
```python
def test_launchers_share_a_launcher_type_with_private_state(bound_kernel, device_kernel):
    """Launchers of two kernels share one launcher type and keep compile state private."""
    from intj.launcher import _stub

    first, second = (
        make_launcher(kernel, no_gpu=True, torch_access_mode=TorchAccessMode.INTERPRETER)
        for kernel in (bound_kernel, device_kernel)
    )
    assert first(0, 0, 1, 0, 0, 7) is None and second(0, 0, 1, 7) is None
    t1, t2 = type(first.__self__), type(second.__self__)
    assert t1 is t2 and issubclass(t1, _stub().Launcher)
    assert t1.__itemsize__ == 0
    assert first.__self__._compile_state is not second.__self__._compile_state
```

`test_decoration_needs_no_gpu` (6628-6652):
```python
def test_decoration_needs_no_gpu(monkeypatch):
    """Decoration, the decorator form and check() never query a target."""

    def forbidden(*args, **kwargs):
        raise AssertionError("decoration touched the GPU")

    with monkeypatch.context() as patch:
        patch.setattr("intj.backend.current_target", forbidden)
        patch.setattr("intj.backend.current_device", forbidden)
        plain = make_launcher(grid_arg_num=1)(scale)
        plain.__self__.check()  # check() is GPU-free too
    x = torch.ones(64, device="cuda")
    o = torch.zeros_like(x)
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    plain(device, stream, 1, x, o, 64, 2.0, 64)
    torch.cuda.synchronize()
    assert o[0].item() == 2.0
```

- [ ] **Step 3: Edit `tests/test_launcher_object.py`**

1. Line 2 docstring: `"""The launcher object: decoration records options; check() and the option edits."""`.
2. Line 18 becomes `from intj.annotation import Constexpr`. Delete `_POINTER` (29-31).
3. Delete `test_bind_and_unbind_derive_new_launchers` (151-163), `test_bind_on_a_built_launcher_returns_an_unbuilt_one` (180-185) and `test_bind_device_true_points_at_the_method` (214-219).
4. `test_each_launcher_checks_its_own_options` (166-177) becomes:
```python
def test_each_launcher_checks_its_own_options(monkeypatch):
    import intj.launcher as launcher

    calls = []
    real = launcher.build_plan
    monkeypatch.setattr(launcher, "build_plan", lambda o: calls.append(o.ndebug) or real(o))
    base = make_launcher(store, **_HOST)
    for k in (base, base.__self__.replace_delayed(_second)):
        k.__self__.check()
    assert calls == [True, False]
```
5. `test_decoration_snapshots_mutable_arguments` (227-243) becomes:
```python
def test_decoration_snapshots_mutable_arguments():
    annotations: dict[str, object] = {}
    dynamic = []
    launch = make_launcher(
        store, extra_annotation=annotations, dynamic_options=dynamic, **_HOST
    )
    annotations["n"] = Constexpr(value=5)  # would conflict: n is not a constexpr
    dynamic.append("num_warps")  # would be refused: no_gpu compiles nothing
    assert launch(0, 0, 1, 0, 4) is None
    option = _option(launch)
    assert option.extra_annotation == {} and option.dynamic_options == ()
```
6. `_EDITS` (296-305): delete the four `bind_args`, `bind_device_args`, `unbind_args` and `unbind_device_args` entries. `_edit_base` (308-316) becomes:
```python
def _edit_base():
    return make_launcher(store, delayed=_first, **_HOST)
```
7. `test_concurrent_in_place_edits_both_land` (417-431). This is the same read-modify-write under the build lock, now through `_chain_delayed`. The chain stays 100 deep, so it stays under the recursion limit.
```python
def test_concurrent_in_place_edits_both_land():
    k = make_launcher(store, **_HOST)
    barrier, ran = threading.Barrier(2), []

    def chain(name):
        barrier.wait()
        for i in range(50):
            k.__self__._chain_delayed(lambda tag=(name, i): ran.append(tag) or {})

    threads = [threading.Thread(target=chain, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    delayed = _option(k).delayed
    assert delayed is not None
    delayed()
    assert len(ran) == 100
```
8. `test_in_place_edit_racing_the_first_call` (434-459) becomes:
```python
def test_in_place_edit_racing_the_first_call():
    started = threading.Event()

    def delayed():
        started.set()
        time.sleep(0.2)  # the other thread's edit waits on the build lock
        return _HOST

    k = make_launcher(store, delayed=delayed)
    errors = []

    def edit():
        started.wait()
        try:
            k.__self__._chain_delayed(_second)
        except RuntimeError as error:
            errors.append(str(error))

    t = threading.Thread(target=edit)
    t.start()
    assert k(0, 0, 1, 0, 4) is None
    t.join()
    assert len(errors) == 1 and "options are fixed" in errors[0]
    assert _option(k).ndebug is True  # what the module was built from
```

- [ ] **Step 4: Edit `tests/test_delayed.py`**

Delete line 17 (`from intj.annotation import NEVER, Argument, BindValue`) and `_POINTER` (28-30). A sibling launcher is now `base.__self__.replace_delayed(delayed)`, an unbuilt copy with the same `delayed`.

`test_each_launcher_resolves_its_own_delayed` (43-53):
```python
def test_each_launcher_resolves_its_own_delayed():
    delayed, calls = _counting(_HOST)
    base = make_launcher(store, delayed=delayed)
    assert calls == [] and base.__self__.options.delayed is delayed
    assert base.__self__.options.jit_func is store  # known before any call
    children = [base.__self__.replace_delayed(delayed) for _ in range(2)]
    assert all(child(0, 0, 1, 0, 4) is None for child in children)
    assert calls == [1, 1]
    options = children[0].__self__.options
    assert options.delayed is None  # resolved by the build
    assert options.no_gpu is True
```
In `test_concurrent_first_calls_run_it_once_per_launcher` (99), `test_calling_itself_or_a_sibling_is_refused` (146) and `test_a_cross_first_call_of_siblings_is_refused_not_deadlocked` (205), replace each `.__self__.bind_args()` with `.__self__.replace_delayed(delayed)`:
```python
    launchers = [base.__self__.replace_delayed(delayed) if siblings else base for _ in range(8)]
    box["sibling"] = box["k"].__self__.replace_delayed(delayed)
    k2 = k1.__self__.replace_delayed(delayed)
```

- [ ] **Step 5: Edit `tests/test_grid.py` and `tests/test_return_compiled.py`**

`tests/test_grid.py`:
- Line 16 becomes `from intj import Argument, Constexpr, NEVER, TorchAccessMode, make_launcher`.
- `test_grid_arg_num_zero_skips_launch_and_argument_decode` (80-96). Replace the `fixed` part with:
```python
    three = make_launcher(write_programs, grid_arg_num=3, no_gpu=True)
    three.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(three).parameters) == (
        "device",
        "stream",
        "grid_x",
        "grid_y",
        "grid_z",
        "out",
        "X",
        "Y",
    )
    assert three(0, 0, 1, 0, 3, object(), object(), object()) is None
```
- `test_grid_py_receives_baked_and_bound_values` (188-212) is replaced by:
```python
def test_grid_py_receives_baked_values():
    seen = []

    def grid(meta):
        seen.append(dict(meta))
        return (0,)

    launch = make_launcher(
        write_programs,
        grid_py=grid,
        no_gpu=True,
        extra_annotation={"X": Constexpr(value=3)},
    )
    launch.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(launch).parameters) == ("device", "stream", "out", "Y")
    assert launch(0, 0, 0, 2) is None
    assert seen == [{"out": 0, "X": 3, "Y": 2}]
```
- `test_grid_cpp_fixed_device_reuses_baked_value_and_prepends_extra` (310-333) is replaced by:
```python
def test_grid_cpp_reuses_baked_value_and_prepends_extra():
    def grid(X: int, Y: int, *, cap: int):
        return (X + Y - cap,)

    launch = make_launcher(
        write_programs,
        grid_cpp=grid,
        no_gpu=True,
        extra_annotation={
            "out": Argument(type=tl.pointer_type(tl.int32), specialize=NEVER),
            "X": Constexpr(value=3),
        },
    )
    launch.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(launch).parameters) == (
        "device",
        "stream",
        "cap",
        "out",
        "Y",
    )
    assert launch(0, 0, 7, 0, 4) is None  # 3 + 4 - 7 = 0
    with pytest.raises(ValueError, match="grid dimensions"):
        launch(0, 0, 8, 0, 4)
    assert launch(0, 0, 6, 0, 4) is None
```
- `test_cuda_grid_modes_compile_without_cuda_gpu`: delete `device_symbol=backend.device_symbol,` (388).

`tests/test_return_compiled.py`:
- Line 17 becomes `from intj import KernelCache, compiler, make_launcher`. Task 4 then drops `KernelCache`.
- Delete `test_bound_no_map_keeps_kernel_alive_until_bound_handle_is_released` (103-136) and `test_bound_no_map_compiled_reference_is_gc_traversed` (473-514).
- `test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters` (405-470). Delete the `fixed_device` parametrize (406) and parameter. The setup becomes:
```python
    x = torch.zeros(1, device="cuda", dtype=torch.int32)
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    native = make_launcher(gc_resize_store, kernel_cache=cache, return_compiled=True)
    owner = native.__self__

    def launch(value):
        return native(device, stream, (0,), x, value)
```
  Everything from `owners = []` on is unchanged.

- [ ] **Step 6: Edit `tests/test_annotation.py`, `tests/test_runtime.py` and `tests/test_invariant_host.py`**

`tests/test_annotation.py`:
- `test_annotation_constructor_errors` (79-108): delete the two `bind_value` cases (83-92).
- `test_tensor_annotation_rejects_non_tensor_declarations` (326-346): delete the `intj.Argument(bind_value=intj.BindValue.TENSOR)` entry and its `"bound"` id.
- `test_annotations_reject_invalid_inputs` (444-548): delete the four `"pointer type"` cases with `bind_value` (474-516) and the last `"dead ptr_range"` case with `bind_value` (529-540).
- Delete `test_bound_values_still_refuse_auto_specialization` (701-707).
- `test_layout_key_fields_are_grouped_by_descending_alignment` (930-954):
```python
@pytest.mark.parametrize(
    "widths,expected_offsets,device_offset,nwords",
    [
        ((8, 4, 2, 1), (0, 8, 12, 14), 15, 2),
        ((1, 8, 1, 4, 2), (14, 0, 15, 8, 12), 16, 3),
        ((2, 2, 1), (0, 2, 4), 5, 1),
        ((), (), 0, 1),
    ],
)
def test_layout_key_fields_are_grouped_by_descending_alignment(
    widths, expected_offsets, device_offset, nwords
):
    from intj.annotation import CacheKeyField
    from intj.specialization import _layout_fields

    layout = _layout_fields(
        tuple(
            (index, CacheKeyField("payload", width))
            for index, width in enumerate(widths)
        )
    )
    assert tuple(field.offset for _, field in layout.fields) == expected_offsets
    assert layout.device_offset == device_offset
    assert layout.nwords == nwords
```
- `test_layout_canonical_key_fields_cover_dynamic_and_fixed_parameters` (957-999):
  - Drop `DeviceBinding` from the import.
  - Remove `bound, ` from the kernel signature string and the `"bound": ...` annotation.
  - Call `key_layout(call_layout(resolved))`.
  - Delete the seventh `()` from the expected `fields` list.
  - The call indexes become `(0, 1, 2, 3, 4, 5, None)`.
  - `(device_offset, nwords) == (16, 3)` is unchanged.

`tests/test_runtime.py`:
- Line 42 becomes `from intj.annotation import CanonicalAnnotation, ResolvedParam`.
- `_AUTO` (229-231) becomes `CanonicalAnnotation("argument", None, "auto", "auto", "auto", (), False, ())`.
- In `_LAYOUT` (234-246), delete `DeviceBinding.NOT_FIXED,` so it reads `key_layout(call_layout((...)))`.
- In `_key` (316-355), delete `device_binding=DeviceBinding.NOT_FIXED,` and `device_symbol="",`.

`tests/test_invariant_host.py`:
- `random_cases` (506) becomes `if a.baked_value:`.
- `test_host_invariant_catches_overlapping_key_fields` (525-527) becomes:
```python
    def overlapping(fields):
        # every descriptor on the first one's byte: the last write wins
        placed = original(fields)
```

- [ ] **Step 7: Run the edited layout tests, expect them to fail**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_annotation.py::test_layout_key_fields_are_grouped_by_descending_alignment tests/test_runtime.py -q
```
Expected:
- `TypeError: _layout_fields() missing 1 required positional argument: 'device_binding'`.
- `tests/test_runtime.py` fails to collect with `TypeError: CanonicalAnnotation.__init__() missing 1 required positional argument: 'baked_value'`.

- [ ] **Step 8: Remove binding from `intj/annotation.py`**

- Delete `import enum` (6), `class BindValue` (152-162) and `class DeviceBinding` (287-292).
- In `Argument`, delete the `bind_value` docstring entry (190-191) and the field (207). The Raises section becomes:
```python
    Raises:
        TypeError: `specialize` has the wrong type, `ptr_range` is not a bool,
            or `value` is unhashable.
        ValueError: `type` is an empty sequence.
```
  Delete the two `bind_value` checks in `__post_init__` (220-225).
- In `CanonicalAnnotation`, delete `bind_value: str | None` (313).
- In `_merge_annotations`:
  - Delete `bind_value = None` (638) in the constexpr branch.
  - Delete the `bind_value = _merge_field(...)`, `if bind_value is UNSET` and value/bind_value conflict block (646-657).
  - Delete `or bind_value is not None` from the tensor-only refusal (683) and from the `ptr_range` refusal (747).
  - Delete the `BindValue.POINTER` and `BindValue.TENSOR` refusals (778-798).
  - Delete the whole `if baked is not UNSET or bind_value is not None:` block (799-808). It is dead without binding: a baked argument already has exactly one type, set at 700-720.
  - Delete the `elif bind_value is not None:` block (821-830).
  - Delete the `bind_value.value if ... else None,` argument (839).
  - The tensor-only message becomes:
```python
            raise ValueError(
                f"intj: parameter {name!r} is annotated as a tensor; it cannot also "
                "be a constexpr, a non-pointer type or baked"
            )
```

- [ ] **Step 9: Remove binding from `intj/options.py`, `intj/__init__.py` and `intj/launcher.py`**

- `intj/options.py`: delete `bind_device` and `bind_args` from both classes. The snapshot loop becomes `for name in ("options", "extra_annotation"):`.
- `intj/__init__.py`: delete `BindValue,` from the import and from `__all__`. The docstring entry becomes `Exactly, Fact, EqualTo, Aligned, PointerRange: per-argument annotations.`
- `intj/launcher.py`:
  - Delete lines 135-219: the four binding edits and their `_` twins.
  - In `_build_body`, change `address = module._init(self, _Interner(), *grid_py, *b.args)` to `address = module._init(self, _Interner(), *grid_py)`.
  - In the `make_launcher` docstring:
    - Line 441 becomes `Argument and Constexpr values are omitted.`.
    - Delete the `bind_device:` and `bind_args:` entries (454-457).
    - The `extra_annotation:` entry becomes `Parameter name -> annotation or shorthand: fixes types or specialization facts, or bakes values.`.
    - The Returns list becomes `(`replace_delayed`, `chain_delayed`, `resolve_delayed`, each with an in-place `_` twin, and `check`)`.

- [ ] **Step 10: Remove binding from `intj/specialization.py`, `intj/plan.py`, `intj/grid.py` and `intj/compiler.py`**

`intj/specialization.py`:
- Drop `DeviceBinding` from the import.
- In `_cache_key_fields`, delete `or annotation.bind_value is not None` (41).
- In `call_layout`, delete `and annotation.bind_value is None` (141).
- In `_Placement` and `KeyLayout`, the field becomes `device_offset: int`, documented as `The byte offset of the device slot.`.
- `_layout_fields`:
```python
def _layout_fields(fields: tuple[tuple[int, CacheKeyField], ...]) -> _Placement:
    """Places `fields` in the key, widest first, then the device slot."""
    ordered = sorted(enumerate(fields), key=lambda item: -item[1][1].width)
    offsets: dict[int, int] = {}
    offset = 0
    for source_index, (_, field) in ordered:
        offsets[source_index] = offset
        offset += field.width
    device_offset = offset
    offset += 1
    placed = ...  # unchanged
    return _Placement(placed, device_offset, (offset + 7) // 8)
```
- `key_layout`: delete the `device_binding: DeviceBinding,` parameter and call `_layout_fields(fields)`.
- `compiler_input`: delete the docstring clause `bound parameters count as None and` and the `if annotation.bind_value is not None:` branch (357-360), so the chain starts at `if param.call_index is None:`.
- `_lists_attrs`: `if annotation.triton_typed:`.

`intj/plan.py`:
- Imports: drop `DeviceBinding` and `from .scalar_types import triton_name`.
- `BuildPlan`: delete `device_binding` and `args`. The `params` comment becomes `# merged, dynamic ones marked`.
- `Grid.hidden` doc: `grid_py`'s fixed values: the baked parameters', in signature order.
- `_grid` (386-397). Its docstring becomes `"""Returns the launcher's grid, `grid_cpp` compiled."""` and its first branch becomes:
```python
    if option.grid_py is not None:
        baked = tuple(p.baked for p in resolved if p.annotation.baked_value)
        return Grid("py", fn=option.grid_py, hidden=baked)
```
- `build_plan`. Before (377e2fb, 146-176):
```python
    # unbound: binding below changes no parameter's place in the call
    numbered = call_layout(resolved)
    ...
    _warn_unverifiable(option, resolved, kernel, global_values)
    params, device_binding, args, hidden = _bind(option, resolved)
    if grid.mode == "py":
        grid = dataclasses.replace(grid, hidden=hidden)
    layout = key_layout(call_layout(params), device_binding, ..., dynamic)
    ...
    doc = _launch_doc(
        layout.params, device_binding is DeviceBinding.FIXED, grid, dynamic
    )
```
  After (whatever Task 2 left between these lines stays):
```python
    numbered = call_layout(resolved)
    ...
    _warn_unverifiable(kernel, global_values)
    layout = key_layout(numbered, dynamic=dynamic)
    ...
    doc = _launch_doc(layout.params, grid, dynamic)
```
  In `return BuildPlan(...)`, `params=params` becomes `params=resolved`, and `device_binding=device_binding,` and `args=args,` are deleted.
  In the docstring, delete `bound values;` from the order, change the TypeError entry to `TypeError: A malformed option.`, and delete the `RuntimeWarning:` entry.
- `_warn_unverifiable`:
```python
def _warn_unverifiable(
    kernel: JitFunction,
    global_values: tuple[tuple[str, str, tuple[object, ...]], ...],
) -> None:
    classes = sorted(
        {".".join(c[1:]) for _, _, v in global_values for c in _class_globals(v)}
    )
    if classes:
        _warn(...)  # unchanged ClassGlobalWarning
```
- Delete `_bind` (444-514).
- `_launch_doc`: delete the `fixed_device: bool,` parameter. The control loop becomes `for name in ["device", "stream"] + grid_names:`.

`intj/grid.py`: delete the `elif param.annotation.bind_value is not None:` refusal (205-206).

`intj/compiler.py:366`: the comment becomes `# seen is per launcher.`.

- [ ] **Step 11: Remove binding from `intj/backend.py`, `intj/render/key.py`, `intj/render/module.py` and `intj/render/context.py`**

`intj/backend.py`: delete the `device_symbol` annotation and doc comment (26-27) and the three `device_symbol = ...` lines (49, 71, 91).

`intj/render/key.py`:
- Import `CanonicalAnnotation` only.
- Delete `device_binding: DeviceBinding` and `device_symbol: str`.
- The field becomes `device_offset: int  # the device byte's offset in the key`.

`intj/render/module.py`: delete `device_binding=b.device_binding,` and `device_symbol=backend.device_symbol,`.

`intj/render/context.py`:
- Import `from ..annotation import CacheKeyField, CanonicalAnnotation`.
- `ParamView`:
  - Delete `bound_range_check`, `bound_checks`, `bound_slot` and `init_arg`.
  - The `decoder` comment reads `"baked", "constexpr_memo", "constexpr", "tensor", "pointer" (declared one pointer type: ...), "typed_float", "typed_int" or "argument"`.
- `RenderContext`:
  - Delete `device_symbol`, `bound_params`, `fixed_device`, `lead_args`, `stream_arg`, `init_extra`, `nbound` and `key_words`.
  - `device_write: KeyWrite`.
  - The field becomes `grid_py_offset: int  # _init's arguments before the kernel's: grid_py and its fixed values`.
- `from_key`:
  - Delete `fixed_device = ...` (269), `lead_args = ...` (285), `init_extra = ...` (287) and `bound = [...]` (296). Delete the keyless assertion and its comment (329-330) if Task 2 left them.
  - In `_param_view(...)`, drop `bound_slot=` and `init_extra=`.
  - In `cls(...)`, delete `device_symbol=`, `bound_params=`, `fixed_device=`, `lead_args=`, `stream_arg=`, `init_extra=`, `nbound=` and `key_words=`, and change the rest to:
```python
            ncontrols=2 + grid_count,
            grid_py_offset=grid_py_offset,
            launch_signature=_launch_signature(key, grid_mode),
            controls_doc=_controls_doc(grid_mode),
            guarded=key.grid_py_mode,
            device_write=KeyWrite.into_part(key.device_offset)
            if auto_decode
            else KeyWrite.into_word(key.device_offset, 1),
```
- `_needs_generic_decode`: delete `or a.bind_value is not None`.
- `_auto_parts`: `parts.add(key.device_offset // 4)` without the `if`.
- `_launch_signature(key, grid_mode)` and `_controls_doc(grid_mode)`: drop the `fixed_device` parameter and write `"device", "stream"` unconditionally:
```python
    return ", ".join(["device", "stream", *grid])
```
- `_param_view`: delete the `bound_slot` and `init_extra` keyword parameters, `and a.bind_value is None` in `typed`, and the `bound_range_check=`, `bound_checks=`, `bound_slot=` and `init_arg=` arguments.
- `_decoder`: delete the `bind_value` branch.
- `_checks`: `if not verify or a.baked_value:`.
- Delete `_bound_checks`.

- [ ] **Step 12: Remove binding from `intj/render/entry.c.jinja`**

Deletions:
- `#define INTJ_NBOUND {{ nbound }}` (35).
- `{% if fixed_device %}typedef ... intj_device_get_t ...{% endif %}` (104-106).
- The `device_get` state field (114-115).
- The `bound_type` and `bound_aligned_16` branches of `check_expr` (225-226).
- `{% if bound_params %} ... "requires a bound launcher" ... {% endif %}` in `intj_pack` (356-361).
- The `{% if p.decoder == 'bound_pointer' %}` and `{% elif p.decoder == 'bound_tensor' %}` decoders (392-398). The next branch becomes `{% if p.decoder == 'constexpr_memo' %}`.
- The traverse loop `for (int i = 0; i < INTJ_NBOUND; i++) Py_VISIT(bound->owners[i]);` (1286-1287).
- The release loop `for (int i = 0; i < INTJ_NBOUND; i++) { Py_CLEAR(bound->owners[i]); #if ... delete ... #endif }` (1300-1306).
- In `_init`: the `{% if fixed_device %}` ordinal check (1373-1380), the `{% if fixed_device %}` `device_get` call (1407-1414) and the whole `{% for p in bound_params %}` loop (1423-1451).
- In the module exec: `{% if fixed_device %} st->device_get = ... {% endif %}` (1786-1790).

Edits, before → after:
- Line 37: `#define INTJ_NWORDS {{ key_words }}` → `#define INTJ_NWORDS {{ nwords }}`. The value is equal: every key now has the device byte.
- Line 530:
```
{% if device_write is none %}  (void)device;
{% elif auto_decode %}  key_part_{{ device_write.word }} |=
```
→
```
{% if auto_decode %}  key_part_{{ device_write.word }} |=
```
- `intj_walk` (689-693):
```
{% if nwords %}
  {{ rec_type(l) }} *s0 = intj_cache_lookup(INTJ_BOUND_CACHE_OF(bound), key);
{% else %}
  intj_final *s0 = (intj_final *)bound->fixed_kernel;
{% endif %}
```
→ the lookup line alone, in whatever form Task 2 left it.
- `intj_fill` (907-927):
```
{% if nwords %}
  intj_cache *cache = INTJ_BOUND_CACHE_OF(bound);
{% endif %}
  INTJ_WRLOCK(&bound->lock);
{% if not nwords %}
  /* keyless: the launcher's one record, on the heap */
  ... (912-926)
{% elif nlevels == 1 %}
  intj_final *stored = intj_cache_lookup(cache, key);
```
→
```
  intj_cache *cache = INTJ_BOUND_CACHE_OF(bound);
  INTJ_WRLOCK(&bound->lock);
  intj_final *stored = intj_cache_lookup(cache, key);
```
  If Task 2 kept a `{% if %}` here, only the keyless branch goes.
- `intj_parse_call` (1081, 1092, 1095-1096). Delete the `{% if not fixed_device %}` / `{% endif %}` pair around the device parse and keep its body. `args[{{ stream_arg }}]` becomes `args[1]` (twice).
- `intj_bound_entry`:
  - `int64_t device{{ ' = bound->device_ordinal' if fixed_device }};` → `int64_t device;`.
  - `args + {{ lead_args }},` / `nargs - {{ lead_args }}` → `args + 2,` / `nargs - 2`.
- `intj_release` (1307-1319):
```
{% if nwords %}
  if (bound->cache_ready) { ... }
{% elif fixed_device %}
  intj_final *kernel = (intj_final *)bound->fixed_kernel;
  ...
{% endif %}
```
→ the `if (bound->cache_ready) { ... }` block alone.
- `_init`'s comment, argument check and cache init (1330, 1339-1341, 1416-1422):
```
/* _init(launcher, interner, [grid_py, fixed values], [device], *bound)
...
  if (nargs != 2 + {{ init_extra }} + INTJ_NBOUND) {
    PyErr_Format(PyExc_TypeError, "intj: _init takes %d arguments, got %zd",
                 2 + {{ init_extra }} + INTJ_NBOUND, nargs);
```
→
```
/* _init(launcher, interner, [grid_py, fixed values])
...
  if (nargs != 2 + {{ grid_py_offset }}) {
    PyErr_Format(PyExc_TypeError, "intj: _init takes %d arguments, got %zd",
                 2 + {{ grid_py_offset }}, nargs);
```
  The `{% if nwords %}` / `{% endif %}` pair around `intj_cache_init` goes, and its body stays.
- Line 1468: `"intj: C++ exception while binding arguments"` → `"intj: C++ exception while initializing a launcher"`.
- `intj_spec_key` (1519): `{{ '(uint32_t)bound->device_ordinal' if fixed_device else '(uint32_t)device' }}` → `(uint32_t)device`. Make the same change at 1547 and delete the `{% if nwords %}` guard at 1535-1540 if Task 2 left `intj_key_chain`.

- [ ] **Step 13: Remove binding from `intj/runtime/intj_runtime.h` and `intj/runtime/intj_launcher_base.c`**

`intj_runtime.h`:
- Delete `#ifndef INTJ_NBOUND` / `#define INTJ_NBOUND 0` / `#endif` (843-845) and `#define INTJ_BOUND_SLOTS ...` (849).
- The state block and its assert become:
```c
struct intj_launcher_state {
  void *st; /* the module's intj_state */
  int32_t cache_ready;
  uint64_t cache[3]; /* opaque intj_cache storage, only ever accessed as one */
  /* Cold. */
  /* callable(value) -> id or None: this launcher's intern table */
  PyObject *intern;
  intj_rwlock lock; /* guards this launcher's cache, memos and intern writes */
  PyObject *grid_py;
  PyObject *grid_hidden;
  intj_memo memo[INTJ_MEMO_SLOTS];
  intj_objtab objtab;
  intj_refs refs; /* what the cache and objtab own, for GC */
};
...
static_assert(offsetof(struct intj_launcher_state, cache) +
                      sizeof(((struct intj_launcher_state *)0)->cache) <=
                  64,
              "intj: hot fields share the block's first 64 bytes (a span, "
              "not an aligned line)");
```
- Delete `intj_bind_tensor` (1220-1242), `intj_decode_bound_tensor` (1244-1266), and `intj_decode_pointer` with its comment (1268-1294).
- Keep `intj_str_data_ptr`: the interpreter reader still uses it (373).

`intj_launcher_base.c`:
- Delete `intj_host_device_get` (440-443).
- The comment above `INTJ_EXPORT` (426-428) becomes:
```c
/* The host backend's driver (intj.backend.HostBackend), for `no_gpu=True`: a
 * module dlsyms these from this library as it would hipModuleLaunchKernel from
 * libamdhip64.  Every launch succeeds and does nothing. */
```

Run `clang-format -i intj/runtime/intj_runtime.h intj/runtime/intj_launcher_base.c`.

- [ ] **Step 14: Run the host-only tests, expect them to pass**

```bash
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -m 'not gpu' -q \
  tests/test_annotation.py tests/test_delayed.py tests/test_grid.py \
  tests/test_invariant_host.py tests/test_launcher_object.py tests/test_runtime.py
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -q tests/test_launcher.py -k \
  "retry_and_reentrant or launchers_are_fastcall or signature_control_names or hot_fastcall or template_backend_branches or repeated_key_uses_last or checked_failures_precede or benchmark_matrix_runs_without_gpu or spec_key_layout or launchers_share or baked_constexpr_removes or baked_argument_removes"
```
Expected: all pass, including `test_host_invariant_catches_overlapping_key_fields`. That test is the mutation proof for the changed `_layout_fields`: it patches `_layout_fields` to overlap descriptors, and passing means the invariant check catches the broken layout.

- [ ] **Step 15: Edit the benchmarks**

`benchmarks/bench_launch.py`:
- Drop `BindValue,` from the import.
- The `main` docstring's last sentence becomes `Each row reports ns/call, its difference from the `auto map` row, and the build time. With `no_gpu`, tensors live on the CPU and launches skip the driver.`.
- The header print becomes `f"{'path':>19} {'ns/call':>10} {'Δ ns':>10} {'Δ %':>9} {'build ms':>10}"`.
- `row` becomes:
```python
    def row(label, annotation=None, *, verify=False, baked_n=False, baked_block=False):
        """Builds and times one `noop` launcher; prints and returns ns/call."""
        start = time.perf_counter_ns()
        launcher = make_launcher(
            noop,
            extra_annotation=annotation,
            no_gpu=no_gpu,
            verify_annotation=verify,
        )
        module_of(launcher)  # the build, which make_launcher leaves to the first call
        build_ms = (time.perf_counter_ns() - start) / 1e6
        call_args = args
        if baked_n:
            call_args = call_args[:3] + call_args[4:]
        if baked_block:
            call_args = call_args[:-1]
        elapsed = bench(launcher, (ordinal, stream, (1,)) + call_args, iters, batches, sync)
        baseline = elapsed if label == "auto map" else auto_ns
        delta = elapsed - baseline
        print(
            f"{label:>19} {elapsed:10.1f} {delta:+10.1f} "
            f"{delta / baseline * 100:+9.1f} {build_ms:10.2f}"
        )
        return elapsed
```
- Delete the `bound tensor`, `bound pointer`, `fixed device map` and `fixed device no-map` rows (320-342).

`benchmarks/bench_ffi_compare.py`:
- `sweep`. The docstring's second sentence becomes `Each count gets an FFI packed no-op, typed no-op and empty-kernel launch, and static-compile and runtime-shim INTJ launchers keyed by the device alone.`. The INTJ case becomes:
```python
                launch = make_launcher(
                    kernel, extra_annotation=annotation, torch_access_mode=mode
                )
                assert launch.__self__.spec_key(0, *args) == (bytes(8), count)
                cases.append(
                    (count, f"INTJ {mode.value} kernel", launch, (device, stream, (1,), *args))
                )
```
  The print's tail becomes `"(host-only, no timed sync); INTJ keyed by the device alone"`.
- `main`:
  - The docstring becomes `... then compares 3-tensor and mixed tensor/int/float calls. Batches alternate the case order.`.
  - Delete `intj_bound` and `intj_mixed_bound`, the `"INTJ fixed-device kernel"` and `"INTJ fixed mixed kernel"` cases, and the `intj_mixed_bound` entry of the output-check loop.
  - The key and second-output checks become:
```python
    spec_key = intj_mixed.__self__.spec_key
    assert spec_key(0, *mixed_args) == spec_key(0, *other_args) == (bytes(8), 5)
    ...
        intj_mixed(device, stream, grid, *other_args)
        torch.cuda.synchronize()
        assert tensors[2][1].item() == 8.0
```

`benchmarks/bench_hip_module_launch.py` (107-122): `bound` becomes `launch = make_launcher(empty_kernel)`, `override_compile(launch, compiled_function)`, and the case is `("INTJ same function", launch, (device, stream, (1,), *tensors, 128, 128))`.

`benchmarks/bench_intj_ffi_paths.py` (90-111): `launch = make_launcher(callback_kernel, no_gpu=True)`. Every call gains the device: `launch(0, 0, 1, *tensors, -(i + 1))`, `launch(0, 0, 1, *tensors, i)`, and `time_calls(launch, iters, batches, (0, 0, 1, *tensors, 1))`.

- [ ] **Step 16: Update the docs**

`docs/Usage.md`:
1. `make_launcher` signature block: delete the `bind_device=None,` and `bind_args=None,` lines.
2. Line 32-33: `then the kernel's public parameters\n(bound ones omitted). The grid option` → `then the kernel's public parameters. The grid option`. Delete the `launcher(stream, grid, ...)  # bind_device=<ordinal>: no device` line (39).
3. Launcher members block: delete the four `k.bind_args`, `k.bind_device_args`, `k.unbind_args` and `k.unbind_device_args` lines. The paragraph after it becomes:
   > The methods returning a new launcher return it unbuilt. They raise `TypeError` only for a `replace_delayed` or `chain_delayed` argument that is not callable; the new launcher's `check()` or first call validates the rest. Each has an in-place twin with a leading underscore (`_replace_delayed()`, ...) that edits this launcher instead and raises `RuntimeError` once it is built, except `_resolve_delayed()`, which then does nothing: a built launcher has no `delayed` left. Call `make_launcher` once, outside any hot loop.
4. "Device and stream": delete the paragraph starting ``bind_device=<ordinal>`, or `bind_device_args(ordinal)`` (82-83).
5. "Argument passing": delete the `- bound: ...` bullet (145-148).
6. "Delayed options": the sentence becomes:
   > It may return any keyword but `jit_func` and `delayed`, `dynamic_options` and the grid options included. Each one it returns replaces the explicit one whole (a returned `options` dict is not merged into the decorator's), entering module identity the same way.
7. "`extra_annotation`": `Parameter name -> annotation or shorthand: fixes types or specialization facts, or bakes values. See [Argument annotations](#argument-annotations).`
8. "`verify_annotation`" becomes:
   > With `verify_annotation=True`, intj checks declared types, ranges, and assumed facts before a cold or hot lookup. With verification off, declarations are promises, but call shape, value categories, null handling, and address width remain checked. A false promise can select the wrong cached binary. `PointerRange(32)` means the entire underlying storage is at most 2**31 - 1 bytes, not just a tensor view.
9. "Grid functions": `Positional parameters read the same-name kernel values (not bound ones);` → `Positional parameters read the same-name kernel values;`.
10. "`Argument` and `Constexpr`" table: delete the `bind_value` row.
11. "Types" table, `torch.Tensor` row: `conflicts with a constexpr, a scalar or `None` type, a baked value or a binding` → `conflicts with a constexpr, a scalar or `None` type, or a baked value`.
12. "Pointer range": `(a non-pointer, `NEVER`, `do_not_specialize`, a baked or bound value)` → `(a non-pointer, `NEVER`, `do_not_specialize`, a baked value)`.
13. Delete the whole "### Bound values" section (598-635).
14. "How a launch works":
    - Step 2 starts `Decode each public argument, checking annotations if requested, ...`.
    - Step 3 becomes `Hash and look up the key in the launcher's own cache.`.
15. "Correctness":
    - `constexpr payloads, and the device ordinal unless it is fixed.` → `constexpr payloads, and the device ordinal.`.
    - `Baked values, bound values, and fixed facts contribute no runtime field.` → `Baked values and fixed facts contribute no runtime field.`.
    - Delete `A fixed-device launcher with no fields has an empty key (step 3 above).`.
16. "Launch benchmark": the last two sentences before "These are measurements" become:
    > ... baseline, and the build time (factory construction plus the first build) in milliseconds. The matrix covers tensor annotations, the generic decode path, reduced keys, checked and unchecked facts, and baked values.

`CONCETPS.md`:
- `spec key` row: delete ` unless the launcher is bound to a device`.
- `call layout` row: `(`call_index`, None when baked or passed with the dynamic values)`. This replaces whatever list Task 2 left.

`TODO.md:101`: `guidance to bake or `bind_args` arguments to stay` → `guidance to bake arguments to stay`.

No edits to `README.md`, `AGENTS.md`, `MIGRATION_GAP.md`, `ci/AGENTS.md` or `benchmarks/AGENTS.md`: none of them mentions binding. `docs/benchmark-2026-09-25-last-key.md` and `benchmarks/journals/` are dated records and stay as they are.

- [ ] **Step 17: Grep for leftovers**

`git grep` searches tracked files only, so the untracked `ci/out/` is skipped.
```bash
git grep -n -i -E 'bind_value|bind_device|bind_args|BindValue|DeviceBinding|device_binding|fixed.device|bound_params|bound_slot|bound_checks|bound_range_check|bound_(pointer|tensor)|init_arg|init_extra|INTJ_NBOUND|INTJ_BOUND_SLOTS|bound->device_ordinal|fixed_kernel|device_symbol|device_get|intj_bind_tensor|intj_decode_bound_tensor|intj_decode_pointer\(|pointer_bits|bound->owners|bound->tensors|keyless|no.map|unbind|_BoundPointer|binding arguments|\[device\], \*bound' \
  -- intj tests benchmarks ci docs/Usage.md README.md AGENTS.md MIGRATION_GAP.md TODO.md CONCETPS.md ':!benchmarks/journals' ':!tests/render_expect'
git grep -n -i -E '\bbinding|\bbound (value|tensor|pointer|parameter|argument|ones|to a device)|baked, bound|or bound' \
  -- docs/Usage.md CONCETPS.md README.md MIGRATION_GAP.md TODO.md AGENTS.md ci/AGENTS.md benchmarks/AGENTS.md
```
Expected: both print nothing.

- [ ] **Step 18: Types, CI and the verification gate**

1. `pyright --pythonpath $V/bin/python` → `0 errors`.
2. Run the verification gate (Global Constraints) with `DUMP=task-3`. Gate step 4 compares against a normalized copy of `task-2`, built with this script. Save it outside the repo as `$DUMPS/normalize_task3.py`:
```python
"""Copies a Task 2 render dump with Task 3's dead binding lines removed and ids mapped."""

import re
import shutil
import sys
from pathlib import Path

DROP = (
    "#define INTJ_NBOUND 0\n",
    "  for (int i = 0; i < INTJ_NBOUND; i++)\n    Py_VISIT(bound->owners[i]);\n",
    "  for (int i = 0; i < INTJ_NBOUND; i++) {\n"
    "    Py_CLEAR(bound->owners[i]);\n"
    "#if defined(INTJ_TORCH_ACCESS_STATIC_COMPILE)\n"
    "    delete (at::Tensor *)bound->tensors[i];\n"
    "    bound->tensors[i] = NULL;\n"
    "#endif\n"
    "  }\n",
)
SUB = (
    (" + INTJ_NBOUND", ""),
    ("[grid_py, fixed values], [device], *bound)", "[grid_py, fixed values])"),
    ("C++ exception while binding arguments", "C++ exception while initializing a launcher"),
)
T = r"tests_test_launcher\.py_test_"
RENAME = (
    (rf"^({T}spec_key_is_never_coarser_than_triton_[a-z_]+)-dynamic_device_(__)", r"\1_\2"),
    (rf"^({T}repeated_key_uses_last_lookup_before_hash)_False_(__)", r"\1\2"),
    (rf"^({T}checked_failures_precede_cold_and_hot_lookup_.+)-False_(__)", r"\1_\2"),
    (rf"^({T}runtime_compiler_input_invariant_.+)-module-(host|gpu)_(__)", r"\1-\2_\3"),
    (rf"^({T}runtime_pointer_compiler_input_invariant_[a-z]+)-module_(__)", r"\1_\2"),
    (
        r"^(tests_test_return_compiled\.py_test_cache_traversal_survives_no_memory"
        r"_and_a_visitor_that_reenters)_module-([a-z]+_)(__)",
        r"\1_\2\3",
    ),
)

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
for path in src.iterdir():
    text = path.read_text()
    for block in DROP:
        text = text.replace(block, "")
    for old, new in SUB:
        text = text.replace(old, new)
    name = path.name
    for pattern, repl in RENAME:
        name = re.sub(pattern, repl, name)
    (dst / name).write_text(text)
```
```bash
$V/bin/python $DUMPS/normalize_task3.py $DUMPS/task-2 $DUMPS/task-2-for-3
$V/bin/python tests/render_dump.py $DUMPS/task-2-for-3 $DUMPS/task-3
```
The script was checked on a real rendered module: it removes exactly the dead lines and renames ids as the new tests name them.

Expected render result, against `task-2-for-3`:
- `same`: every other file. That covers every surviving test kernel, including the kept variants of the reparametrized tests mapped above.
- `changed`, and only these five files. Each launcher now keys the device instead of being bound or fixed:
  - `tests_test_delayed.py_test_each_launcher_resolves_its_own_delayed__store__0.c` and `__1.c`: the children were a bound and a fixed-device launcher; now both are plain.
  - `tests_test_launcher_object.py_test_decoration_snapshots_mutable_arguments__store__0.c`: was bound.
  - `tests_test_launcher_object.py_test_in_place_edit_racing_the_first_call__store__0.c`: was bound.
  - `tests_test_grid.py_test_grid_arg_num_zero_skips_launch_and_argument_decode__write_programs__1.c`: was fixed-device.
- `only-old`: everything else that differs. That is the files of the tests deleted in Steps 1, 3, 5 and 6, and of the tests renamed in Steps 2, 3 and 5. It also covers the dropped variants: `-bind_device`, `[True]`, `-True`, `-handle-map-`, `bound-`, and the eight old `_EDITS` ids of `test_in_place_edits_refused_once_built_allowed_after_check`. Finally, it covers `tests_test_launcher.py_test_decoration_needs_no_gpu__scale__1.c`.
- `only-new`, and only from these tests:
  - `test_retry_and_reentrant_miss`
  - `test_first_compile_refuses_a_device_that_is_not_current`
  - `test_launchers_are_fastcall_builtins`
  - `test_signature_control_names_avoid_kernel_names[*]`
  - `test_hot_fastcall_creates_no_python_frame`
  - `test_launchers_share_a_launcher_type_with_private_state`
  - `test_grid_py_receives_baked_values` and `test_grid_cpp_reuses_baked_value_and_prepends_extra`
  - The four new ids of `test_in_place_edits_refused_once_built_allowed_after_check`.

  These are renamed tests. The comparer exits 1 because of them, which is expected here. `test_template_backend_branches_compile` and `test_device_only_key_compiler_input_invariant` dump nothing: the first calls `build()` directly, and the second replaces `_LOADED`.

- [ ] **Step 19: Commit**

```bash
git add -A intj tests benchmarks docs/Usage.md CONCETPS.md TODO.md
git commit -m "refactor!: drop argument and device binding

Remove BindValue, Argument(bind_value=), make_launcher's bind_device and
bind_args keywords, the launcher's bind/unbind methods and their in-place
twins, and the keyless fixed-device path. Every launcher now takes the
device per call and keys it. Surviving kernels lose only the dead binding
lines of their rendered C.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


### Task 4: Drop the TSL/ABSL kernel caches

> **Notes (Task 4)**
> 1. The rendered C cannot stay byte-identical. `entry.c.jinja:88/92` wraps the slot-layout `static_assert` in `#ifdef INTJ_CACHE_INTJ` / `#endif`. With one table left, the `-DINTJ_CACHE_INTJ` flag and the guard both go. Every surviving module then renders **deletions-only**: exactly those two lines disappear. Keeping the render identical would mean passing a meaningless `-DINTJ_CACHE_INTJ` to every build forever. This plan removes both; gate step 4 accepts `deletions-only`.
> 2. The spec deletes `tests/test_kernel_cache.py`, but its `INTJ` cases are the only tests of three kept behaviours: the `block_dim 0` refusal (`entry.c.jinja:830`), records surviving a rehash, and the one-word map instantiation. The file is also the only thing that builds `tests/bench_kernel_cache.cpp`. This plan deletes the file as the spec says, moves those three tests (INTJ only) into `tests/test_launcher.py`, and makes the bench a hand build whose command is in its header.

**Files:**
- Delete: `intj/render/deps.py`
- Delete: `intj/kernel_cache.py`
- Delete: `tests/test_kernel_cache.py`
- Modify: `intj/__init__.py`. Delete the `KernelCache` export: docstring line 6, `from .kernel_cache import KernelCache` (36), `"KernelCache",` in `__all__` (60).
- Modify: `intj/options.py`. Delete `from .kernel_cache import KernelCache` (9), the `MakeLauncherOption.kernel_cache` field (37) and `MakeLauncherKwargs.kernel_cache` (71). `OPTION_FIELDS` is derived, so `make_launcher(kernel_cache=...)` and a `delayed` returning it now get the existing "unexpected keyword argument" `TypeError`.
- Modify: `intj/launcher.py:470`. Delete the `kernel_cache:` entry in `make_launcher`'s Args docstring.
- Modify: `intj/plan.py`:
  - delete imports `from .kernel_cache import KernelCache` (34) and `from .render import deps as render_deps` (36);
  - delete the provisioning call (184-185);
  - delete the `kernel_cache` type check in `_check_values` (233-236);
  - rewrite the module docstring (1-7) and `build_plan`'s docstring (115-123).
- Modify: `intj/render/module.py`. Delete `from . import deps` (34), the `cache_toolchain = deps.provision(...)` lookup and its comment (84-86), and the `kernel_cache=` / `cache_include_dirs=` / `cache_archives=` arguments to `RenderKey(...)` (117-119).
- Modify: `intj/render/key.py:148-152`. Delete `RenderKey` fields `kernel_cache`, `cache_include_dirs`, `cache_archives` and their comments.
- Modify: `intj/render/build.py`. Delete `from ..kernel_cache import KernelCache` (21). In `digest_flags` (316-358), drop `cxx_cache`, the `-DINTJ_CACHE_*` flag, `cache_include_dirs`, the `cache_archives` link group and the "kernel cache other than intj's" docstring paragraph.
- Modify: `intj/runtime/intj_map.h`. Header comment line 2. Replace lines 222-311 with one unconditional `INTJ_DEFINE_CACHE` (snippet in Step 3). This deletes `struct intj_key`, `struct intj_key_hash`, `INTJ_CACHE_MAP`, `INTJ_CACHE_FIND`, the C++ `INTJ_DEFINE_CACHE`, and the `#include <new>`, `<tsl/robin_map.h>` and `<absl/container/flat_hash_map.h>` includes.
- Modify: `intj/render/entry.c.jinja:88,92`. Delete the `#ifdef INTJ_CACHE_INTJ` / `#endif` lines around the slot-layout `static_assert`; the assert itself stays.
- Modify: `tests/bench_kernel_cache.cpp`. Rewrite the header comment (1-11) and make the slot `static_assert` unconditional (49, 53). Delete `INTJ_CACHE_NAME` (56-58) and every `state.SetLabel(INTJ_CACHE_NAME);` (111, 144, 156, 179). Rewrite the `hash_only` comment (147-148).
- Modify: `ci/test-cpu.sh:3-4`. Drop the `test_kernel_cache.py stays out` sentence.
- Modify: `AGENTS.md` (31, 35, 50-54, 155-183), `docs/Usage.md` (6, 20, 205-216), `TODO.md` (25-26), `benchmarks/AGENTS.md` (34-37, 48).
- Test: `tests/test_launcher.py`:
  - edit imports;
  - edit `test_no_gpu_rejects_real_backend_options`, `test_malformed_keyword_arguments_are_rejected_when_applied` and `_make_render_key`;
  - rewrite `test_render_key_tracks_cache_compiler_language` as `test_render_key_tracks_compiler_language`;
  - delete the kernel-cache block (5173-5342) and add `keyed_store`, `test_block_dim_zero_is_refused`, `test_records_survive_rehash` and `test_one_word_map_survives_rehash` (moved from `test_kernel_cache.py`).
- Test: `tests/test_runtime.py`. Edit `_key` (335-337). Delete `fake_tsl`, `_FILTERS`, `test_kernel_cache_installs_and_reinstalls`, `test_force_reinstall_never_shows_a_half_deleted_tree` and `test_tarfile_without_filters_is_an_install_error` (1693-1782). Delete `import tarfile` (32).
- Test: `tests/test_launcher_object.py:112-127`. `test_check_refuses_triton_interpret_before_provisioning` becomes `test_check_refuses_triton_interpret`.
- Test: `tests/test_return_compiled.py`:
  - drop `KernelCache` from the `from intj import ...` line (17);
  - `test_return_compiled_refuses_host_mode_before_provision` (94-100) becomes `test_return_compiled_refuses_host_mode`;
  - drop the `cache` parametrization from `test_launcher_cache_compiled_reference_is_gc_traversed` (260-264) and `test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters` (405-415).

`benchmarks/*.py` and `intj/render/context.py` have no kernel-cache rows or fields, so nothing changes there.

**Interfaces:**
- Consumes:
  - Task 2: `{% if not tuned %}` around the slot `static_assert` (`entry.c.jinja:87,93`) and `tests/test_tuned.py` are gone.
  - Task 3: `test_bind_device_no_map_compiles_once_and_has_no_hash_lookup` (`test_launcher.py:530-588`, the only other `KernelCache.TSL/ABSL` user) and `test_binding_refusals_come_before_provisioning` (`test_launcher.py:2696-2704`, which patches `render_deps.provision`) are gone. So are the `fixed_device` parametrization of `test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters` and `Argument`/`BindValue` in `test_return_compiled.py:17`.
  - If either test above survived Task 3, delete it in Step 5.
- Produces:
  - `MakeLauncherOption` / `MakeLauncherKwargs` without `kernel_cache`.
  - `RenderKey` without `kernel_cache`, `cache_include_dirs`, `cache_archives`.
  - `build.digest_flags(key)`:
    - non-STATIC_COMPILE: `{"language": "c", "include_dirs": [RUNTIME, PYTHON_INTF], "ccflags": [_headers_flag(key)]}`;
    - STATIC_COMPILE: the C++ flags as before (Task 5 collapses the two paths).
  - `intj_map.h`: `INTJ_DEFINE_CACHE(V)` is `INTJ_DEFINE_MAP(intj_cache, INTJ_NWORDS, V, 16)`, unconditionally. No `INTJ_CACHE_*` macro exists.
  - `build_plan` does no I/O: its last refusal is the last check before `return BuildPlan(...)`. Task 5's "no C++ compiler / no torch headers" refusal can go there.
  - `tests/test_launcher.py::test_render_key_tracks_compiler_language` asserts language `"c"`. Task 5 flips it to `"c++"`.
  - `tests/bench_kernel_cache.cpp` no longer names `python_intf` or `INTJ_TORCH_ACCESS_*`, so Tasks 5 and 6 leave it alone.

This task adds no behaviour, so there is no test-first step. `kernel_cache=` falls into the generic unknown-keyword `TypeError` that `tests/test_launcher_object.py::test_unknown_keyword_fails_at_decoration` already covers.

- [ ] **Step 1: Delete the three files**

```bash
git rm intj/render/deps.py intj/kernel_cache.py tests/test_kernel_cache.py
```

- [ ] **Step 2: Remove the keyword and the key fields**

`intj/__init__.py`: delete docstring line 6 (`    KernelCache: the kernel cache backend selection.`), line 36 (`from .kernel_cache import KernelCache`) and `"KernelCache",` from `__all__`.

`intj/options.py`: delete `from .kernel_cache import KernelCache`, `    kernel_cache: KernelCache = KernelCache.INTJ` in `MakeLauncherOption`, and `    kernel_cache: KernelCache` in `MakeLauncherKwargs`.

`intj/launcher.py`: delete the docstring line `        kernel_cache: The hash map behind the kernel cache; see `KernelCache`.`

`intj/render/key.py`, before:

```python
    torch_access_mode: str  # resolved TorchAccessMode value
    kernel_cache: str  # KernelCache value: which hash map holds the kernels
    #: where that map comes from, when it is not intj's own. In the digest
    #: because the module is built against it.
    cache_include_dirs: tuple[str, ...]
    cache_archives: tuple[str, ...]
    #: STATIC_COMPILE only: what the binary was compiled against -- the full
```

after:

```python
    torch_access_mode: str  # resolved TorchAccessMode value
    #: STATIC_COMPILE only: what the binary was compiled against -- the full
```

`intj/render/module.py`: delete `from . import deps`, then delete these three lines:

```python
    # check() provisioned already: this is the idempotent, no-network
    # lookup of the toolchain it installed
    cache_toolchain = deps.provision(b.option.kernel_cache)
```

and these three `RenderKey(...)` arguments:

```python
        kernel_cache=b.option.kernel_cache.value,
        cache_include_dirs=cache_toolchain.include_dirs,
        cache_archives=cache_toolchain.archives,
```

- [ ] **Step 3: Remove provisioning from `plan.py`**

Delete `from .kernel_cache import KernelCache` and `from .render import deps as render_deps`.

Module docstring, before:

```python
`build_plan` runs on `check()` and at the start of every build, before the
target is read. Its stages run in a fixed order, so the first refusal is the
cheapest one that applies and nothing reaches the network before every
refusal has had its chance.
"""
```

after:

```python
`build_plan` runs on `check()` and at the start of every build, before the
target is read. Its stages run in a fixed order, so the first refusal is the
cheapest one that applies.
"""
```

In `build_plan`'s docstring:
- end the "In order:" sentence at the last stage that remains after Tasks 2-3, dropping `then provisioning, which may reach the network`. With Task 3's edit it ends `...; the grid; the Torch access mode; warnings.`
- Raises, before:
  ```
          UnsupportedKernel: The kernel or an option is outside intj's scope,
              a Triton compile hook is set, or the kernel cache's library
              cannot be provisioned.
  ```
  after:
  ```
          UnsupportedKernel: The kernel or an option is outside intj's scope,
              or a Triton compile hook is set.
  ```

In `build_plan`'s body, delete:

```python
    # GPU-free but may reach the network: after every refusal above, never on a build
    render_deps.provision(option.kernel_cache)
```

In `_check_values`, delete:

```python
    if type(option.kernel_cache) is not KernelCache:
        raise TypeError(
            f"intj: kernel_cache must be a KernelCache, got {option.kernel_cache!r}"
        )
```

- [ ] **Step 4: Remove the C++ map path from the build, the header and the template**

`intj/render/build.py`: delete `from ..kernel_cache import KernelCache`. In `digest_flags`, delete the docstring's last paragraph (`A kernel cache other than intj's is a C++ map, so it drags the whole module into C++ even where the tensor reader would not have.`). Then the body, before:

```python
    torch_static_compile = key.torch_access_mode == TorchAccessMode.STATIC_COMPILE.value
    cxx_cache = key.kernel_cache != KernelCache.INTJ.value
    # No -falign-loops=64 (tests/test_kernel_cache.py uses it): measured
    # 2026-09-27, it leaves the launch path's instruction count unchanged -- the
    # memo-hit path runs no loop -- and moves rows +-1 ns either way by layout
    # alone.
    flags: dict[str, Any] = {
        "include_dirs": [str(RUNTIME), str(PYTHON_INTF), *key.cache_include_dirs],
        "ccflags": [
            _headers_flag(key),
            f"-DINTJ_CACHE_{key.kernel_cache.upper()}",
        ],
    }
    if key.cache_archives:
        # abseil's own link order is not intj's to encode, so the archives go in
        # a group and the linker sorts it out.
        flags["ccflags"] += [
            "-Wl,--start-group",
            *key.cache_archives,
            "-Wl,--end-group",
        ]
    if not torch_static_compile and not cxx_cache:
        return {"language": "c", **flags}

    flags["language"] = "c++"
    # triton puts its own -std=c++17 early and appends ccflags last, so this
    # wins.  torch >= 2.14 needs c++20 to compile warning-clean.
    flags["ccflags"][:0] = ["-std=c++20", "-fvisibility=hidden"]
    if not torch_static_compile:
        return flags

    libs = cxx_lib_dirs()
```

after:

```python
    # No -falign-loops=64 (tests/bench_kernel_cache.cpp builds with it): measured
    # 2026-09-27, it leaves the launch path's instruction count unchanged -- the
    # memo-hit path runs no loop -- and moves rows +-1 ns either way by layout
    # alone.
    flags: dict[str, Any] = {
        "include_dirs": [str(RUNTIME), str(PYTHON_INTF)],
        "ccflags": [_headers_flag(key)],
    }
    if key.torch_access_mode != TorchAccessMode.STATIC_COMPILE.value:
        return {"language": "c", **flags}

    flags["language"] = "c++"
    # triton puts its own -std=c++17 early and appends ccflags last, so this
    # wins.  torch >= 2.14 needs c++20 to compile warning-clean.
    flags["ccflags"][:0] = ["-std=c++20", "-fvisibility=hidden"]
    libs = cxx_lib_dirs()
```

Everything from `assert libs is not None` down is unchanged.

`intj/runtime/intj_map.h`: in the header comment, line 2 `key width and value type, and the swappable level-0 cache.` becomes `key width and value type, and the level-0 kernel cache built on it.` Then replace lines 222-311 (from `/* The level-0 cache behind one interface` to the final `#endif`) with:

```c
/* The kernel cache: intj's own table at the module's key width, behind the
 * `intj_cache_{init,lookup,get,put,free}` interface the entry template uses. */
#define INTJ_DEFINE_CACHE(V) INTJ_DEFINE_MAP(intj_cache, INTJ_NWORDS, V, 16)
```

The header compiles as C11 and C++20. This was checked on a scratch copy: a C probe with `INTJ_NWORDS 2` built, and the edited bench below built at 1, 2 and 5 words.

`intj/render/entry.c.jinja`, before (as Task 2 leaves it):

```
INTJ_DEFINE_CACHE(...)
#ifdef INTJ_CACHE_INTJ
/* the key, the hash above two words, and the record with no padding */
static_assert(sizeof(intj_cache_slot) == 8 * (INTJ_NWORDS + (INTJ_NWORDS > 2)) + sizeof(intj_kernel),
              "kernel-cache slot layout");
#endif
```

after:

```
INTJ_DEFINE_CACHE(...)
/* the key, the hash above two words, and the record with no padding */
static_assert(sizeof(intj_cache_slot) == 8 * (INTJ_NWORDS + (INTJ_NWORDS > 2)) + sizeof(intj_kernel),
              "kernel-cache slot layout");
```

- [ ] **Step 5: Edit `tests/test_launcher.py`**

Imports: delete `import re` (20; its only use is in a test deleted below), `from intj.kernel_cache import KernelCache` (71), `from intj.render import deps as render_deps` (73) and `from intj.render.deps import INSTALL_ERRORS, install` (76).

`test_no_gpu_rejects_real_backend_options` (2686-2693), after:

```python
def test_no_gpu_rejects_real_backend_options():
    with pytest.raises(UnsupportedKernel, match="no_gpu.*options"):
        make_launcher(scale, no_gpu=True, options={"num_warps": 8}).__self__.check()
```

`test_malformed_keyword_arguments_are_rejected_when_applied`: delete the parameter row `({"kernel_cache": "intj"}, "kernel_cache must be a KernelCache"),` (2815).

`_make_render_key` (4967): delete the three entries `kernel_cache="intj",`, `cache_include_dirs=(),` and `cache_archives=(),` (5003-5005).

Replace `test_render_key_tracks_cache_compiler_language` with its decorator (5035-5071) by:

```python
def test_render_key_tracks_compiler_language(scalar_kernel, monkeypatch):
    keys = []

    class Captured(Exception):
        pass

    def capture(key, *rest):
        keys.append(key)
        raise Captured

    monkeypatch.setattr(render_module, "_LOADED", {})
    monkeypatch.setattr(render_module, "load", capture)
    with pytest.raises(Captured):
        module_of(
            make_launcher(
                scalar_kernel,
                no_gpu=True,
                torch_access_mode=TorchAccessMode.INTERPRETER,
            )
        )
    assert len(keys) == 1
    assert keys[0].compiler == compiler_identity("c")
    assert keys[0].intj_sources == render_module.intj_sources()
    assert "-fvisibility=hidden" not in keys[0].build_flags
```

Delete 5173-5342, from `CACHES = list(KernelCache)` through the end of `test_kernel_cache_install_is_the_last_refusal`. That removes:
- `CACHES`, `_provisioned`;
- `test_kernel_cache_backends_launch_the_same`, `test_cpp_cache_modules_with_different_key_widths`, `test_kernel_cache_choice_reaches_the_digest`;
- `test_kernel_cache_is_installed_on_demand`, `test_kernel_cache_install_failure_is_reported_once`, `test_kernel_cache_install_bug_is_not_dressed_up_as_a_download_failure`, `test_kernel_cache_install_is_the_last_refusal`.

`_tested_intj_env` keeps 5 other users, and `subprocess` / `sys` stay used. Insert at the same place, the INTJ cases moved from `test_kernel_cache.py:161-226`:

```python
@triton.jit
def keyed_store(x, K: tl.constexpr):
    tl.store(x, K)


def test_block_dim_zero_is_refused():
    """block_dim 0 marks an empty slot in intj's map; storing one would hide it."""
    launch = make_launcher(
        keyed_store, no_gpu=True, torch_access_mode=TorchAccessMode.INTERPRETER
    )
    override_compile(launch, lambda key, nparams, *_: (0, 0, 0, nparams))
    with pytest.raises(ValueError, match="block_dim 0"):
        launch(0, 0, 1, 0, 1)


def test_records_survive_rehash():
    """Records live in the slots, so every growth moves them."""
    launch = make_launcher(
        keyed_store, no_gpu=True, torch_access_mode=TorchAccessMode.INTERPRETER
    )
    compiled = []

    def compile_key(key, nparams, device, x, k):
        compiled.append(k)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for _ in range(2):
        for k in range(100):
            launch(0, 0, 1, 0, k)
    assert compiled == list(range(100))


def test_one_word_map_survives_rehash():
    """INTJ_NWORDS 1 is its own map instantiation; grow it past its 8 slots."""
    launch = make_launcher(
        keyed_store,
        no_gpu=True,
        torch_access_mode=TorchAccessMode.INTERPRETER,
        extra_annotation={"K": Constexpr(type=tl.int8)},
    )
    so = pathlib.Path(str(module_of(launch).__file__))
    stem = so.name.split(".")[0]
    (source,) = [
        so.with_name(stem + ext)
        for ext in (".c", ".cpp")
        if so.with_name(stem + ext).exists()
    ]
    assert "#define INTJ_NWORDS 1\n" in source.read_text()
    compiled = []

    def compile_key(key, nparams, device, x, k):
        compiled.append(k)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for _ in range(2):
        for k in range(20):
            launch(0, 0, 1, 0, k)
    assert compiled == list(range(20))
```

`Constexpr`, `TorchAccessMode`, `module_of`, `override_compile`, `pathlib`, `triton` and `tl` are already imported. If Task 3 left `test_bind_device_no_map_compiles_once_and_has_no_hash_lookup` or `test_binding_refusals_come_before_provisioning` in place, delete them now.

- [ ] **Step 6: Edit `tests/test_runtime.py`, `tests/test_launcher_object.py`, `tests/test_return_compiled.py`**

`tests/test_runtime.py`:
- delete `import tarfile` (32);
- in `_key` delete `kernel_cache="intj",`, `cache_include_dirs=(),` and `cache_archives=(),` (335-337);
- delete everything from `@pytest.fixture` above `def fake_tsl` (1693) to the end of the file (1782): `fake_tsl`, `_FILTERS`, `test_kernel_cache_installs_and_reinstalls`, `test_force_reinstall_never_shows_a_half_deleted_tree`, `test_tarfile_without_filters_is_an_install_error`. `shutil` stays (used at 668).

`tests/test_launcher_object.py`: replace `test_check_refuses_triton_interpret_before_provisioning` (112-127) with:

```python
def test_check_refuses_triton_interpret():
    from triton import knobs

    with knobs.runtime.scope():
        knobs.runtime.interpret = True
        launch = make_launcher(store, **_HOST)  # decoration refuses nothing
        for run in (launch.__self__.check, lambda: launch(0, 0, 1, 0, 4)):
            with pytest.raises(UnsupportedKernel, match="TRITON_INTERPRET=1"):
                run()
    launch.__self__.check()  # the refusal is not remembered
```

`tests/test_return_compiled.py`:
- line 17: remove `KernelCache` from the `from intj import ...` list.
- `test_return_compiled_refuses_host_mode_before_provision` (94-100), after:
  ```python
  def test_return_compiled_refuses_host_mode():
      with pytest.raises(UnsupportedKernel, match="return_compiled.*GPU"):
          make_launcher(store_value, no_gpu=True, return_compiled=True).__self__.check()
  ```
- `test_launcher_cache_compiled_reference_is_gc_traversed` (260-264): delete the `@pytest.mark.parametrize("cache", ...)` line. The signature becomes `def test_launcher_cache_compiled_reference_is_gc_traversed(monkeypatch):` and the call becomes `launch = make_launcher(gc_cycle_store, return_compiled=True)`.
- `test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters` (405-415): delete the `@pytest.mark.parametrize("cache", list(KernelCache), ...)` line, the `cache` parameter and the `kernel_cache=cache,` keyword in its `make_launcher(...)` call.

- [ ] **Step 7: Edit `tests/bench_kernel_cache.cpp`**

Replace lines 1-11 (the header up to the blank comment line before ` * The workload is`) with:

```c
/* What intj's kernel-cache table costs, without the one-entry memo.
 *
 * Built by hand, once per key length (1, 2 and 5 below), with google/benchmark
 * installed or built at $GBENCH:
 *
 *   g++ -O3 -falign-loops=64 -DNDEBUG -std=c++20 -DINTJ_NWORDS=5 \
 *       -I intj/runtime $(python3-config --includes) -I $GBENCH/include \
 *       tests/bench_kernel_cache.cpp -L $GBENCH/build/src -lbenchmark -lpthread \
 *       $(python3-config --ldflags --embed) -o /tmp/bench_kernel_cache
 *
 * `-falign-loops=64`: rows are 1-3 ns, and without it an unrelated edit moves
 * a miss row by up to 1 ns through loop placement alone.
 *
```

Then:
- delete `#ifdef INTJ_CACHE_INTJ` (49) and its `#endif` (53), keeping the `static_assert(sizeof(intj_cache_slot) == ...)` between them;
- delete `#ifndef INTJ_CACHE_NAME` / `#define INTJ_CACHE_NAME "unknown"` / `#endif` and the blank line after them (56-59);
- delete every `  state.SetLabel(INTJ_CACHE_NAME);` line (111, 144, 156, and 179 in `hit_child`, if Task 2 kept `hit_child`);
- replace the `hash_only` comment (147-148) with `/* The hash itself: what a lookup computes when the memo misses. */`.

Check that it builds and runs at all three widths. Skip this check if google/benchmark is absent; on the gfx942 box it is at `/tmp/gbench`.

```bash
GBENCH=/tmp/gbench; for n in 1 2 5; do
  g++ -O3 -falign-loops=64 -DNDEBUG -std=c++20 -DINTJ_NWORDS=$n -I intj/runtime \
    $(python3-config --includes) -I $GBENCH/include tests/bench_kernel_cache.cpp \
    -L $GBENCH/build/src -lbenchmark -lpthread $(python3-config --ldflags --embed) \
    -o /tmp/bench_kc_$n && /tmp/bench_kc_$n --benchmark_min_time=0.01s | tail -3
done
```

Expected: three builds, each printing benchmark rows. No "lookup returned the wrong kernel" errors.

- [ ] **Step 8: Run the touched tests and the type check**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_launcher.py -q -k "block_dim_zero_is_refused or survives_rehash or render_key_tracks_compiler_language or no_gpu_rejects_real_backend_options or malformed_keyword_arguments or value_types_compare"
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_runtime.py tests/test_launcher_object.py -q
pyright --pythonpath $V/bin/python
```

Expected: all pass, and pyright reports `0 errors`. `tests/test_return_compiled.py` needs a GPU and runs in the gate.

- [ ] **Step 9: Docs**

`docs/Usage.md`:
- line 6 `from intj import KernelCache, TorchAccessMode, make_launcher` becomes `from intj import TorchAccessMode, make_launcher`;
- delete line 20 `    kernel_cache=KernelCache.INTJ,`;
- delete the whole `#### `kernel_cache`` section (205-216) and its trailing blank line. The tarfile-filter / Python 3.8.17 note goes with it, so Task 6 has nothing left there.

`AGENTS.md`:
- delete line 31 (`- `deps.py`: pinned kernel-cache dependencies, provisioning, and installer CLI.`).
- line 35: `in a fixed refusal order with provisioning` / `last, and returns` becomes `in a fixed refusal order, and returns`.
- lines 50-54: `check goes through. Checked dependency provisioning is in `render/deps.py`, and` / `UnsupportedKernel` in `errors.py`...` becomes `check goes through. `UnsupportedKernel` is in `errors.py` (re-exported by `launcher.py`, as is` / ``override_compile`).`. Delete the two `kernel_cache.py holds the public KernelCache enum...` lines.
- heading (155) `## The kernel cache is swappable, and intj's own is the default` becomes `## The kernel cache is one interface over intj's own table`.
- line 159: `template never names an implementation. Every backend stores records by value,` becomes `template never names the table behind it. Records are stored by value,`.
- lines 161-164: `A backend owns the records it is given (`intj_cache_free` hands each to a release function) and must not let an exception escape -- the C++ maps throw where intj returns NULL. GC never iterates a backend:` becomes `The cache owns the records it is given (`intj_cache_free` hands each to a release function). GC never iterates the cache:`.
- lines 169-171: `Map-only numbers live in `tests/bench_kernel_cache.cpp`; add a backend there when you add one.` becomes `Map-only numbers come from `tests/bench_kernel_cache.cpp`, built by hand (the command is in its header).`. Keep the `bench_launch.py --last-key` sentence.
- delete the paragraph at 173-183 (`A backend's library is downloaded ...` through `on that slow path, never on a launch.`).

`TODO.md` lines 25-26: `STATIC_COMPILE tensor` / `access and non-intj cache backends compile the extension as C++. An` becomes `STATIC_COMPILE tensor` / `access compiles the extension as C++. An`.

`benchmarks/AGENTS.md`:
- lines 34-37 become:
  ```
  - `../tests/bench_kernel_cache.cpp`: direct hits, misses, and hashes of intj's
    kernel-cache table for 1-, 2-, and 5-word keys and 1, 8, 64, or 512 entries.
    Requires Google Benchmark; build it by hand with the command in its header.
  ```
- delete line 48 (`PYTHONPATH=$PWD python -m pytest tests/test_kernel_cache.py -s`).

`ci/test-cpu.sh` lines 1-4 become (Task 6 later rewrites the triton-free sentence):

```bash
# Every test that needs no GPU: the files below, minus tests marked `gpu`
# (ci/AGENTS.md). Without triton (the py3.8 and py3.9 cells) only the
# triton-free files run.
```

`README.md`, `MIGRATION_GAP.md`, `CONCETPS.md` and `ci/AGENTS.md` do not mention kernel caches or provisioning, so they need no change.

- [ ] **Step 10: Gate greps (both must print nothing)**

```bash
git grep -n -E '\bkernel_cache\b|KernelCache|render[./]deps|import deps|toolchain_for|\bToolchain\b|cache_include_dirs|cache_archives|INTJ_CACHE_|robin_map|flat_hash_map|INSTALL_ERRORS|_INSTALL_FAILED|test_kernel_cache|_provisioned|fake_tsl' -- intj tests benchmarks ci docs/Usage.md README.md AGENTS.md MIGRATION_GAP.md TODO.md CONCETPS.md pyproject.toml ':!benchmarks/journals' ':!tests/render_expect'
git grep -n -i -E '\btsl\b|\babsl\b|abseil|provision|intj/deps' -- intj tests benchmarks ci docs/Usage.md README.md AGENTS.md MIGRATION_GAP.md TODO.md CONCETPS.md pyproject.toml ':!benchmarks/journals' ':!tests/render_expect'
```

`benchmarks/journals/` and `review/structure.md` are historical records and keep their mentions.

- [ ] **Step 11: Run the verification gate (Global Constraints) with DUMP=task-4**

Expected render-dump result:
- **Deletions-only, every surviving kernel:** exactly two lines are gone, `#ifdef INTJ_CACHE_INTJ` and its `#endif` around the slot `static_assert` (Note 1 above). Nothing else changes. Every module used `INTJ`, so no kept module changes language or structure.
- **Gone (only TSL/ABSL or kernel-cache-only renders):**
  - `test_kernel_cache.py::test_records_survive_rehash` and `::test_one_word_map_survives_rehash`, all parametrizations;
  - `test_launcher.py::test_kernel_cache_backends_launch_the_same[*]` and `::test_kernel_cache_choice_reaches_the_digest`;
  - the `tsl`/`absl` cases of `test_return_compiled.py::test_launcher_cache_compiled_reference_is_gc_traversed` and `::test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters`.
  - `test_cpp_cache_modules_with_different_key_widths` renders in a subprocess and `test_kernel_cache_is_installed_on_demand` / `test_render_key_tracks_*` capture `load`, so they never had dumps.
- **Renamed test ids, same kernel:**
  - `test_kernel_cache.py::test_block_dim_zero_is_refused`, `::test_records_survive_rehash[KernelCache.INTJ]` and `::test_one_word_map_survives_rehash[KernelCache.INTJ]` (`keyed_store`) are now `test_launcher.py::test_block_dim_zero_is_refused`, `::test_records_survive_rehash` and `::test_one_word_map_survives_rehash`;
  - `test_return_compiled.py::...gc_traversed[intj]` and `...reenters[intj]` (or `[...-intj]`) lose the `[intj]` suffix.
  - Compare each pair by hand: expect the same two-line deletion.

- [ ] **Step 12: Commit**

```bash
git add -A intj tests ci AGENTS.md docs/Usage.md TODO.md benchmarks/AGENTS.md
git commit -m "$(cat <<'EOF'
refactor!: drop the TSL and ABSL kernel caches

intj's own table is the only kernel cache. KernelCache, the
kernel_cache= keyword, intj.kernel_cache and its CLI, render/deps.py
(download, build and provisioning) and the C++ map branch of intj_map.h
go, so check() no longer reaches the network. The map tests for intj's
own table move from test_kernel_cache.py to test_launcher.py;
bench_kernel_cache.cpp keeps its intj rows and is built by hand.

Rendered modules lose the two-line #ifdef INTJ_CACHE_INTJ guard around
the slot-layout static_assert, which is now unconditional.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```


### Task 5: Keep only `STATIC_COMPILE`

**Files:**
- Delete: `intj/torch_intf/__init__.py`
- Delete: `intj/torch_intf/torch_abi.py`
- Delete: `intj/torch_intf/torch_abi/2.2.toml` … `2.14.toml` (all 13: `git rm -r intj/torch_intf`)
- Delete: `intj/torch_intf/AGENTS.md`
- Delete: `intj/torch_intf/README.md`
- Delete: `intj/tools/abi_detect.py`
- Modify: `intj/scalar_types.py` — append `NDTYPES`, `dtype_code`, `live_dtypes`, `dtype_index_table` (moved from `torch_abi.py`; `live_dtypes` now maps code -> `torch.dtype`).
- Modify: `intj/tools/cpp_detect.py` — whole file rewritten: only the `intj_THPVariable` vs `THPVariable` check (`measure`, `check`).
- Modify: `intj/tools/__init__.py` — docstring: drop `abi_detect`, reword `cpp_detect`.
- Modify: `intj/render/build.py` — add `require_cxx_toolchain`; `build_flags` raises `UnsupportedKernel`; delete `CppExtensionUnavailable` (`:308-314`); `digest_flags` (`:317-375`) always C++; drop the `TorchAccessMode` import (`:23`); docstrings of `cxx_toolchain` (`:78`), `cxx_lib_dirs` (`:107`), `_headers_flag` (`:250`).
- Modify: `intj/render/module.py` — the `loaded(mode)` closure and the `CppExtensionUnavailable` fallback (`:147-212`) become straight-line code; delete `_resolve_torch_access_mode` (`:300-329`) and `_unverified_torch_message` (`:332-341`); add `_torch_version`; `_pointer_types` (`:255-272`) reads the new `live_dtypes`.
- Modify: `intj/plan.py` — `:159` mode resolution becomes `require_cxx_toolchain()`; delete `BuildPlan.torch_access_mode` (`:103`), the `_check_values` type check (`:237-242`) and the `TorchAccessMode` import (`:41`); update the `build_plan` docstring (`:112-136`).
- Modify: `intj/options.py` — delete the `torch_access_mode` fields (`:36`, `:70`) and the import (`:10`).
- Modify: `intj/__init__.py` — drop the `TorchAccessMode` export (`:7`, `:40`, `:61`).
- Modify: `intj/launcher.py` — `make_launcher` docstring: delete the `torch_access_mode:` arg (`:468-469`).
- Modify: `intj/render/key.py` — delete the `torch_access_mode` field (`:147`); `torch_version: str`, `cxx_abi: int` (`:153-159`); comments at `:160-168`.
- Modify: `intj/render/context.py` — delete the `torch_access_mode` and `torch_access_name` fields (`:200`, `:233`, `:344`, `:372`).
- Modify: `intj/render/entry.c.jinja` — delete `#define INTJ_TORCH_ACCESS_…` (`:39`); rewrite `intj_set_torch_abi` (`:1575-1725`); delete the interpreter self-check block in `intj_exec` (`:1767-1777`).
- Modify: `intj/runtime/intj_runtime.h` — `intj_torch_abi` keeps only `dtype_index`/`ready` (`:192-221`); torch includes unconditional (`:283-288`); delete the RUNTIME_SHIM reader (`:300-352`), the INTERPRETER reader (`:354-395`), the `#elif`/`#else #error #endif` (`:397`, `:496-499`), `intj_dtype_selfcheck` (`:533-560`) and three interned names (`:290-298`, `:518-531`); `intj_read_cxx_tensor`/`intj_read_tensor` drop their unused `abi` parameter; comments at `:31`, `:399-425`, `:477-480`, `:708`.
- Modify: `intj/runtime/intj_thpvariable.h` — header comment (`:1-11`); delete `INTJ_CDATA_IMPL_OFFSET` (`:33-40`).
- Modify: `pyproject.toml` — package-data drops `torch_intf/torch_abi/*.toml`; `dependencies` drops `tomli`.
- Modify: `benchmarks/bench_launch.py` — `bench_readme` (`:108-152`), import (`:44`), docstring (`:19-21`).
- Modify: `benchmarks/bench_ffi_compare.py` — `--sweep`'s two-mode loop (`:221-229`), import (`:30`), docstring (`:11-12`).
- Modify: `tests/bench_kernel_cache.cpp` — build-command comment drops `-DINTJ_TORCH_ACCESS_RUNTIME_SHIM` (`:7`).
- Modify: `ci/image.py` — delete `TORCH_ABI`, `MODES`, the pin/table check and `torch_skip_modes` handling in `tests()` (`:21`, `:123-158`), and `import re`.
- Modify: `ci/matrix.json` — delete `torch_skip_modes` (`:18-20`).
- Modify: `.github/workflows/ci.yml` — delete `INTJ_TEST_TORCH_MODES` (`:105`) and reword the comment (`:87-88`).
- Modify: `ci/AGENTS.md`, `AGENTS.md`, `CONCETPS.md`, `README.md`, `docs/Usage.md`, `TODO.md`, `intj/python_intf/AGENTS.md`, `intj/python_intf/README.md` — Step 21.
- Test: `tests/test_launcher_object.py` — add `test_check_names_a_missing_cxx_compiler`, `test_check_names_missing_torch_headers`; `_HOST` loses the mode.
- Test: `tests/test_launcher.py` — Steps 1, 13-16: one test replaced, 11 deleted, one moved to test_runtime.py, the rest moved to the only mode.
- Test: `tests/test_runtime.py` — the mode matrix becomes one C++ build; ABI-table, layout and abi_detect tests deleted; `test_custom_sizes_policy_tensors_are_a_known_limitation` added (moved from test_launcher.py, now against the stub driver).
- Test: `tests/test_invariant_host.py`, `tests/test_delayed.py`, `tests/test_grid.py`, `tests/test_python_compat.py` — move to the only mode.

**Interfaces:**
- Consumes:
  - Task 2 removed `intj_heur_tensor`/`intj_heur_dtype`, the other users of `intj_torch` outside the decode.
  - Task 3 removed bound tensors: `intj_bind_tensor`, `intj_decode_bound_tensor`, `intj_decode_pointer` and the `tensors[]` release loop with its `#if defined(INTJ_TORCH_ACCESS_STATIC_COMPILE)` (`entry.c.jinja:1302`, `intj_runtime.h:965,1229,1248`). After Task 3, `intj_read_cxx_tensor`'s only caller is `intj_read_tensor`.
  - Task 4 removed `KernelCache`, `deps.provision`, the RenderKey fields `kernel_cache`/`cache_include_dirs`/`cache_archives`, and the C++-map half of `digest_flags`.
- Produces:
  - `intj.scalar_types.NDTYPES: int` (64).
  - `intj.scalar_types.dtype_code(dtype: Any) -> int`.
  - `intj.scalar_types.live_dtypes() -> dict[int, Any]`, code -> `torch.dtype`, lru-cached.
  - `intj.scalar_types.dtype_index_table() -> bytes`, lru-cached.
  - `intj.render.build.require_cxx_toolchain() -> tuple[str, ...]`, which raises `UnsupportedKernel`.
  - `intj.render.module._torch_version() -> str`.
  - `RenderKey.torch_version: str` and `RenderKey.cxx_abi: int` (no longer Optional). `RenderKey`, `RenderContext`, `BuildPlan` and `MakeLauncherOption` lose `torch_access_mode`.
  - Module method `_set_torch_abi(dtype_index: bytes)`, one argument.
  - `intj.tools.cpp_detect.measure() -> dict[str, int]` and `check() -> None`.
  - For Task 6: `dtype_code` reads `object.__basicsize__` and imports nothing from `python_intf`. `cpython_abi.pyobject_size` is then used only by `tools/check.py`. `PYTHON_INTF` in `build.py` and the `cpython_static_compile_header` key field are untouched.

- [ ] **Step 1: Write the failing refusal tests**

Append to `tests/test_launcher_object.py`:

```python
def test_check_names_a_missing_cxx_compiler(monkeypatch):
    """Every module is C++: without a C++ compiler, check() refuses and says so."""
    from intj.render import build

    real = build.compiler_path

    def compiler_path(language):
        if language == "c++":
            raise RuntimeError("Failed to find C++ compiler")
        return real(language)

    monkeypatch.setattr(build, "compiler_path", compiler_path)
    with pytest.raises(UnsupportedKernel, match=r"needs a C\+\+ compiler"):
        make_launcher(store, no_gpu=True).__self__.check()


def test_check_names_missing_torch_headers(monkeypatch):
    """Every module builds against torch's headers: without them, check() refuses."""
    from intj.render import build

    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: None)
    with pytest.raises(UnsupportedKernel, match=r"needs torch's C\+\+ headers"):
        make_launcher(store, no_gpu=True).__self__.check()
```

In `tests/test_runtime.py`, change `test_build_refuses_where_cpp_extension_disagrees` (`:578-598`) so the build itself refuses:

```python
@pytest.mark.parametrize(
    "toolchain, match",
    [(None, "fails to import"), ((["/i"], ["/elsewhere"]), "disagrees")],
    ids=["unavailable", "disagrees"],
)
def test_build_refuses_where_cpp_extension_disagrees(monkeypatch, toolchain, match):
    """The digest was decided without cpp_extension: a build checks it."""
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: ("/l",))
    monkeypatch.setattr(build, "cxx_toolchain", lambda: toolchain)
    with pytest.raises(launcher.UnsupportedKernel, match=match):
        build.build_flags(_key(TorchAccessMode.STATIC_COMPILE))
```

In `tests/test_launcher.py`, replace `test_static_compile_cpp_extension_cannot_build_chooses_again` (`:6201-6242`, its parametrize included) with:

```python
def test_build_refuses_where_cpp_extension_cannot_import(tmp_path, monkeypatch):
    """`check()` passes without cpp_extension; a build that needs it refuses.

    `check()` asks `cxx_lib_dirs`, which does not import it, so a cpp_extension
    that is installed but fails to import (setuptools under
    `SETUPTOOLS_USE_DISTUTILS=stdlib` on 3.12) says no only when a build asks.
    """
    from intj.render import build

    try:
        build.compiler_path("c++")  # the key reads its identity
    except Exception:
        pytest.skip("no C++ compiler")
    missing = (str(tmp_path / "lib"),)  # no `.so` on disk has this rpath
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: missing)
    monkeypatch.setattr(build, "cxx_toolchain", lambda: None)
    monkeypatch.setattr(render_module, "_LOADED", {})
    kernel = _kernel_from_source(tmp_path, "unconfirmed_kernel", "x, n")
    launch = make_launcher(kernel, no_gpu=True)
    launch.__self__.check()
    with pytest.raises(UnsupportedKernel, match="cpp_extension"):
        launch(0, 0, (1,), 0, 1)
    assert not render_module._LOADED
```

- [ ] **Step 2: Run them red**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -q \
  tests/test_launcher_object.py::test_check_names_a_missing_cxx_compiler \
  tests/test_launcher_object.py::test_check_names_missing_torch_headers \
  tests/test_runtime.py::test_build_refuses_where_cpp_extension_disagrees
# test_launcher.py queries the GPU at collection: hold a GPU lock (locking-gpus skill)
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -q \
  tests/test_launcher.py::test_build_refuses_where_cpp_extension_cannot_import
```
Expected: both `test_launcher_object.py` tests fail with `Failed: DID NOT RAISE <class 'intj.errors.UnsupportedKernel'>`. Mode selection falls back, or uses a module-level `cxx_lib_dirs` the patch does not reach. `test_build_refuses_where_cpp_extension_disagrees[unavailable]` and `test_build_refuses_where_cpp_extension_cannot_import` fail with `intj.render.build.CppExtensionUnavailable: intj: STATIC_COMPILE needs torch.utils.cpp_extension to build, …`. `[disagrees]` passes.

- [ ] **Step 3: Implement the refusals**

In `intj/render/build.py`, after `cxx_lib_dirs`, add:

```python
def require_cxx_toolchain() -> tuple[str, ...]:
    """Returns `cxx_lib_dirs()`, refusing where no module could build.

    `check()` asks this: every module is C++ against torch's headers.

    Raises:
        UnsupportedKernel: No C++ compiler, or no torch C++ headers.
    """
    try:
        compiler_path("c++")
    except RuntimeError as error:
        raise UnsupportedKernel(
            f"intj: a launcher builds as C++ and needs a C++ compiler: {error}"
        ) from error
    libs = cxx_lib_dirs()
    if libs is None:
        raise UnsupportedKernel(
            "intj: a launcher builds against torch and needs torch's C++ headers "
            f"({_TORCH_HEADER}) and library directory; this torch ships none, or "
            "torch.utils.cpp_extension fails to import"
        )
    return libs
```

Replace the body of `build_flags` (`:276-305`) and its docstring:

```python
def build_flags(key: RenderKey) -> dict[str, Any]:
    """Returns the compiler arguments beyond intj's own include directory.

    `digest_flags`, plus torch's include dirs: only a build reads those, and
    finding them imports `torch.utils.cpp_extension`.

    Raises:
        UnsupportedKernel: cpp_extension fails to import or finds no torch
            headers, or disagrees with the library dirs `cxx_lib_dirs`
            found without it, which decided the digest.
    """
    flags = digest_flags(key)
    toolchain = cxx_toolchain()
    if toolchain is None:
        raise UnsupportedKernel(
            "intj: a build needs torch.utils.cpp_extension to find torch's C++ "
            "headers, and it fails to import or finds none"
        )
    if tuple(toolchain[1]) != tuple(flags["library_dirs"]):
        raise UnsupportedKernel(
            "intj: torch.utils.cpp_extension disagrees with the toolchain intj "
            f"found without it: library dirs {flags['library_dirs']}, "
            f"cpp_extension found {toolchain[1]}; report it"
        )
    flags["include_dirs"] += toolchain[0]
    return flags
```

Delete `class CppExtensionUnavailable` (`:308-314`). In `intj/render/module.py`, delete the `try: … except CppExtensionUnavailable` fallback at the end of `_build_module` (`:208-219`), leaving `return loaded(b.torch_access_mode)`. Remove `CppExtensionUnavailable` from its `.build` import. In `intj/plan.py`, add `from .render.build import require_cxx_toolchain` and call `require_cxx_toolchain()` on the line before `access = render_module._resolve_torch_access_mode(…)` (`:159`). Step 7 deletes that line.

- [ ] **Step 4: Run them green**

Rerun both Step 2 commands. Expected: `4 passed` (the parametrized test counts twice), then `1 passed`.

- [ ] **Step 5: Move the dtype helpers into `scalar_types.py`; delete `torch_intf/` and `abi_detect.py`**

```bash
git rm -r intj/torch_intf intj/tools/abi_detect.py && rm -rf intj/torch_intf  # its __pycache__
```

Append to `intj/scalar_types.py`, after `triton_name`. Add `import ctypes`, `import functools` and `from typing import Any` at the top. Then add one sentence to the module docstring: "It also maps torch's dtype codes to the 5-bit index the spec key stores (`dtype_index_table`)."

```python
#: How many dtype codes the C side reserves room for; mirrors INTJ_NDTYPES.
NDTYPES = 64


def dtype_code(dtype: Any) -> int:
    """Returns the `at::ScalarType` value of a `torch.dtype`, read off the singleton.

    `struct THPDtype { PyObject_HEAD at::ScalarType scalar_type; char name[65]; }`
    has been byte-identical since torch 1.13, and `ScalarType` is an
    `enum class : int8_t`.  `object.__basicsize__` is `sizeof(PyObject)` on
    every build, the free-threaded one included.
    """
    return ctypes.c_int8.from_address(id(dtype) + object.__basicsize__).value


@functools.lru_cache(maxsize=1)
def live_dtypes() -> dict[int, Any]:
    """Returns every `torch.dtype` the torch namespace names, by dtype code.

    Aliases (`torch.half`, `torch.float16`) are one object with one code.
    """
    _imports.ensure_torch_imported()
    torch = _imports.torch
    found: dict[int, Any] = {}
    for name in dir(torch):
        value: Any = getattr(torch, name, None)
        if isinstance(value, torch.dtype):
            code = dtype_code(value)
            if 0 <= code < NDTYPES:
                found[code] = value
    return found
```

Move `dtype_index_table` with its docstring unchanged (`torch_abi.py:146-195`) and rewrite its body to read `live_dtypes`. The table it builds is the same: the old body enumerated `dir(torch)` the same way.

```python
    _imports.ensure_triton_imported()
    table = bytearray(b"\xff" * NDTYPES)
    indices: dict[str, int] = {}
    dtypes = live_dtypes()
    for code in sorted(dtypes):  # code order, so the assignment is stable
        # `torch.chalf` and `torch.complex32` are one dtype, and only the
        # latter spelling is ever a key in triton's table.
        canon = triton_name(dtypes[code])
        if canon is None:
            continue
        table[code] = indices.setdefault(canon, len(indices))

    if len(indices) > 32:  # pragma: no cover - triton would have to double
        raise RuntimeError(
            f"intj: triton now has {len(indices)} element types, which no longer "
            "fit the spec key's 5-bit dtype index"
        )
    return bytes(table)
```

The remaining contents of `torch_abi.py` go with the file: `TorchAccessMode`, `TensorABI`, `itemsize_bytes`, `itemsize_table`, `abi_table_name`, `_table_minor`, `_parse_abi`, `_load_abi`, `_ABI`/`_LAYOUTS`/`_DTYPES`, `OFFSETS`, `supported_versions`, `layout_for` and `torch_version`.

- [ ] **Step 6: Trim `intj/tools/cpp_detect.py` to the THPVariable check**

Replace the whole file with the following. It was compiled and run on this machine's torch 2.14 and printed `{'thpvariable_cdata': 16, 'cdata_is_tensor': 1, 'intj_thpvariable': 1}`.

```python
"""Checks intj's declaration of torch's THPVariable against torch's own headers.

`runtime/intj_thpvariable.h` declares the head of `THPVariable` rather than
including `torch/csrc/autograd/python_variable.h`, whose pybind11 is most of a
build's time. Every module reads tensors through that declaration, unchecked at
load, so this compiles it beside torch's own and checks that the two agree:
the same `cdata` type at the same offset.

Needs a C++ compiler (`$CXX`, else `c++`) and torch's headers, but not triton.

    python -m intj.tools.cpp_detect
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sysconfig
import tempfile

from .. import _imports

_RUNTIME = pathlib.Path(__file__).parent.parent / "runtime"

_SOURCE = r"""
#include <Python.h>
#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <torch/csrc/autograd/python_variable.h>

#include "intj_thpvariable.h"

using Cdata = decltype(THPVariable::cdata);

// A shared object rather than a program: pybind11, which python_variable.h
// pulls in, leaves references to libpython that only a live interpreter fills.
extern "C" const char *intj_detect() {
  static char out[128];
  (void)&intj_cdata;  // its accessor still compiles against this torch
  bool same = std::is_same_v<Cdata, decltype(intj_THPVariable::cdata)> &&
              offsetof(intj_THPVariable, cdata) == offsetof(THPVariable, cdata);
  std::snprintf(out, sizeof out,
                "thpvariable_cdata=%zu cdata_is_tensor=%d intj_thpvariable=%d",
                offsetof(THPVariable, cdata),
                (int)std::is_same_v<Cdata, at::Tensor>, (int)same);
  return out;
}
"""


def measure() -> dict[str, int]:
    """Returns where torch's headers put `THPVariable::cdata`, and whether intj agrees.

    Returns:
        `thpvariable_cdata`, its offset; `cdata_is_tensor`, 1 for an
        `at::Tensor` (torch >= 2.10) and 0 for a `MaybeOwned<Tensor>`; and
        `intj_thpvariable`, 1 where `intj_THPVariable` has the same `cdata`.

    Raises:
        OSError: The C++ compiler is missing.
        subprocess.CalledProcessError: The probe does not build.
    """
    _imports.ensure_torch_imported()
    # not cached with torch: importing it costs ~55 ms
    from torch.utils import cpp_extension

    includes, libs = cpp_extension.include_paths(), cpp_extension.library_paths()
    cxx11_abi = int(_imports.torch._C._GLIBCXX_USE_CXX11_ABI)
    with tempfile.TemporaryDirectory() as tmp:
        src, lib = pathlib.Path(tmp, "detect.cpp"), pathlib.Path(tmp, "detect.so")
        src.write_text(_SOURCE)
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++20",
                "-shared",
                "-fPIC",
                "-w",
                f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
                *(
                    f"-I{d}"
                    for d in [*includes, sysconfig.get_paths()["include"], _RUNTIME]
                ),
                str(src),
                "-o",
                str(lib),
                *(f"-L{d}" for d in libs),
                *(f"-Wl,-rpath,{d}" for d in libs),
                "-lc10",
                "-ltorch_cpu",
                "-ltorch_python",
            ],
            check=True,
        )
        # `import torch` above loaded the symbols the .so leaves undefined
        detect_fn = ctypes.CDLL(str(lib)).intj_detect
        detect_fn.restype = ctypes.c_char_p
        out = detect_fn().decode()
    return {k: int(v) for k, v in (p.split("=") for p in out.split())}


def check() -> None:
    """Raises unless `intj_THPVariable` matches this torch's `THPVariable`.

    Raises:
        OSError: The C++ compiler is missing.
        subprocess.CalledProcessError: The probe does not build.
        RuntimeError: runtime/intj_thpvariable.h no longer matches torch's
            `THPVariable`.
    """
    facts = measure()
    if not facts["intj_thpvariable"]:
        raise RuntimeError(
            "intj: runtime/intj_thpvariable.h does not match this torch's THPVariable "
            f"(cdata at {facts['thpvariable_cdata']}, "
            f"{'a Tensor' if facts['cdata_is_tensor'] else 'a MaybeOwned<Tensor>'})"
        )


if __name__ == "__main__":
    check()
    print("ok")
```

In `intj/tools/__init__.py`, delete the `abi_detect:` line. Make the `cpp_detect:` line read `cpp_detect: checks runtime/intj_thpvariable.h against Torch's C++ headers.`

- [ ] **Step 7: Delete mode selection from the Python side**

- `intj/options.py`: delete `from .torch_intf.torch_abi import TorchAccessMode`, `torch_access_mode: TorchAccessMode | None = None` (`MakeLauncherOption`) and `torch_access_mode: TorchAccessMode | None` (`MakeLauncherKwargs`).
- `intj/__init__.py`: delete the docstring line `TorchAccessMode: how generated code reads torch tensors.`, the import `from .torch_intf.torch_abi import TorchAccessMode` and `"TorchAccessMode",` in `__all__`.
- `intj/launcher.py`: delete the two docstring lines `torch_access_mode: How the module reads a tensor; None selects / automatically. See TorchAccessMode.`
- `intj/plan.py`: delete `from .torch_intf.torch_abi import TorchAccessMode`, the line `access = render_module._resolve_torch_access_mode(…)`, the `BuildPlan` field `torch_access_mode: TorchAccessMode`, `torch_access_mode=access,` in the `BuildPlan(...)` return, and the `torch_access_mode` type check in `_check_values` (`:237-242`). In the `build_plan` docstring, change "the grid; the Torch access mode; warnings;" to "the grid; the C++ toolchain; warnings;". The `UnsupportedKernel` entry under Raises becomes:
  ```
          UnsupportedKernel: The kernel or an option is outside intj's scope,
              a Triton compile hook is set, or there is no C++ compiler or
              no torch C++ headers to build with.
  ```
- `intj/render/key.py`: delete `torch_access_mode: str  # resolved TorchAccessMode value`. Replace `:153-159` with:
  ```python
      #: What the binary was compiled against: the full `torch.__version__`,
      #: since a nightly or a patch release can move what the headers declare,
      #: and torch's `_GLIBCXX_USE_CXX11_ABI`.
      torch_version: str
      cxx_abi: int
  ```
  In the `python_version` comment, "Every mode reads CPython internals" becomes "The module reads CPython internals". The `pointer_types` comment becomes `# Explicit pointer names -> live torch ScalarType codes; their compact key indices come from the table `_set_torch_abi` installs.`
- `intj/render/context.py`: delete `torch_access_mode: str` (`:200`), `torch_access_name: str` (`:233`), `torch_access_mode=key.torch_access_mode,` (`:344`) and `torch_access_name=key.torch_access_mode.upper(),` (`:372`).

- [ ] **Step 8: Make `render/module.py` and `render/build.py` C++-only**

`intj/render/module.py`. Replace the imports:

```python
from ..scalar_types import dtype_index_table, is_pointer, live_dtypes, triton_name
from .build import (
    compiler_identity,
    digest_flags,
    load,
    runtime_headers,
)
```

In the `RenderKey(...)` call, delete `torch_access_mode="",`. Replace `torch_version=None, cxx_abi=None,` with `torch_version=_torch_version(), cxx_abi=_cxx_abi(),`. The comment `# `loaded` fills in these and `compiler`, `build_flags`` becomes `# `compiler` and `build_flags` are filled in from `digest_flags` below`. Replace everything from `def loaded(mode: TorchAccessMode)` to the end of `_build_module` with the code below. Keep the `_LOADED.get(key)` call: Task 0's render-dump plugin hooks it.

```python
    flags = digest_flags(key)
    key = dataclasses.replace(
        key,
        compiler=compiler_identity(flags["language"]),
        build_flags=tuple(flags["ccflags"]),
    )
    # Without the lock two threads both compile and load, and the loser's
    # module is silently dropped. Publish only after initialization succeeds.
    with _LOAD_LOCK:
        module = _LOADED.get(key)
        if module is None:
            module = load(key, b.jit_func.__module__)
            if module._header_size() != stub._header_size():
                raise ImportError(
                    f"intj: {module.__file__} disagrees with _intj_launcher_base on the launcher "
                    "header; it was built by another intj -- delete it to rebuild"
                )
            module._set_launcher_type(stub.Launcher)
            module._set_torch_abi(dtype_index_table())
            _LOADED[key] = module
        return module
```

In the `_build_module` docstring, delete the sentences "`b.option.torch_access_mode` is what … after all." The `UnsupportedKernel:` entry becomes "The target's backend is not registered, a compile option name is unknown to it, or a build finds torch.utils.cpp_extension cannot give it torch's headers."

After `_cxx_abi`, add (no docstring: short and private):

```python
def _torch_version() -> str:
    _imports.ensure_torch_imported()
    return str(_imports.torch.__version__)
```

`_pointer_types`: the docstring becomes `"""Resolves explicit pointer names to the live torch dtype codes `dtype_index_table` maps."""`, and its generator:

```python
            ("*" + canonical, code)
            for code, dtype in live_dtypes().items()
            if (canonical := triton_name(dtype)) in wanted
```

Delete `_resolve_torch_access_mode` and `_unverified_torch_message`.

`intj/render/build.py`: delete `from ..torch_intf.torch_abi import TorchAccessMode`. Replace `digest_flags` as Task 4 left it with the code below. Task 4 dropped `-DINTJ_CACHE_*`; if it kept `-DINTJ_CACHE_INTJ`, keep that one entry right after `_headers_flag(key)`.

```python
def digest_flags(key: RenderKey) -> dict[str, Any]:
    """Returns `build_flags` without torch's include dirs: what the digest records.

    Every module is C++ against torch's headers, linked to `libc10` for the
    handful of error-path symbols `THPVariable_Unpack` pulls in.  Those are the
    reason it cannot be header-only -- torch loads libc10 `RTLD_LOCAL`, so an
    unlinked module builds fine and then fails at import with an undefined
    `throw_data_ptr_access_error`.  libtorch_cpu and libtorch_python are *not*
    needed.
    """
    libs = cxx_lib_dirs()
    assert libs is not None, "check() validated this"
    # No -falign-loops=64: measured 2026-09-27, it leaves the launch path's
    # instruction count unchanged -- the memo-hit path runs no loop -- and moves
    # rows +-1 ns either way by layout alone.
    return {
        "language": "c++",
        "include_dirs": [str(RUNTIME), str(PYTHON_INTF)],
        "library_dirs": list(libs),
        "libraries": ["c10"],
        "ccflags": [
            # triton puts its own -std=c++17 early and appends ccflags last, so
            # this wins.  torch >= 2.14 needs c++20 to compile warning-clean.
            "-std=c++20",
            "-fvisibility=hidden",
            _headers_flag(key),
            f"-D_GLIBCXX_USE_CXX11_ABI={key.cxx_abi}",
            *(f"-Wl,-rpath,{d}" for d in libs),
        ],
    }
```

Docstring edits in `build.py`:
- `cxx_toolchain`: "for the c++ mode" becomes "for a build", and "deciding the mode and keying the module need only" becomes "`check()` and keying the module need only".
- `cxx_lib_dirs`: "The access mode, and the rpath" becomes "`check()`, and the rpath". "a build then raises `CppExtensionUnavailable`, and the launcher chooses again" becomes "a build then raises `UnsupportedKernel`".
- `_headers_flag`: "`pip install -U torch` under STATIC_COMPILE" becomes "`pip install -U torch`", and "for STATIC_COMPILE, the old torch's" becomes "the old torch's".

- [ ] **Step 9: Delete the RUNTIME_SHIM and INTERPRETER readers from `intj_runtime.h`**

- `:31`: `/* CPYTHON_ACCESS_MODE.STATIC_COMPILE selects its layout by PY_VERSION_HEX. */` becomes `/* The CPython layer selects its layout by PY_VERSION_HEX. */`.
- `:192-221`. The comment and struct become:
  ```c
  /* intj reads three things off a tensor: the data pointer, the dtype (as an
   * opaque int32 discriminator) and, where the backend specializes on pointer
   * range, the storage size.  The module is C++, compiled against torch's own
   * headers, and reads them from TensorImpl and StorageImpl fields.  It calls
   * no aoti_torch_* shim and never dlopens libtorch.
   */

  #define INTJ_NDTYPES 64

  typedef struct {
    /* dtype code -> the spec key's 5-bit index, 0xFF where triton takes no such
     * dtype: what the key encodes. */
    uint8_t dtype_index[INTJ_NDTYPES];
    int ready; /* _set_torch_abi has run */
  } intj_torch_abi;
  ```
  The `intj_torch` comment ends "…one may have, and the dtype index table."
- `:283-288`: drop `#ifdef INTJ_TORCH_ACCESS_STATIC_COMPILE` / `#endif` and keep the three includes.
- `:290-298`: delete `intj_str_dtype`, `intj_str_untyped_storage`, `intj_str_nbytes`, and `intj_str_data_ptr` if Task 3 left it (its last reader is the INTERPRETER reader). The comment becomes `/* Interned names: tl.dtype's `name` for the object table, and `ptr_range` for Triton's pointer-range test.  Filled by intj_intern_names; kept for the module's lifetime. */`.
- Delete `#if defined(INTJ_TORCH_ACCESS_RUNTIME_SHIM)` through the end of the INTERPRETER `intj_read_tensor` (`:300-395`), and the line `#elif defined(INTJ_TORCH_ACCESS_STATIC_COMPILE)` (`:397`).
- The comment above `namespace intj_rob`: its first paragraph becomes "Reads torch's fields directly, with the compiler supplying their offsets." Its last sentence ends "…breaks the build.  That is the right failure: a compile error, not a wrong pointer."
- `intj_read_cxx_tensor` and `intj_read_tensor` lose the unused `const intj_torch_abi *abi` parameter and the `(void)abi;`:
  ```c
  static INTJ_ALWAYS_INLINE int intj_read_cxx_tensor(const at::Tensor &t, void **p,
                                                     int32_t *dt, int want_size,
                                                     int64_t *sz) {
  ```
  ```c
  static INTJ_ALWAYS_INLINE int intj_read_tensor(PyObject *o, void **p, int32_t *dt,
                                                 int want_size, int64_t *sz) {
    return intj_read_cxx_tensor(intj_cdata(o), p, dt, want_size, sz);
  }
  ```
  In `intj_decode_tensor_checked`, the call becomes `intj_read_tensor(o, &out->pointer, &dtype, want_size, &out->storage_nbytes)`.
- In `intj_read_cxx_tensor`, the comment at `:477-480` becomes:
  ```c
    /* torch returns null for every zero-element tensor, even one whose storage
     * is live and whose storage_offset is not zero (an empty slice at the end of
     * a buffer); so does this, since the pointer feeds the key's alignment bit.
     * Reading `numel_` rather than calling `numel()` keeps this throw-free; a
     * tensor whose impl overrides `numel()` is a known limitation -- see
     * docs/Usage.md. */
  ```
- Delete `#else #error "intj: define one INTJ_TORCH_ACCESS_…" #endif` (`:496-499`).
- `intj_intern_names` (`:516-531`) becomes:
  ```c
  /* Intern the names the object table and the pointer-range test look up.
   * Returns -1 with a python error set. */
  static inline int intj_intern_names(void) {
    intj_str_name = PyUnicode_InternFromString("name");
    intj_str_ptr_range = PyUnicode_InternFromString("ptr_range");
    intj_int32_max = PyLong_FromLong(2147483647L);
    return (intj_str_name && intj_str_ptr_range && intj_int32_max) ? 0 : -1;
  }
  ```
- Delete `intj_dtype_selfcheck` and its comment (`:533-560`).
- `intj_finish_tensor` comment (`:708`): `/* Every tensor read, a zero-element tensor's included, passes this gate. */`.

`intj/runtime/intj_thpvariable.h`. Lines 1-11 become:

```c
/* The head of torch's THPVariable, which every module reads a tensor through.
 *
 * Deliberately NOT torch/csrc/autograd/python_variable.h.  That header declares
 * the four-line struct below and nothing else intj needs, but it also pulls in
 * pybind11 -- 79% of the resulting .text, none of it reachable, and 9.5 s of
 * the 11 s build.
 *
 * Nothing checks it at load: `python -m intj.tools.cpp_detect` compiles it
 * beside torch's own declaration and fails where the two disagree.
 */
```

Delete the `INTJ_CDATA_IMPL_OFFSET` comment and both definitions (`:33-40`); `_set_torch_abi` was its only user.

- [ ] **Step 10: Rewrite the template's mode branches**

`intj/render/entry.c.jinja`:
- Delete `#define INTJ_TORCH_ACCESS_{{ torch_access_name }} 1` (`:39`).
- Replace the comment and function `intj_set_torch_abi` (`:1575-1725`) with the code below. Keep the comment starting `/* _set_torch_abi(` at column 0, directly above `intj_dlopen`: Step 24's normalizer keys on both.
  ```c
  /* _set_torch_abi(dtype_index) -- install the dtype index table.
   *
   * Nothing is written into `st->torch.abi` until the table has been checked, and
   * a configured module cannot be configured again. The method is reachable from
   * python after load, when its kernel cache may already hold entries.
   *
   * Launches read `st->torch.abi` unlocked, so on a free-threaded build this must not
   * race one.  The launcher calls it once, under its load lock, before the module
   * is reachable.
   */
  static PyObject *intj_set_torch_abi(PyObject *self, PyObject *const *args,
                                     Py_ssize_t nargs) {
    intj_state *st = (intj_state *)PyModule_GetState(self);
    if (nargs != 1) {
      PyErr_SetString(PyExc_TypeError, "intj: _set_torch_abi takes (dtype_index)");
      return NULL;
    }
    Py_ssize_t n = PyBytes_Size(args[0]);
    if (n < 0)
      return NULL;
    if (n != INTJ_NDTYPES) {
      PyErr_Format(PyExc_ValueError,
                   "intj: dtype index table must be %d bytes, got %zd",
                   INTJ_NDTYPES, n);
      return NULL;
    }
    const uint8_t *index = (const uint8_t *)PyBytes_AS_STRING(args[0]);
    /* The key gives the index five bits.  A larger one would not overflow into
     * the next parameter's byte -- it would shift the pointer code past 127 and
     * alias a scalar tag, so a float32 pointer could key as a 16-divisible
     * int64.  0xFF is the "triton does not take this dtype" sentinel. */
    for (int i = 0; i < INTJ_NDTYPES; i++)
      if (index[i] >= 32u && index[i] != 0xFFu) {
        PyErr_Format(PyExc_ValueError,
                     "intj: dtype index table[%d] is %u; the spec key has five "
                     "bits for it",
                     i, (unsigned)index[i]);
        return NULL;
      }
    if (st->torch.abi.ready) {
      PyErr_SetString(PyExc_RuntimeError, "intj: torch ABI already installed");
      return NULL;
    }
    /* checks done; commit */
    memcpy(st->torch.abi.dtype_index, index, INTJ_NDTYPES);
    st->torch.abi.ready = 1;
    Py_RETURN_NONE;
  }
  ```
- In `intj_exec`, delete `{% if torch_access_mode == 'interpreter' %}` … `{% endif %}` (`:1767-1777`).

- [ ] **Step 11: Package data and dependencies**

`pyproject.toml`:
```toml
dependencies = ["jinja2", "torch>=2.2"]
...
intj = ["runtime/*", "render/*.jinja", "python_intf/*.h"]
```
`tomli` was only for `torch_abi.py`'s TOML tables. On 3.10, `tests/test_launcher.py` still imports it, and `ci/dockerfiles/install-venv.sh` keeps installing it. Leave that file unchanged: editing it would retag every image.

- [ ] **Step 12: Smoke-check the C++-only build on the host**

The test files still import `TorchAccessMode` until Steps 13-18, so use this GPU-free probe. It builds a `no_gpu` module and decodes a CPU tensor:
```bash
mkdir -p /tmp/t5 && printf 'import triton\n\n@triton.jit\ndef k(x, n):\n    pass\n' > /tmp/t5/k5.py
PYTHONPATH=$PWD:/tmp/t5 $V/bin/python -c "
import torch, k5; from intj import make_launcher; from intj.launcher import module_of
l = make_launcher(k5.k, no_gpu=True); print(l(0, 0, 1, torch.arange(4), 3), module_of(l).__file__)"
```
Expected: `None …/k.cpython-312-x86_64-linux-gnu.so`, with `k.cpp` beside it. Before this task the same probe with `torch_access_mode=TorchAccessMode.STATIC_COMPILE` built in 2.45 s.

- [ ] **Step 13: `tests/test_launcher.py` — imports and plain keyword drops**

- Imports: delete `from intj.tools.abi_detect import probe_layout`. Replace the `from intj.torch_intf.torch_abi import (…)` block (`:80-87`) with `from intj.scalar_types import NDTYPES, dtype_code, dtype_index_table`.
- Delete the `torch_access_mode=TorchAccessMode.INTERPRETER,` (or `RUNTIME_SHIM`) keyword and change nothing else in:
  - `test_unchecked_ordinary_keeps_only_structural_checks`
  - `test_checked_ordinary_pointer_allowlist_rejects_missing_torch_dtype`
  - `test_ordinary_never_omits_pointer_range` (both calls)
  - `test_no_gpu_skips_target_driver_compile_and_launch`
  - `test_no_gpu_does_not_read_gpu_compilation_knobs`
  - `test_nonzero_grid_product_overflow_does_not_skip_decoding`
  - `test_grid_sequence_validation_and_zero_dimensions`
  - `test_annotated_effective_compile_options_and_identity` (both calls)
  - `test_newer_triton_fpsan_knob_is_baked_into_compile_options`
  - `test_annotated_scalar_matches_triton`
  - `test_annotated_null_pointer_matches_triton`
  - `test_annotated_tensor_matches_triton`
  - `test_annotated_baked_arguments_compile_without_jit_state`
  - `test_annotated_spec_key_is_never_coarser_than_triton`
  - `test_annotated_pointer_spec_key_is_never_coarser_than_triton`
  - `_recording_input_launcher`
  - `test_failed_first_call_leaves_the_launcher_unbuilt`
- Same keyword drop. The source the test reads becomes `.cpp`:
  - `test_baked_argument_preserves_float_bits`: `with_name("scalar_kernel.cpp")`.
  - `test_ndebug_reaches_the_whole_module_and_its_identity`: delete the keyword and its comment `# C, so a .c source`, and read `with_name("scalar_kernel.cpp")`. Checked on this host: a C++ module has `__assert_fail` exactly when `ndebug=False`.
  - `test_source_and_binary_are_cached_on_disk`: `make_launcher(scale, options={"num_stages": 4})` and `source = so_path.with_name("scale.cpp")`.
  - If `test_repeated_key_uses_last_lookup_before_hash` survived Tasks 2-3: drop the keyword and read `with_name("device_kernel.cpp")`.
- `test_malformed_keyword_arguments_are_rejected_when_applied`: delete the case `({"torch_access_mode": "interpreter"}, "torch_access_mode must be None or"),`.
- `test_importing_intj_imports_neither_triton_nor_torch`: delete `intj.tools.abi_detect, ` from the imported list.
- `test_readme_benchmark_matrix_runs`: the labels become `("grid=(1,)", "grid=(0,)", "decode ns", "build s")`.
- `_make_render_key`: delete `torch_access_mode="runtime_shim",`, and set `torch_version="2.14.0+rocm7.2", cxx_abi=1,`.
- Replace whatever Task 4 left of `test_render_key_tracks_cache_compiler_language` with:
  ```python
  def test_render_key_tracks_the_cxx_compiler(scalar_kernel, monkeypatch):
      keys = []

      class Captured(Exception):
          pass

      def capture(key, *rest):
          keys.append(key)
          raise Captured

      monkeypatch.setattr(render_module, "_LOADED", {})
      monkeypatch.setattr(render_module, "load", capture)
      with pytest.raises(Captured):
          module_of(make_launcher(scalar_kernel, no_gpu=True))
      assert len(keys) == 1
      assert keys[0].compiler == compiler_identity("c++")
      assert keys[0].intj_sources == render_module.intj_sources()
      assert "-fvisibility=hidden" in keys[0].build_flags
  ```

- [ ] **Step 14: `tests/test_launcher.py` — de-parametrize mode matrices**

Delete the `mode` parametrize decorator, the `mode` argument and `torch_access_mode=mode`, and make the suffix `.cpp`:
- `test_constexpr_checked_source_has_one_predicted_branch`: `.with_name("power_kernel.cpp")`, and delete the `suffix = …` line.
- `test_checked_ordinary_pointer_null_and_dtype`.
- `test_ptr_range_annotation_keys_ptr_range_as_triton`.
- `test_checked_source_has_one_predicted_branch_per_argument`: `path.with_name("scalar_kernel.cpp")`.
- `test_unannotated_key_decode_stays_direct`: `with_name("scale.cpp")`.
- `test_rendered_key_puts_every_byte_where_python_says`: delete the `suffix = (…)` expression (5 lines) and read `with_name("k.cpp")`. Keep the `key = next(…)` line: the test reads `key.nwords` and `key.params` later.

- [ ] **Step 15: `tests/test_launcher.py` — the torch-access section (`:5795-6575`)**

- Rename the section header `# ---- torch access` to `# ---- tensor reads`. Delete `ACCESS_MODES`, the `mode` fixture and the `scale_by_mode` fixture.
- `_read_corpus` docstring:
  ```
      """Tensors whose pointer, dtype and storage size a launch reads.

      The empty views matter most: `Tensor::data_ptr()` returns null for any
      zero-element tensor even when its storage is live and its storage_offset is
      not, and the reader must match it or it keys unlike Triton.
      """
  ```
- `test_every_mode_matches_triton_specialization(scale_by_mode)` becomes `test_tensor_reads_match_triton_specialization(scale_launcher)`: `launcher = scale_launcher`, and delete the unused `module = module_of(launcher)`.
- `test_launch_correctness_per_mode(scale_by_mode)` becomes `test_launch_correctness_on_views(scale_launcher)`, with `launcher = scale_launcher`.
- Delete:
  - `test_modes_agree_on_every_read`
  - `test_recorded_dtypes_match_this_torch`
  - `test_abi_file_parses_and_refuses_broken_entries`
  - `test_drifted_dtypes_refuse_the_whole_stanza`
  - `test_layout_probe_reproduces_torch`
  - `test_default_resolves_and_explicit_modes_validate`
  - `test_public_torch_access_modes`
  - `test_hardcoded_layout_matches_this_torch`
  - `test_runtime_shim_is_refused_rather_than_guessed`
  - `test_static_compile_needs_no_table`
  - `test_unconfigured_module_refuses_to_launch`
  - `test_custom_sizes_policy_tensors_are_a_known_limitation` (moves to test_runtime.py in Step 18)
- `test_dtype_code_matches_torch` (the itemsize table is gone; check the THPDtype read itself):
  ```python
  @pytest.mark.parametrize(
      "dtype_name, code",
      [("uint8", 0), ("int32", 3), ("float16", 5), ("float32", 6), ("bfloat16", 15)],
  )
  def test_dtype_code_matches_torch(dtype_name, code):
      """The THPDtype read: `at::ScalarType`, then the dtype's own name."""
      dtype = getattr(torch, dtype_name)
      assert dtype_code(dtype) == code
      name = ctypes.string_at(id(dtype) + object.__basicsize__ + 1)
      assert name == dtype_name.encode()
  ```
- `test_live_dtypes_have_no_holes`: the import becomes `from intj.scalar_types import live_dtypes`. The body is unchanged.
- `test_unsupported_dtype_is_refused_in_every_mode` becomes:
  ```python
  def test_unsupported_dtype_is_refused():
      """The dtype gate holds for an empty tensor too, which skips the pointer math.

      Under a byte code every unmapped dtype would alias every other one.
      """
      o = torch.empty(4096, device="cuda")
      launch = make_launcher(scale)
      for x in (
          torch.zeros(4, device="cuda", dtype=torch.complex64),
          torch.zeros(0, device="cuda", dtype=torch.complex64),
      ):
          with pytest.raises(RuntimeError, match="triton does not take"):
              launch.__self__.spec_key(0, x, o, 1024, 2.0, 128)
  ```
- `test_hardcoded_layout_matches_torch_headers` becomes:
  ```python
  def test_intj_thpvariable_matches_torch_headers():
      """`runtime/intj_thpvariable.h` declares THPVariable's head as torch does."""
      from intj.render.build import cxx_toolchain
      from intj.tools.cpp_detect import check

      if cxx_toolchain() is None:
          pytest.skip("no C++ compiler and torch headers")
      check()
  ```
- `test_only_static_compile_module_is_keyed_on_the_torch_version` becomes:
  ```python
  def test_module_is_keyed_on_the_torch_version(monkeypatch):
      """Compiled against torch's headers, a module gets a new digest with a new torch."""

      def digest_dir():
          return pathlib.Path(
              str(module_of(make_launcher(scale)).__file__)
          ).parent.parent.name

      before = digest_dir()
      monkeypatch.setattr(render_module, "_torch_version", lambda: "99.99.0")
      assert digest_dir() != before
  ```
- `test_a_failed_set_torch_abi_changes_nothing`: `launch = make_launcher(scale)`. Delete `good = layout_for()` / `assert good is not None`, and replace the loop with:
  ```python
      index = dtype_index_table()
      for table in (
          b"\xff" * (NDTYPES - 1),  # wrong length
          bytes([32]) + index[1:],  # an index past five bits
      ):
          with pytest.raises(ValueError):
              module._set_torch_abi(table)
          # per case, not once at the end: each rejection has its own way of
          # committing early, and one masks the next
          assert keys() == before
      # a valid all-zero table, refused only because one is installed
      with pytest.raises(RuntimeError, match="already installed"):
          module._set_torch_abi(bytes(NDTYPES))
      assert keys() == before
  ```
- `test_set_torch_abi_needs_the_dtype_index_in_every_mode` becomes:
  ```python
  def test_set_torch_abi_needs_the_dtype_index():
      """`_set_torch_abi(dtype_index)`: the one table every tensor key reads."""
      module = module_of(make_launcher(scale))
      for args in ((), (None, dtype_index_table())):
          with pytest.raises(TypeError, match="dtype_index"):
              module._set_torch_abi(*args)
      with pytest.raises(ValueError, match="dtype index table"):
          module._set_torch_abi(b"\xff" * (NDTYPES - 1))
  ```
- `test_modes_agree_on_rejecting_a_storageless_tensor` becomes `test_storageless_tensor_is_refused`, with the docstring `"""A sparse tensor has no data pointer: reading the fields must raise, not hand the kernel a null."""`. Its body is one `launch = make_launcher(scale)` plus one `pytest.raises(RuntimeError)` over `spec_key(0, sparse, o, 1024, 2.0, 128)`.
- `test_modes_agree_on_tensors_with_unusual_impls` becomes:
  ```python
  def test_tensors_with_unusual_impls():
      """Reading fields cannot see the bitfields that make torch's accessors throw.

      `storage_access_should_throw_`, `throw_on_immutable_data_ptr_` and
      `size_bytes_is_heap_allocated_` are invisible to it. In practice the impls
      carrying them belong to `Tensor` *subclasses*, which INTJ_DECODE's
      exact-type test already refuses -- this pins that reasoning.
      """
      launch = make_launcher(scale)
      o = torch.empty(1024, device="cuda")
      with torch.inference_mode():
          inference = torch.randn(1024, device="cuda")
      plain = torch.randn(1024, device="cuda")
      assert launch.__self__.spec_key(0, inference, o, 1024, 2.0, 128) == (
          launch.__self__.spec_key(0, plain, o, 1024, 2.0, 128)
      )
      launch.__self__.spec_key(0, torch.zeros(1024, device="meta"), o, 1024, 2.0, 128)

      from torch._subclasses.fake_tensor import FakeTensorMode

      with FakeTensorMode() as fake_mode:
          fake = fake_mode.from_tensor(torch.randn(1024, device="cuda"))
      with pytest.raises(TypeError):  # a subclass: refused before any read
          launch.__self__.spec_key(0, fake, o, 1024, 2.0, 128)
  ```

- [ ] **Step 16: `tests/test_launcher.py` — toolchain tests**

- `test_static_compile_on_disk_loads_without_asking_cpp_extension` becomes:
  ```python
  def test_module_on_disk_loads_without_asking_cpp_extension(tmp_path, monkeypatch):
      """A module already built loads even where cpp_extension now fails."""
      from intj.render import build

      if build.cxx_lib_dirs() is None:  # also caches the answer
          pytest.skip("no C++ compiler or torch headers")
      kernel = _kernel_from_source(tmp_path, "on_disk_kernel", "x, n")
      built = make_launcher(kernel, no_gpu=True)
      built(0, 0, (1,), 0, 1)

      def unavailable():
          raise AssertionError("asked cpp_extension for a module already on disk")

      monkeypatch.setattr(build, "cxx_toolchain", unavailable)
      monkeypatch.setattr(render_module, "_LOADED", {})
      launch = make_launcher(kernel, no_gpu=True)
      launch(0, 0, (1,), 0, 1)
      assert module_of(launch).__file__ == module_of(built).__file__
  ```
- `test_warm_first_call_skips_unneeded_imports`:
  - `built = make_launcher(kernel, no_gpu=True)`.
  - In the docstring, "the mode and the digest are decided without it" becomes "`check()` and the digest are decided without it", and ", for an automatic and an explicit request" is deleted.
  - The subprocess script becomes the code below. Task 2 removed the `intj.tuning` line; if it is still there, keep it and one more trailing `"False"`.
    ```python
        script = """
    import importlib.util
    import sys
    from intj import make_launcher
    from intj.launcher import module_of

    spec = importlib.util.spec_from_file_location("warm_kernel", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    launch = make_launcher(module.warm_kernel, no_gpu=True)
    launch(0, 0, (1,), 0, 1)
    print(module_of(launch).__file__)
    print("torch.utils.cpp_extension" in sys.modules)
    print("triton.runtime.interpreter" in sys.modules)
    """
    ```
  - The final assert becomes `assert run.stdout.split() == [path, "False", "False"]`.

- [ ] **Step 17: Small test files**

- `tests/test_launcher_object.py` and `tests/test_delayed.py`: delete `from intj.torch_intf.torch_abi import TorchAccessMode`, and set `_HOST = {"no_gpu": True}`.
- `tests/test_grid.py`: drop `TorchAccessMode` from the `from intj import …` line. In `test_cuda_grid_modes_compile_without_cuda_gpu`, delete the three `torch_access_mode=TorchAccessMode.INTERPRETER,` lines. Its `build(binary, key)` now compiles C++.
- `tests/test_python_compat.py`:
  - In `test_integer_decoder_matches_python_on_this_interpreter`, the probe no longer includes `intj_runtime.h`, which now needs torch's C++ headers. The three lines at the top of the C source become the block below. Checked on this host: it compiles as C and decodes `2**63`, `-1` and `2**100` as before.
    ```c
    #define INTJ_NWORDS 1
    #include "intj_map.h" /* INTJ_ALWAYS_INLINE and friends, as a module has them */
    #include INTJ_CPYTHON_STATIC_COMPILE_HEADER
    ```
  - In `test_host_launcher_builds_with_installed_triton`: `from intj import make_launcher`, and `launch = make_launcher(module.kernel, no_gpu=True)`.
- `tests/test_invariant_host.py`:
  - Drop `TorchAccessMode,` from the `from intj import (…)` block.
  - Delete `torch_access_mode=TorchAccessMode.RUNTIME_SHIM,` in `check`, `check_binder`, `test_pointer_refuses_what_tritons_launcher_refuses` and `test_verify_adds_no_check_to_a_triton_typed_pointer`.
  - `test_ptr_range_looks_up_twice_as_triton` and `test_ptr_range_reads_only_what_it_keys`: delete `@pytest.mark.parametrize("mode", list(TorchAccessMode))`, the `mode` argument and `torch_access_mode=mode,`.
  - In `test_ptr_range_reads_only_what_it_keys`, delete both `x.untyped_storage = _unreadable  # … as INTERPRETER calls it` lines. No reader calls `untyped_storage()` any more; `_unreadable` stays, still used by "off skips ptr_range".

- [ ] **Step 18: `tests/test_runtime.py` — one C++ module, not a mode matrix**

- Module docstring, last paragraph: "The module is C++ against torch's headers, so this needs a C++ compiler (`$CXX`, else `c++`) and torch's headers; the `built` fixture fails without them."
- Imports: replace the `intj.torch_intf.torch_abi` block with `from intj.scalar_types import NDTYPES`.
- Delete:
  - `_ABI_ENTRY`
  - `test_versioned_abi_files_are_loaded_together`
  - `test_versioned_abi_files_refuse_bad_layout_data`
  - `test_pre_release_tables_share_their_minor_file`
  - `test_abi_table_name`
  - `_running_torch`
  - `test_pre_release_torch_gets_no_release_layout`
  - `test_pre_release_torch_gets_its_exact_table`
  - `test_abi_detect_names_the_table_the_torch_is_looked_up_by`
  - `_available`, `_REQUIRED`, `_MODES`
  - `test_runtime_shim_cdata_is_header_relative`
  - `test_runtime_shim_refuses_32_bit_pointer_layout`
  - `test_runtime_shim_layout_matches_live_torch`
  - `test_runtime_shim_probe_refuses_slot_before_header`
  - `test_runtime_shim_rejects_rebased_cdata_overflow`
  - `test_runtime_shim_rejects_offset_truncation`
- `_key(mode, driver_path="")` becomes `_key(driver_path: str = "") -> RenderKey` with the docstring `"""Returns the key the `built` fixture renders and builds."""`, `module_name="rt_kernel"`, `torch_version=render_module._torch_version()` and `cxx_abi=render_module._cxx_abi()`. Delete `torch_access_mode=mode.value,` and the `static = …` line.
- `built` becomes:
  ```python
  @pytest.fixture(scope="module")
  def built(stub, stub_module, tmp_path_factory):
      """Builds the entry module against the stub driver.

      Returns:
          The loaded module, a `Stub` over the driver, and the list of values the
          compile callback was called with.
      """
      lib, lib_path = stub
      key = _key(lib_path)
      with _test_compiler():
          if build.cxx_toolchain() is None:
              pytest.fail("no C++ compiler or no torch headers: every module needs both")
          flags = build.build_flags(key)
      out = tmp_path_factory.mktemp("entry")
      src = out / "entry.cpp"
      so = out / f"{key.module_name}{sysconfig.get_config_var('EXT_SUFFIX')}"
      src.write_text(render(key))
  ```
  The `subprocess.run([...])` compile, the module load and `module._set_launcher_type(...)` stay as they are. The tail becomes:
  ```python
      compiles = []
      # every torch code its own 5-bit index; the real one comes from triton
      module._set_torch_abi(bytes(c if c < 32 else 0xFF for c in range(NDTYPES)))
      return module, Stub(lib), compiles
  ```
- `test_build_flags_add_cpp_extension_includes_to_digest_flags`, `test_triton_compile_cache_keys_on_the_headers_a_build_reads` and `test_build_refuses_where_cpp_extension_disagrees`: `_key(TorchAccessMode.STATIC_COMPILE)` becomes `_key()`.
- `test_static_compile_keys_on_the_full_torch_version` becomes:
  ```python
  @pytest.mark.parametrize(
      "version", ["2.14.0+rocm7.2", "2.14.0.dev20260804+rocm7.1", "2.14.0+cu130"]
  )
  def test_module_keys_on_the_full_torch_version(monkeypatch, version):
      """The key records torch's whole version: a patch, nightly or local build moves it."""
      monkeypatch.setattr(torch, "__version__", version)
      assert render_module._torch_version() == version
  ```
- `test_torch_abi_is_installed_once`: delete the `layout = …` line, and call `module._set_torch_abi(index)`.
- `test_list_grid_survives_concurrent_resize`: delete the `layout = …` line. In the subprocess code, the call becomes `module._set_torch_abi({bytes(c if c < 32 else 0xFF for c in range(NDTYPES))!r})`.
- `test_unreadable_tensor_names_the_argument`: delete the `if module.__name__ != "rt_interpreter": pytest.skip(…)` guard. The C++ reader raises on a sparse tensor, and `intj_note_param` wraps it the same way.
- Add after `test_unreadable_tensor_names_the_argument`:
  ```python
  def test_custom_sizes_policy_tensors_are_a_known_limitation(built, launch):
      """A nested tensor reads as empty: a null pointer.  Documented, not fixed.

      It stores `numel_ == 0` and reports `numel() == 8` through a virtual
      override; reading the field cannot see the policy bit that says so.  See
      `docs/Usage.md`.  This pins the behaviour, so that a torch change or a
      decision to start detecting these shows up here instead of silently.
      """
      _, stub, _ = built
      nested = torch.nested.nested_tensor([torch.randn(3), torch.randn(5)])
      assert nested.numel() == 8 and nested.data_ptr() != 0
      launch(0, 0, 1, nested, 5, 0, 0.0, False, 64)
      assert stub.last(5)[3][0] == 0, "expected the known-wrong null pointer"
      # mkldnn has no storage at all, and that *is* detected
      with pytest.raises(RuntimeError, match="tensor argument 'x'"):
          launch(0, 0, 1, torch.randn(4, 4).to_mkldnn(), 5, 0, 0.0, False, 64)
  ```

- [ ] **Step 19: Benchmarks**

`benchmarks/bench_launch.py`:
- Drop `TorchAccessMode,` from the `from intj import (…)` block.
- In the docstring, the `spec_key` bullet ends "…the work the zero-volume row skips, and the first build's time." Delete "Its tensor access modes only change how tensor arguments are read."
- `bench_readme`. The docstring's second paragraph becomes "Times `grid=(1,)` and `grid=(0,)` launches through both, then intj's `spec_key` and its first build." Replace `access_rows = []` through the `launcher = make_launcher(noop)` line with:
  ```python
      start = time.perf_counter_ns()
      launcher = make_launcher(noop)
      module_of(launcher)  # builds: make_launcher alone no longer does
      build_s = (time.perf_counter_ns() - start) / 1e9
      # _C_spec_key: the public spec_key adds a Python frame (~140 ns)
      decode_ns = bench(launcher.__self__._C_spec_key, (0, *args), iters, batches, sync)
  ```
  The closing table becomes:
  ```python
      print()
      print(f"{'decode ns':>11} {'build s':>10}")
      print(f"{decode_ns:11.1f} {build_s:10.2f}")
  ```

`benchmarks/bench_ffi_compare.py`:
- Drop `TorchAccessMode` from the `from intj import …` line.
- In the docstring, "times static-compile and runtime-shim INTJ launchers" becomes "times INTJ launchers".
- In the sweep, run the body of `for mode in (TorchAccessMode.STATIC_COMPILE, TorchAccessMode.RUNTIME_SHIM):` once, keeping Task 3's edit to the launcher call. Drop `torch_access_mode=mode,`, and name the case `"INTJ kernel"` instead of `f"INTJ {mode.value} kernel"`.

`tests/bench_kernel_cache.cpp:7`: delete ` -DINTJ_TORCH_ACCESS_RUNTIME_SHIM`. It includes only `intj_map.h`.

- [ ] **Step 20: CI**

- `ci/image.py`: delete `import re`, `TORCH_ABI = …`, and `MODES = (…)`. `tests()` becomes:
  ```python
  def tests(data):
      """Every cell x pinned torch whose python has a wheel: one cpu test job each."""
      out = []
      for cell in data["cells"]:
          python = cell["id"].rsplit("-py", 1)[1]
          versions = [v for v, pythons in data["torch"].items() if python in pythons]
          if not versions:
              die("no pinned torch has a wheel for %s" % cell["id"])
          image = tag(cell, "cpu")
          for v in versions:
              out.append({"id": cell["id"], "image": image, "torch": v})
      return out
  ```
- `ci/matrix.json`: delete the `"torch_skip_modes": {…},` entry (3 lines).
- `.github/workflows/ci.yml`: the comment above `test:` becomes `# Every cell x every pinned torch its python has a wheel for.`. Delete `INTJ_TEST_TORCH_MODES: ${{ matrix.cell.modes }}`.
- Check:
  ```bash
  python3 -c "import sys; sys.path.insert(0, 'ci'); import image; t = image.tests(image.load()); print(len(t), sorted(t[0]))"
  ```
  Expected: a count and `['id', 'image', 'torch']`. No network is used: `tag()` only hashes files.

- [ ] **Step 21: Docs**

- `CONCETPS.md`: replace the whole `# Access modes` section (`:1-38`) with:
  ```markdown
  # Reading tensors and scalars

  Every generated module is C++, compiled against the running interpreter's
  `Python.h` and torch's C++ headers. It reads a tensor's data pointer, dtype and
  storage size from torch's `TensorImpl` and `StorageImpl` fields, at offsets the
  compiler takes from those headers, through `runtime/intj_thpvariable.h`'s
  declaration of `THPVariable`, which `python -m intj.tools.cpp_detect` checks
  against torch's own. CPython ints and floats are read through `PY_VERSION_HEX`
  branches in `cpython_abi.h`. The module is keyed on the full torch version, so
  a torch upgrade rebuilds it.
  ```
- `AGENTS.md`:
  - `:3` becomes `Terminology is defined in [CONCETPS.md](CONCETPS.md).`
  - `:20-23` becomes: "ABI checking tools live in `intj/tools/`: `check.py` checks the CPython layer, and `cpp_detect.py` checks `runtime/intj_thpvariable.h` against Torch's C++ headers. CPython ABI definitions stay in `python_intf/`. Run tools with `python -m intj.tools.<name>`."
  - In "Rendering lives in": "a torch dtype's name)" becomes "a torch dtype's name, code and key index)".
  - `:194-198` becomes: "Only a build and `tools/cpp_detect.py` import `cpp_extension`: `cxx_lib_dirs` decides `check()`'s toolchain refusal and the digest without it wherever it can be certain. Where it then cannot import, the build raises `UnsupportedKernel`."
- `README.md`:
  - Replace `:192-219` (from "Argument decoding depends on…" to "…rebuilt when torch is upgraded.") with:
    ```markdown
    For a kernel with three tensor arguments, argument decoding plus the spec key
    takes 94 ns on the MI308X and 84 ns on the RTX 4080 SUPER (median of five
    fresh-cache runs). Every module is C++ compiled against torch's headers, which
    supply the tensor field offsets; a first build takes 2.3 s on the MI308X and
    1.4 s on the RTX 4080 SUPER, and upgrading torch rebuilds it. The module is
    compiled and cached for the exact CPython version and GIL/free-threaded build.
    ```
  - In "Install", after the paragraph ending "…Triton 3.7 requirement.", add: "Building a launcher needs a C++ compiler and torch's C++ headers, which torch's wheels ship; without either, `check()` raises `UnsupportedKernel`."
- `docs/Usage.md`:
  - In the code block, delete `TorchAccessMode, ` from the import and the `torch_access_mode=None, …` line.
  - Delete the `#### torch_access_mode` section (`:193-203`).
  - In "Build on first call", after "…and builds it.", add: "The module is C++, compiled against torch's headers, so a build needs a C++ compiler (`$CXX`, else the `g++` or `clang++` Triton finds) and a torch that ships its C++ headers (every torch wheel does); without either, `check()` and the first call raise `UnsupportedKernel` naming what is missing. A torch upgrade rebuilds every module."
  - In "Not supported", add a first bullet: "- A machine without a C++ compiler, or a torch without its C++ headers: every module is C++ against them (see [Build on first call](#build-on-first-call))."
  - `:711-713` becomes: "This is a deliberate limitation of reading the fields rather than calling the accessors, which can throw. Neither kind of tensor is a usable triton kernel argument in the first place."
  - `:724-725`: "How tensor fields are read is `torch_access_mode`'s choice; no mode calls an `aoti_torch_*` shim." becomes "Tensor fields are read from torch's `TensorImpl` and `StorageImpl`, at offsets the compiler takes from torch's headers; no `aoti_torch_*` shim is called."
  - `:809`: `<kernel>.c or .cpp` becomes `<kernel>.cpp`.
  - `:830`: "and for `STATIC_COMPILE` the full torch version" becomes "and the full torch version".
- `TODO.md`:
  - Replace the "Support non-x86-64 hosts" bullet with "- **Support non-x86-64 hosts.** Nothing has run on ARM64: run the launcher tests there. Tensor offsets come from torch's headers, so no layout needs measuring."
  - In the `noexcept` bullet, the first two sentences become "**`noexcept` at the CPython boundary.** Every module compiles as C++."
- `ci/AGENTS.md`:
  - Delete the `INTJ_TEST_TORCH_MODES` table row.
  - Replace the `matrix.json`'s `torch` bullet (`:53-62`) with: "- `matrix.json`'s `torch` pins one torch release per minor intj supports, with the pythons that have a CPU wheel for it; `image.py matrix` makes one `test-cpu` job per cell and pin."
- `intj/python_intf/AGENTS.md` (Task 6 deletes the directory; until then it must not describe removed modes):
  - `:3`: "for the binary layouts and access modes" becomes "for the binary layouts".
  - `:10-13` becomes "For the launcher API, see [Usage](../../docs/Usage.md). Tensors are read through torch's C++ headers (`runtime/intj_thpvariable.h`)."
  - `:31`: "in `intj_runtime.h`, the entry template, or `torch_intf`." becomes "in `intj_runtime.h` or the entry template."
  - `:42-47` becomes "`scalar_types.dtype_code` reads `THPDtype::scalar_type` just past `PyObject_HEAD` that way."
  - `:76`: "a `RUNTIME_SHIM` launch" becomes "a launch".
  - Delete the paragraph `:140-145`.
  - `:156-157` becomes "It needs no Torch, Triton, or GPU."
  - `:178-180` becomes "This matrix builds the module as C++ against each environment's torch headers, free-threaded builds included."
- `intj/python_intf/README.md`:
  - Delete the bullet `:7-8`.
  - `:11-16` becomes "The extension is compiled against the running interpreter's `Python.h`. `PY_VERSION_HEX` and `Py_GIL_DISABLED` select CPython-specific code at compile time. The module key includes the exact CPython version, build configuration, and extension suffix, so no binary is reused across CPython ABIs."
  - `:39-46` becomes "`Python.h` defines `PyObject_HEAD`, so the compiler knows its size as `sizeof(PyObject)`; it is part of the C++ `THPVariable` declaration in `runtime/intj_thpvariable.h`, and the compiler locates `cdata`."

- [ ] **Step 22: Grep gates**

```bash
grep -rnE "TorchAccessMode|torch_access|RUNTIME_SHIM|INTJ_TORCH_ACCESS|torch_intf|torch_abi/|abi_detect|CppExtensionUnavailable|_resolve_torch_access_mode|layout_for|itemsize_table|TensorABI|probe_layout|INTJ_TEST_TORCH_MODES|torch_skip_modes|intj_dtype_selfcheck|INTJ_CDATA_IMPL_OFFSET|intj_str_untyped_storage|\bINTERPRETER\b|(^|[^_])STATIC_COMPILE" \
  intj tests benchmarks ci .github docs/Usage.md README.md AGENTS.md CONCETPS.md TODO.md MIGRATION_GAP.md pyproject.toml \
  --exclude-dir=journals --exclude-dir=out --exclude-dir=__pycache__ --exclude-dir=render_expect
grep -rniE "access mode" \
  intj tests benchmarks ci .github docs/Usage.md README.md AGENTS.md CONCETPS.md TODO.md MIGRATION_GAP.md \
  --exclude-dir=journals --exclude-dir=out --exclude-dir=__pycache__ --exclude-dir=render_expect
grep -rnE 'with_name\(f?"[A-Za-z_{}]*\.c"\)|with_suffix\("\.c"\)|else "\.c"' tests --exclude-dir=render_expect
```
All three must print nothing. `INTJ_CPYTHON_STATIC_COMPILE_HEADER` and `cpython_static_compile_header` survive by design (Task 6). The third grep catches a test still reading a `.c` source.

- [ ] **Step 23: Types and the touched tests**

```bash
pyright --pythonpath $V/bin/python
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest -q tests/test_runtime.py tests/test_python_compat.py \
  tests/test_launcher_object.py tests/test_delayed.py tests/test_grid.py tests/test_invariant_host.py -m 'not gpu'
```
Expected: `0 errors`; all pass. Expect them to run slower than before: every `no_gpu` module is now a C++ build, about 2.4 s against about 1.3 s for C on this host.

- [ ] **Step 24: Run the verification gate (Global Constraints) with DUMP=task-5, PREV=task-4**

Gate step 4 exits 1 by design. Every module's render changes, and de-parametrized or renamed tests write their dumps under new names (`only-old`/`only-new`). Expected render result:
- **Changed in every kernel:**
  - `#define INTJ_TORCH_ACCESS_STATIC_COMPILE 1` is gone.
  - `intj_set_torch_abi` takes one argument: no layout parsing, no STATIC_COMPILE cdata check, `nargs != 1`, `args[0]`.
- **Also for kernels whose tests picked `INTERPRETER` or `RUNTIME_SHIM`:** their `#define INTJ_TORCH_ACCESS_INTERPRETER|RUNTIME_SHIM 1` and their branch of `_set_torch_abi` are gone. For INTERPRETER, so is the THPDtype self-check block in `intj_exec`.
- **Same:** nothing else. The template branched on the mode in no other place.

Check that it is exactly that. Both loops must print nothing:
```bash
norm() { grep -v '^\s*$' "$1" | sed -e '/^#define INTJ_TORCH_ACCESS_/d' \
  -e '/^\/\* _set_torch_abi(/,/^static void \*intj_dlopen/{/^static void \*intj_dlopen/!d}' \
  -e '/The one layout bet this mode makes/,/^  }$/d'; }
# same-named files: equal once the mode hunks are stripped
for f in $DUMPS/task-5/*.c; do o=$DUMPS/task-4/$(basename "$f")
  [ -f "$o" ] && ! cmp -s <(norm "$o") <(norm "$f") && echo "UNEXPECTED $f"; done
# renamed/de-parametrized tests: each new render equals some old one
declare -A seen
for f in $DUMPS/task-4/*.c; do seen[$(norm "$f" | sha256sum | cut -c1-64)]=1; done
for f in $DUMPS/task-5/*.c; do
  [ -n "${seen[$(norm "$f" | sha256sum | cut -c1-64)]}" ] || echo "UNEXPECTED $f"; done
```
Checked against the parent's own renders: with this normalizer, `test_runtime._key`'s three mode renders compare equal.

- [ ] **Step 25: Commit**

```bash
git add -A intj tests benchmarks ci .github pyproject.toml README.md AGENTS.md CONCETPS.md TODO.md docs/Usage.md
git commit -m "Keep only STATIC_COMPILE tensor access

Every module, no_gpu ones included, now compiles as C++ against torch's
headers. RUNTIME_SHIM and INTERPRETER go, with TorchAccessMode, the
torch_access_mode= keyword, mode selection, intj/torch_intf/ and its TOML
layout tables, tools/abi_detect.py, and all of tools/cpp_detect.py but the
THPVariable check. The dtype index table moves to scalar_types.py.
Without a C++ compiler or torch's headers, check() raises UnsupportedKernel
naming what is missing; CppExtensionUnavailable and the build-time
fallback go. CI drops torch_skip_modes and INTJ_TEST_TORCH_MODES.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 6: Python >= 3.10

**Notes:**
1. **Renders.** Moving `cpython_abi.h` into `runtime/` makes the header-selection macro pointless, and deleting it removes one template line, `#define INTJ_CPYTHON_STATIC_COMPILE_HEADER "cpython_abi.h"`, from every module. Every dump is then `deletions-only` (one line). To keep the dumps `same` instead, the template would have to hard-code that line and `intj_runtime.h` would have to keep `#include INTJ_CPYTHON_STATIC_COMPILE_HEADER`, a macro with only one possible value. This plan deletes the line; gate step 4 accepts `deletions-only`.
2. **Version refusal.** `python_intf/cpython_abi.py` holds the allowlist that makes `check()` refuse a CPython the header was never verified on. Today that refusal catches 3.15, which has been out since Oct 2026 and has no triton wheel yet. This plan keeps it, as `_PYTHONS` in `intj/plan.py` (3.10-3.14) with a new test, following the AGENTS.md rule "Refusals are loud and early".

**Files:**
- Delete: `intj/python_intf/__init__.py`
- Delete: `intj/python_intf/cpython_abi.py` (`_HEADERS`, `python_version`, `supported_versions`, `header_for`, `pyobject_size`)
- Delete: `intj/python_intf/AGENTS.md` (the rules that still apply move into the root `AGENTS.md`, Step 18)
- Delete: `intj/python_intf/README.md`
- Delete: `intj/tools/check.py`
- Delete: `tests/run_python_matrix.sh`
- Move: `intj/python_intf/cpython_abi.h` → `intj/runtime/cpython_abi.h` (with `git mv`), dropping the 3.8/3.9 shims (377e2fb lines 1-3, 11-13, 128-154)
- Modify: `intj/runtime/intj_runtime.h:22-36`: delete the pre-3.9 `PyMODINIT_FUNC` visibility block and the `INTJ_CPYTHON_STATIC_COMPILE_HEADER` indirection; include `"cpython_abi.h"` directly
- Modify: `intj/render/entry.c.jinja:34`: delete `#define INTJ_CPYTHON_STATIC_COMPILE_HEADER ...`
- Modify: `intj/render/context.py:203,347`: delete the `RenderContext.cpython_static_compile_header` field and the line that fills it
- Modify: `intj/render/key.py:161,166`: the comment points at `runtime/cpython_abi.h`; delete the `RenderKey.cpython_static_compile_header` field
- Modify: `intj/render/module.py:24,120,122,288-296`: delete the `cpython_abi` import and `_verified_cpython_header`; `python_version=sys.version_info[:3]`
- Modify: `intj/render/build.py:28,31-38,194,336`: delete `PYTHON_INTF`; `runtime_headers()` reads only `runtime/*.h`; `digest_flags` include dirs; stale pyright ignore
- Modify: `intj/plan.py:283` (`_checked_kernel`): the version refusal becomes `_PYTHONS` plus an inline check
- Modify: `intj/launcher_base.py:7-9,32-39,98`: the module docstring; `python_include()` without its `getattr` 3.10 branch; stale pyright ignore
- Modify: `intj/compiler.py:15,34`: `Callable` comes from `collections.abc`; delete the 3.8 comment
- Modify: `intj/specialization.py:472-484` (`_launched_int`): delete the `sys.version_info < (3, 10)` `__int__` branch
- Modify: `intj/runtime/intj_launcher_base.c:8,310-313,459-464`: drop the 3.8 `tp_traverse` and `PyType_FromSpec` branches; fix the comment
- Modify: `intj/runtime/intj_launcher_base.h:18-19`: delete the "(Moved from python_intf/cpython_abi.h ...)" line
- Modify: `intj/tools/__init__.py`: the docstring no longer lists `check`
- Modify: `pyproject.toml:5,22,28`: `requires-python = ">=3.10"`, `python_intf/*.h` removed from package-data, `pythonVersion = "3.10"`
- Modify: `ci/matrix.json`: delete the cells `alma9-py3.9`, `manylinux_2_28-py3.8` and `manylinux_2_28-py3.9`, delete `"3.8"`/`"3.9"` from the torch rows, delete every cell's `"gpu"` key
- Modify: `ci/image.py:60-64,75,168`: delete the uses of `cell["gpu"]`, since every cell gets triton and a rocm image
- Modify: `ci/dockerfiles/install-venv.sh:8-12`: install triton unconditionally
- Modify: `ci/test-cpu.sh`: delete the triton-free branch
- Modify: `tests/bench_kernel_cache.cpp:8`: delete the `-DINTJ_CPYTHON_STATIC_COMPILE_HEADER ... -I intj/python_intf` build-comment line, if Task 4 left it
- Modify: `benchmarks/bench_launch.py:169,196`, `benchmarks/bench_ffi_compare.py:190`: delete the stale `exec_module` pyright ignores
- Modify: docs: `README.md:13,31-35`, `docs/Usage.md` "Not supported", `AGENTS.md:17-23` plus a new section, `ci/AGENTS.md:27,43-47`, `TODO.md:32-39,91-93,119-121`
- Test: `tests/test_python_compat.py`: rewrite the decoder probe against `runtime/cpython_abi.h` (taking over check.py's checks); delete `importorskip("triton")`; add `test_an_unlisted_python_is_refused`
- Test: `tests/test_runtime.py`: delete `test_cpython_layer_matches_this_python` (925-933) and `test_verified_python_versions_share_one_header` (936-938); edit the import (48), `_key` (340-342) and the docstring (2-7)
- Test: `tests/test_launcher.py`: edit the import (72), `_make_render_key` (5006-5008), `test_render_rejects_mismatched_free_threaded_headers` (5134-5137), the `test_importing_intj_imports_neither_triton_nor_torch` import string (5353) and the comment at 4274
- Test: `tests/test_invariant_host.py:29,666-677`: delete `importorskip` and the `# noqa: E402`s; `launched()` keeps only the `__index__` path
- Test: `tests/test_compile_options.py:9`: delete `importorskip` and the `# noqa: E402`s
- Test: stale `exec_module` ignores in `tests/test_annotation.py:23`, `tests/test_grid.py:489`, `tests/test_invariant_host.py:602`, `tests/test_launcher.py:264,4946,5517,5986`, `tests/test_python_compat.py`

**Interfaces:**
- Consumes:
  - Task 5 deleted every `pyobject_size()` consumer outside `python_intf/`: `tools/abi_detect.py`, `torch_intf/torch_abi.py`, the RUNTIME_SHIM tests `tests/test_runtime.py:433-490,678-695`, and the layout tests `tests/test_launcher.py:6152,6331,6541`.
  - Task 5 also left `ci/image.py` without `TORCH_ABI`/`MODES`/`torch_skip_modes`, and `ci/matrix.json` without `torch_skip_modes`.
  - Task 5 dropped `tomli` from `[project] dependencies` together with its last reader, `torch_abi.py`. If it did not, drop it here: `intj/` reads no TOML. `tests/test_launcher.py:28-32` (tomllib, or tomli on 3.10) and `ci/dockerfiles/install-venv.sh`'s `"tomli; python_version < '3.11'"` stay, because the tests read `pyproject.toml` on 3.10.
  - Three 3.8/3.9 branches are already gone with earlier tasks: `heuristic.py:21,429` (`ast.Index`, Task 2), `render/deps.py:303-310` plus `tests/test_runtime.py:1767` (tarfile filters for 3.8.17/3.9.17, Task 4), and `torch_abi.py:20` (`tomllib`, Task 5).
  - Task 3 replaced `test_bound_launchers_are_fastcall_builtins`, which carried `adaptive=True  # 3.8 stubs lack it`, with `test_launchers_are_fastcall_builtins`. Its ignore reads `# adaptive= is 3.11+`, which stays true at 3.10.
  - If Task 5 left any `cpython_abi.pyobject_size()` in a test, replace it with `object.__basicsize__`.
- Produces:
  - `intj/runtime/cpython_abi.h`, included by `intj_runtime.h` as `"cpython_abi.h"`. Its C API is unchanged: `intj_as_i64`, `intj_as_int`, `INTJ_INT_TOO_BIG/I64/U64`, `INTJ_FLOAT_VALUE`, and the shims `PyErr_GetRaisedException`/`PyErr_SetRaisedException` (< 3.12) and `PyObject_GetOptionalAttr` (< 3.13).
  - `intj.plan._PYTHONS: tuple[tuple[int, int], ...] = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))`. `check()` raises `UnsupportedKernel("intj: python X.Y.Z is not supported ...")` for any other version.
  - `RenderKey` and `RenderContext` without `cpython_static_compile_header`. `RenderKey.python_version` is `sys.version_info[:3]`.
  - `intj.render.build.runtime_headers() -> bytes` covers `runtime/*.h` only.
  - Removed: `intj.render.build.PYTHON_INTF`, `intj.render.module._verified_cpython_header`, `intj.python_intf`, `intj.tools.check`.
  - For Task 7: pyright runs at 3.10, so `X | Y` evaluates at runtime and `zip(strict=True)` and `match` are available. `enum.StrEnum` (3.11) is still not, so the spec's `class Spec(str, enum.Enum)` stays as written.

- [ ] **Step 1: Write the failing refusal test**

Append to `tests/test_python_compat.py`:

```python
def test_an_unlisted_python_is_refused(monkeypatch):
    import triton

    from intj import make_launcher, plan
    from intj.errors import UnsupportedKernel

    @triton.jit
    def kernel(x):
        pass

    monkeypatch.setattr(plan, "_PYTHONS", ())
    with pytest.raises(UnsupportedKernel, match=r"python 3\.\d+\.\d+ is not supported"):
        make_launcher(kernel, no_gpu=True).__self__.check()
```

- [ ] **Step 2: Run it and see it fail**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_python_compat.py::test_an_unlisted_python_is_refused -q
```
Expected: FAILED with `AttributeError: <module 'intj.plan' ...> has no attribute '_PYTHONS'`.

- [ ] **Step 3: Move the refusal into `intj/plan.py`**

Add `import sys` after `import os` (line 13). Above `def _checked_kernel`, add:

```python
#: The CPython minors `runtime/cpython_abi.h` is tested on; another is refused
#: rather than read with a neighbour's int layout.
_PYTHONS = ((3, 10), (3, 11), (3, 12), (3, 13), (3, 14))
```

In `_checked_kernel`, before:
```python
    render_module._verified_cpython_header()  # pyright: ignore[reportPrivateUsage]  # shared ABI check
```
after:
```python
    if sys.version_info[:2] not in _PYTHONS:
        raise UnsupportedKernel(
            f"intj: python {'%d.%d.%d' % sys.version_info[:3]} is not supported "
            "(CPython 3.10 to 3.14); add it to `_PYTHONS` in intj/plan.py once "
            "tests/test_python_compat.py and tests/test_runtime.py pass on it"
        )
```

- [ ] **Step 4: Run it green**

Same command as Step 2. Expected: `1 passed`.

- [ ] **Step 5: Rewrite the CPython-layer probe in `tests/test_python_compat.py`**

Replace everything from line 1 through the end of `test_integer_decoder_matches_python_on_this_interpreter` (377e2fb lines 1-100) with the block below. It compiles `cpython_abi.h` alone, so the probe no longer depends on `intj_runtime.h`'s tensor-reader macros. It covers everything `tools/check.py` checked: every int digit and width boundary of both signs, the float reader, and the error round trip through the pre-3.12 shims. The one check it drops is `sizeof(PyObject) == object.__basicsize__`, which only RUNTIME_SHIM relied on. In `test_host_launcher_builds_with_installed_triton`, delete `pytest.importorskip("triton")` (line 104). Keep the Step 1 test at the end of the file.

```python
# pyright: standard
"""The CPython layer, `runtime/cpython_abi.h`, against the running interpreter."""

import importlib.util
import pathlib
import shutil
import subprocess
import sysconfig

import pytest

import intj
from intj import launcher_base

_PROBE = r"""
#include <Python.h>
#define INTJ_ALWAYS_INLINE inline
#define INTJ_LIKELY(x) (x)
#define INTJ_UNLIKELY(x) (x)
#include "cpython_abi.h"

static PyObject *decode(PyObject *self, PyObject *value) {
  (void)self;
  uint64_t bits = 0;
  int64_t signed_value = 0;
  int kind = intj_as_int(value, &bits);
  PyObject *bits_obj = kind == INTJ_INT_TOO_BIG ? Py_NewRef(Py_None)
      : PyLong_FromUnsignedLongLong(bits);
  PyObject *signed_obj = intj_as_i64(value, &signed_value) == 0
      ? PyLong_FromLongLong(signed_value) : Py_NewRef(Py_None);
  if (!bits_obj || !signed_obj) {
    Py_XDECREF(bits_obj);
    Py_XDECREF(signed_obj);
    return NULL;
  }
  return Py_BuildValue("iNN", kind, bits_obj, signed_obj);
}

static PyObject *float_value(PyObject *self, PyObject *value) {
  (void)self;
  return PyFloat_FromDouble(INTJ_FLOAT_VALUE(value));
}

/* the error round trip intj_note_param makes, through the pre-3.12 shims */
static PyObject *reraise(PyObject *self, PyObject *unused) {
  (void)self;
  (void)unused;
  PyErr_SetString(PyExc_ValueError, "inner");
  PyObject *exc = PyErr_GetRaisedException();
  PyErr_SetRaisedException(exc);
  return NULL;
}

static PyMethodDef methods[] = {
  {"decode", decode, METH_O, NULL},
  {"float_value", float_value, METH_O, NULL},
  {"reraise", reraise, METH_NOARGS, NULL},
  {NULL, NULL, 0, NULL}
};
static struct PyModuleDef definition = {
  PyModuleDef_HEAD_INIT, "_intj_abi_probe", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__intj_abi_probe(void) {
  return PyModule_Create(&definition);
}
"""

#: Every digit-count and width boundary the decoders branch on, both signs.
_INTS = sorted(
    {
        s * v
        for b in (0, 1, 29, 30, 31, 32, 60, 62, 63, 64, 89, 90, 100)
        for v in (2**b - 1, 2**b, 2**b + 1)
        for s in (1, -1)
    }
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is needed to test the runtime header")
    tmp = tmp_path_factory.mktemp("abi_probe")
    source = tmp / "_intj_abi_probe.c"
    source.write_text(_PROBE)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    assert isinstance(suffix, str)
    built = tmp / f"_intj_abi_probe{suffix}"
    runtime = pathlib.Path(intj.__file__).parent / "runtime"
    result = subprocess.run(
        [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{launcher_base.python_include()}",
            f"-I{runtime}",
            str(source),
            "-o",
            str(built),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    spec = importlib.util.spec_from_file_location("_intj_abi_probe", built)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", _INTS)
def test_integer_decoder_matches_python(probe, value):
    fits_i64 = -(2**63) <= value < 2**63
    kind = 1 if fits_i64 else 2 if 2**63 <= value < 2**64 else 0
    bits = value % 2**64 if kind else None
    assert probe.decode(value) == (kind, bits, value if fits_i64 else None)


@pytest.mark.parametrize("value", [0.0, -0.0, 1.5, -2.25, 1e300, float("inf")])
def test_float_reader_matches_python(probe, value):
    assert probe.float_value(value).hex() == value.hex()


def test_raised_exception_round_trips(probe):
    with pytest.raises(ValueError, match="^inner$"):
        probe.reraise()
```

- [ ] **Step 6: Run it and see it fail**

```bash
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_python_compat.py -q
```
Expected: the 80 probe tests (73 ints, 6 floats, 1 round trip) error at setup with `fatal error: cpython_abi.h: No such file or directory`. The other 2 tests pass.

- [ ] **Step 7: Move `cpython_abi.h` into `runtime/` and drop its 3.8/3.9 shims**

```bash
git mv intj/python_intf/cpython_abi.h intj/runtime/cpython_abi.h
```

In `intj/runtime/cpython_abi.h`, before (lines 1-3, 11-13):
```c
/* CPython internals for the verified 3.8 to 3.14 layouts.  PY_VERSION_HEX
 * selects the int layout at compile time.  The free-threaded lock is
 * intj_rwlock, in runtime/intj_launcher_base.h.
...
#if PY_VERSION_HEX < 0x03080000
#error "intj: unsupported CPython int layout"
#endif
```
after:
```c
/* CPython internals for the verified 3.10 to 3.14 layouts.  PY_VERSION_HEX
 * selects the int layout at compile time.  The free-threaded lock is
 * intj_rwlock, in intj_launcher_base.h.
...
#if PY_VERSION_HEX < 0x030A0000
#error "intj: needs CPython 3.10 or later"
#endif
```

Before (lines 128-154, the start of the shim block):
```c
/* Public calls the older interpreters predate. */
#if PY_VERSION_HEX < 0x030C0000
#if PY_VERSION_HEX < 0x03090000
#define PyObject_Vectorcall _PyObject_Vectorcall
static inline PyObject *PyObject_VectorcallMethod(...) { ... }
static inline PyObject *PyObject_CallMethodNoArgs(...) { ... }
#endif
#if PY_VERSION_HEX < 0x030A0000
static inline PyObject *Py_NewRef(PyObject *o) { ... }
#endif
/* Before 3.12, the error indicator is ...
```
after:
```c
/* Public calls 3.10 and 3.11 predate. */
#if PY_VERSION_HEX < 0x030C0000
/* Before 3.12, the error indicator is ...
```
Keep the `< 0x030B0000` `longintrepr.h` include, the `< 0x030C0000` int layout, the `PyErr_*RaisedException` shims and the `< 0x030D0000` `PyObject_GetOptionalAttr` alias: 3.10 and 3.11 need all of them.

- [ ] **Step 8: Include it directly from `intj_runtime.h`; drop the template define**

`intj/runtime/intj_runtime.h`, before (lines 22-37):
```c
/* C++ modules build with -fvisibility=hidden, and before 3.9 PyMODINIT_FUNC
 * does not mark the init function visible: the module would import as "does
 * not define module export function". */
#if defined(__cplusplus) && PY_VERSION_HEX < 0x03090000
#undef PyMODINIT_FUNC
#define PyMODINIT_FUNC                                                         \
  extern "C" __attribute__((visibility("default"))) PyObject *
#endif

/* CPYTHON_ACCESS_MODE.STATIC_COMPILE selects its layout by PY_VERSION_HEX. */
#ifndef INTJ_CPYTHON_STATIC_COMPILE_HEADER
#error                                                                         \
    "define INTJ_CPYTHON_STATIC_COMPILE_HEADER to a header from intj/python_intf"
#endif
#include INTJ_CPYTHON_STATIC_COMPILE_HEADER
#include "intj_launcher_base.h"
```
after:
```c
#include "cpython_abi.h" /* selects the int layout by PY_VERSION_HEX */
#include "intj_launcher_base.h"
```
`intj_map.h`, included just above, defines `INTJ_ALWAYS_INLINE`/`INTJ_LIKELY`/`INTJ_UNLIKELY` first, as `cpython_abi.h` requires.

`intj/render/entry.c.jinja`: delete line 34, `#define INTJ_CPYTHON_STATIC_COMPILE_HEADER "{{ cpython_static_compile_header }}"`.

- [ ] **Step 9: Drop the header field and the python_intf path from the render side**

- `intj/render/context.py`: delete `    cpython_static_compile_header: str` (line 203) and `            cpython_static_compile_header=key.cpython_static_compile_header,` (line 347).
- `intj/render/key.py`: delete `    cpython_static_compile_header: str  # intj/python_intf header for that version` (line 166), and change `(see intj/python_intf)` in the comment at line 161 to `(see runtime/cpython_abi.h)`.
- `intj/render/module.py`:
  - delete `from ..python_intf import cpython_abi` (line 24) and add `import sys` before `import sysconfig`;
  - in the `RenderKey(...)` call, change `python_version=cpython_abi.python_version(),` to `python_version=sys.version_info[:3],` and delete `cpython_static_compile_header=_verified_cpython_header(),` (lines 120, 122);
  - delete `def _verified_cpython_header` (lines 288-296).
- `intj/render/build.py`: delete `PYTHON_INTF = ...` (line 28).

  `runtime_headers`, before:
  ```python
  def runtime_headers() -> bytes:
      """Returns every header the rendered module can include, concatenated.

      That is the runtime's own headers, and the CPython layer `intj_runtime.h`
      includes from `python_intf/`.
      """
      headers = [*sorted(RUNTIME.glob("*.h")), *sorted(PYTHON_INTF.glob("*.h"))]
      return b"".join(p.read_bytes() for p in headers)
  ```
  after:
  ```python
  def runtime_headers() -> bytes:
      """Returns every header the rendered module can include, concatenated."""
      return b"".join(p.read_bytes() for p in sorted(RUNTIME.glob("*.h")))
  ```
  `_headers_flag` and the `runtime_header` key field both hash this. Each therefore still covers `cpython_abi.h`, now as one of the `runtime/` headers.

  In `digest_flags`, change `"include_dirs": [str(RUNTIME), str(PYTHON_INTF)],` (as Task 4 left it, after dropping `*key.cache_include_dirs`) to `"include_dirs": [str(RUNTIME)],`.

- [ ] **Step 10: Run the probe and the render-key tests green**

```bash
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_python_compat.py -q
```
Expected: `82 passed`.

- [ ] **Step 11: Delete the rest of the ABI layer and the matrix script**

```bash
git rm intj/python_intf/__init__.py intj/python_intf/cpython_abi.py \
  intj/python_intf/AGENTS.md intj/python_intf/README.md \
  intj/tools/check.py tests/run_python_matrix.sh
rm -rf intj/python_intf   # leftover __pycache__ would import as a namespace package
```

Replace `intj/tools/__init__.py`'s docstring (the file's whole content) with:
```python
"""Checks intj's binary interface against Torch.

Modules:
    cpp_detect: checks the THPVariable layout against Torch's C++ headers.

Run it with `python -m intj.tools.cpp_detect`.
"""
```

- [ ] **Step 12: Edit the tests that read `cpython_abi`**

`tests/test_runtime.py`:
- Delete `from intj.python_intf import cpython_abi` (line 48).
- In `_key`, before (lines 340-342):
  ```python
          python_version=cpython_abi.python_version(),
          free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
          cpython_static_compile_header=cpython_abi.header_for() or "",
  ```
  after:
  ```python
          python_version=sys.version_info[:3],
          free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
  ```
- Delete `test_cpython_layer_matches_this_python` (lines 925-933) and `test_verified_python_versions_share_one_header` (936-938). `test_python_compat.py`'s probe replaces them.
- In the module docstring, before (lines 4-7):
  ```
  Builds the real `entry.c.jinja` render with the system compiler against a stub
  driver that records each launch, so it runs on any CPython intj supports, with
  nothing but torch installed.  That is what makes the python-version matrix
  testable: triton 3.8 has no wheel below 3.10.  See `tests/run_python_matrix.sh`.
  ```
  after:
  ```
  Builds the real `entry.c.jinja` render with the system compiler against a stub
  driver that records each launch, with nothing but torch installed: importing
  triton would turn a free-threaded build's GIL back on, which
  `test_gil_stays_off_on_a_free_threaded_build` checks.
  ```

`tests/test_launcher.py`:
- Delete `from intj.python_intf import cpython_abi` (line 72).
- In `_make_render_key`, make the same before/after edit as in `test_runtime.py`'s `_key` (lines 5006-5008).
- In `test_render_rejects_mismatched_free_threaded_headers`, before:
  ```python
      key = _make_render_key(
          python_version=cpython_abi.python_version(),
          cpython_static_compile_header=cpython_abi.header_for() or "",
          free_threaded=not bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
      )
  ```
  after:
  ```python
      key = _make_render_key(
          python_version=sys.version_info[:3],
          free_threaded=not bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
      )
  ```
- In `test_importing_intj_imports_neither_triton_nor_torch` (line 5353), delete `intj.tools.check, ` from the `import` string, which leaves `"import sys, intj, intj.grid, intj.tools.cpp_detect; "`.
- In the comment at line 4274, change `(3.8-3.14,` to `(3.10-3.14,`.

- [ ] **Step 13: Drop the remaining 3.8/3.9 branches in `intj/`**

`intj/runtime/intj_launcher_base.c`:
- Line 8: change `(tests/test_runtime.py pins it, 3.8 to 3.14t)` to `(tests/test_runtime.py pins it in every CI cell)`.
- `intj_launcher_base_traverse`, before:
  ```c
    intj_launcher *h = (intj_launcher *)self;
  #if PY_VERSION_HEX < 0x03090000
    /* 3.8's subtype_traverse visits a Python subclass's type itself */
    if (Py_TYPE(self)->tp_traverse == intj_launcher_base_traverse)
  #endif
      Py_VISIT(Py_TYPE(self));
  ```
  after:
  ```c
    intj_launcher *h = (intj_launcher *)self;
    Py_VISIT(Py_TYPE(self));
  ```
- `intj_launcher_base_exec`, before:
  ```c
  #if PY_VERSION_HEX >= 0x03090000
    st->type = (PyTypeObject *)PyType_FromModuleAndSpec(
        m, &intj_launcher_base_spec, NULL);
  #else
    st->type = (PyTypeObject *)PyType_FromSpec(&intj_launcher_base_spec);
  #endif
  ```
  after:
  ```c
    st->type = (PyTypeObject *)PyType_FromModuleAndSpec(
        m, &intj_launcher_base_spec, NULL);
  ```

`intj/runtime/intj_launcher_base.h` lines 18-19, before:
```c
 * build pays nothing.  CPython's own rwlock is private, hence pthread.
 * (Moved from python_intf/cpython_abi.h: it is not a CPython internal.) */
```
after:
```c
 * build pays nothing.  CPython's own rwlock is private, hence pthread. */
```

`intj/specialization.py`, `_launched_int`, before:
```python
    # What a Triton-typed integer launches, which its C decode converts with
    # PyLong_AsLongLong (or PyLong_AsUnsignedLongLong, which takes ints only):
    # an int's own value, else `__index__`'s, or before Python 3.10 `__int__`'s
    # for a type without `__index__`. A bool stays a bool: neither Triton nor
    # the key derives a fact from it.
    if value is None or type(value) is bool or type(value) is int:
        return value
    if isinstance(value, int):
        return int.__index__(value)
    if sys.version_info < (3, 10) and not hasattr(type(value), "__index__"):
        return int(cast(Any, value))
    return operator.index(cast(Any, value))
```
after:
```python
    # What a Triton-typed integer launches, which its C decode converts with
    # PyLong_AsLongLong (or PyLong_AsUnsignedLongLong, which takes ints only):
    # an int's own value, else `__index__`'s. A bool stays a bool: neither
    # Triton nor the key derives a fact from it.
    if value is None or type(value) is bool or type(value) is int:
        return value
    if isinstance(value, int):
        return int.__index__(value)
    return operator.index(cast(Any, value))
```
`sys` stays imported, because line 321 uses it.

`intj/compiler.py`:
- Change `from collections.abc import Mapping, MutableMapping, Sequence` / `from typing import TYPE_CHECKING, Any, Callable` to `from collections.abc import Callable, Mapping, MutableMapping, Sequence` / `from typing import TYPE_CHECKING, Any`.
- Delete `# This runtime alias needs typing.Callable on Python 3.8.` (line 34).

`intj/launcher_base.py`, `python_include`, before:
```python
    get_scheme = getattr(sysconfig, "get_default_scheme", None)  # 3.10+
    scheme = get_scheme() if get_scheme is not None else None
    if scheme == "posix_local":
        scheme = "posix_prefix"
    paths = sysconfig.get_paths(scheme=scheme) if scheme else sysconfig.get_paths()
    return paths["include"]
```
after:
```python
    scheme = sysconfig.get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    return sysconfig.get_paths(scheme=scheme)["include"]
```
In the module docstring (lines 8-9), change `No triton here: the Python-version matrix (tests/run_python_matrix.sh) loads it on interpreters triton skips.` to `No triton here: tests/test_runtime.py loads it without triton, which would turn a free-threaded build's GIL back on.`

`tests/test_invariant_host.py`, `launched()` (lines 666-677), before:
```python
    A Triton-typed integer is converted as its C decode does (`__index__`, or
    `__int__` before Python 3.10). Triton's binder specializes a 0-dim tensor
    ...
        return (
            operator.index(value) if hasattr(type(value), "__index__") else int(value)
        )
```
after:
```python
    A Triton-typed integer is converted as its C decode does (`__index__`).
    Triton's binder specializes a 0-dim tensor
    ...
        return operator.index(value)
```
Only arguments intj accepted reach `launched()`. From 3.10 on, intj's decode takes nothing without `__index__`, so the `int()` arm is dead.

- [ ] **Step 14: Raise the floor in `pyproject.toml`; strip stale pyright ignores**

- `requires-python = ">=3.8"` → `requires-python = ">=3.10"`.
- `pythonVersion = "3.8"` → `pythonVersion = "3.10"`.
- `package-data`: `intj = ["runtime/*", "render/*.jinja"]`. Task 5 removed the toml entry. `runtime/*` ships `cpython_abi.h`.

The 3.10 stubs type `ModuleSpec.loader.exec_module`; checked: these ignores are unnecessary at 3.10, and pyright reports 0 errors without them.
```bash
git grep -l -E 'exec_module\([a-z_]+\)  # pyright: ignore\[reportAttributeAccessIssue\]  # (3\.8 stubs lack it|Loader stubs lack exec_module)$' -- intj tests benchmarks \
  | xargs sed -i -E 's/(exec_module\([a-z_]+\))  # pyright: ignore\[reportAttributeAccessIssue\]  # (3\.8 stubs lack it|Loader stubs lack exec_module)$/\1/'
```
If Task 4 left `tests/bench_kernel_cache.cpp:8`'s line ` *       -DINTJ_CPYTHON_STATIC_COMPILE_HEADER='"cpython_abi.h"' -I intj/python_intf \`, delete it. The file includes only `intj_map.h`.

- [ ] **Step 15: CI: drop the py3.8/py3.9 cells and the triton-free paths**

`ci/matrix.json` becomes the following. Task 5 already removed `torch_skip_modes`.
```json
{
  "primary": "ubuntu24.04-py3.12",
  "torch": {
    "2.2.2": ["3.10", "3.11", "3.12"],
    "2.3.1": ["3.10", "3.11", "3.12"],
    "2.4.1": ["3.10", "3.11", "3.12"],
    "2.5.1": ["3.10", "3.11", "3.12", "3.13"],
    "2.6.0": ["3.10", "3.11", "3.12", "3.13", "3.13t"],
    "2.7.1": ["3.10", "3.11", "3.12", "3.13", "3.13t"],
    "2.8.0": ["3.10", "3.11", "3.12", "3.13", "3.13t"],
    "2.9.1": ["3.10", "3.11", "3.12", "3.13", "3.14", "3.14t"],
    "2.10.0": ["3.10", "3.11", "3.12", "3.13", "3.13t", "3.14", "3.14t"],
    "2.11.0": ["3.10", "3.11", "3.12", "3.13", "3.13t", "3.14", "3.14t"],
    "2.12.1": ["3.10", "3.11", "3.12", "3.13", "3.14", "3.14t"],
    "2.13.0": ["3.10", "3.11", "3.12", "3.13", "3.14", "3.14t", "3.15", "3.15t"],
    "2.14.1": ["3.10", "3.11", "3.12", "3.13", "3.14", "3.14t", "3.15", "3.15t"]
  },
  "cells": [
    {"id": "ubuntu22.04-py3.10", "dockerfile": "deb.Dockerfile", "base": "ubuntu:22.04", "py_pkgs": "python3.10 python3.10-dev python3.10-venv", "py_ensure": "", "py_bin": "/usr/bin/python3.10"},
    {"id": "ubuntu24.04-py3.12", "dockerfile": "deb.Dockerfile", "base": "ubuntu:24.04", "py_pkgs": "python3.12 python3.12-dev python3.12-venv", "py_ensure": "", "py_bin": "/usr/bin/python3.12"},
    {"id": "ubuntu26.04-py3.14", "dockerfile": "deb.Dockerfile", "base": "ubuntu:26.04", "py_pkgs": "python3.14 python3.14-dev python3.14-venv", "py_ensure": "", "py_bin": "/usr/bin/python3.14"},
    {"id": "debian12-py3.11", "dockerfile": "deb.Dockerfile", "base": "debian:12", "py_pkgs": "python3.11 python3.11-dev python3.11-venv", "py_ensure": "", "py_bin": "/usr/bin/python3.11"},
    {"id": "alma9-py3.11", "dockerfile": "rhel.Dockerfile", "base": "almalinux:9", "py_pkgs": "python3.11 python3.11-devel", "py_ensure": "", "py_bin": "/usr/bin/python3.11"},
    {"id": "alma9-py3.12", "dockerfile": "rhel.Dockerfile", "base": "almalinux:9", "py_pkgs": "python3.12 python3.12-devel", "py_ensure": "", "py_bin": "/usr/bin/python3.12"},
    {"id": "manylinux_2_28-py3.10", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp310-cp310", "py_bin": "/opt/python/cp310-cp310/bin/python"},
    {"id": "manylinux_2_28-py3.11", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp311-cp311", "py_bin": "/opt/python/cp311-cp311/bin/python"},
    {"id": "manylinux_2_28-py3.12", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp312-cp312", "py_bin": "/opt/python/cp312-cp312/bin/python"},
    {"id": "manylinux_2_28-py3.13", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp313-cp313", "py_bin": "/opt/python/cp313-cp313/bin/python"},
    {"id": "manylinux_2_28-py3.14", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp314-cp314", "py_bin": "/opt/python/cp314-cp314/bin/python"},
    {"id": "manylinux_2_28-py3.14t", "dockerfile": "rhel.Dockerfile", "base": "quay.io/pypa/manylinux_2_28_x86_64", "py_pkgs": "", "py_ensure": "cp314-cp314t", "py_bin": "/opt/python/cp314-cp314t/bin/python"}
  ]
}
```

`ci/image.py`:
- In `selected()`, delete the `if flavor == "rocm" and not cell["gpu"]: die(...)` block (lines 60-64).
- In `build()`, change `"TRITON": PINS["triton"] if cell["gpu"] else "",` to `"TRITON": PINS["triton"],`.
- In `matrix()`, change `"rocm": [{"id": c["id"], "image": tag(c, "rocm")} for c in cells if c["gpu"]],` to `"rocm": [{"id": c["id"], "image": tag(c, "rocm")} for c in cells],`.

`ci/dockerfiles/install-venv.sh`, before:
```sh
"$pip" install --index-url "$TORCH_INDEX" torch
if [ -n "$TRITON" ]; then
  # torch's own triton build (pytorch-triton-rocm) is older than intj needs.
  "$pip" uninstall -y triton pytorch-triton-rocm || true
  "$pip" install "triton==$TRITON"
fi
```
after:
```sh
"$pip" install --index-url "$TORCH_INDEX" torch
# torch's own triton build (pytorch-triton-rocm) is older than intj needs.
"$pip" uninstall -y triton pytorch-triton-rocm || true
"$pip" install "triton==$TRITON"
```

`ci/test-cpu.sh` becomes the following. The second `run` list is the `tests+=(...)` list Tasks 1-5 left, plus `test_python_compat.py`.
```bash
# Every test that needs no GPU: the files below, minus tests marked `gpu`
# (ci/AGENTS.md).
. "$(dirname "$0")/env.sh"
run() { py -m pytest -q -p no:cacheprovider -m 'not gpu' "${@/#/$ROOT/tests/}"; }
# Apart: importing triton turns the GIL back on, and test_runtime.py checks
# that a free-threaded build keeps it off.
run test_runtime.py test_scalar_types.py
run test_annotation.py test_compile_options.py test_delayed.py test_grid.py \
  test_invariant_host.py test_launcher_object.py test_python_compat.py
```

Every cell now has triton, so the triton guards go:
```bash
sed -i -e '/^pytest.importorskip("triton")$/{N;d}' -e 's/  # noqa: E402$//' tests/test_compile_options.py tests/test_invariant_host.py
```
`{N;d}` also deletes the blank line that follows each guard. `test_python_compat.py`'s guard went in Step 5. Check the matrix still expands:
```bash
python3 -c 'import sys; sys.path.insert(0, "ci"); import image; d = image.load(); print(len(d["cells"]), len(image.tests(d)))'
```
Expected: `12 132`. Before this task: 15 cells, 149 test jobs.

- [ ] **Step 16: Types and the touched tests**

Collecting `test_launcher.py` queries the GPU, so hold a GPU lock (`locking-gpus` skill) for the last command.

```bash
pyright --pythonpath $V/bin/python
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_runtime.py tests/test_python_compat.py \
  tests/test_invariant_host.py tests/test_compile_options.py -q -m 'not gpu'
PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_launcher.py -q \
  -k 'render_key or free_threaded or importing_intj or value_types'
```
Expected: `0 errors`; all pass.

- [ ] **Step 17: Grep gate**

```bash
P='-- intj tests benchmarks ci docs/Usage.md README.md AGENTS.md MIGRATION_GAP.md TODO.md CONCETPS.md pyproject.toml .github :!benchmarks/journals :!tests/render_expect'
git grep -n -E 'python_intf|cpython_abi\.py|header_for|_verified_cpython_header|cpython_static_compile_header|INTJ_CPYTHON_STATIC_COMPILE_HEADER|PYTHON_INTF|pyobject_size|tools\.check|tools/check|run_python_matrix' $P
git grep -n -E 'PY_VERSION_HEX (<|>=) 0x030[89]|3\.8 stubs|Loader stubs lack|py3\.[89]\b|python3\.[89]\b|python3[89]\b|cp3[89]-|"3\.[89]"|>=3\.8|Python 3\.8|3\.8\+|3\.8 to|3\.8-3|3\.8–|3\.8 and 3\.9|before 3\.(9|10)\b|version_info < \(3, 10\)|`__int__` before|get_default_scheme", None|"gpu":|cell\["gpu"\]|triton-free|typing\.Callable on|importorskip\("triton"\)' $P
```
Expected: both print nothing.

- [ ] **Step 18: Docs**

`README.md`:
- Line 13: change `The base package supports Python 3.8+; launching kernels requires Triton 3.7+.` to `intj supports CPython 3.10 to 3.14 and refuses any other at `check()`; launching kernels requires Triton 3.7+.`
- Lines 31-35, rewrite as:
  ```
  On x86-64 Linux, Triton 3.8 wheels are available for CPython 3.10–3.14 with
  the GIL and free-threaded 3.14, but not free-threaded 3.13. On that build,
  `python -m pip install .` installs the base package. Torch may bring in an
  older Triton as a dependency; that does not satisfy the launcher's Triton 3.7
  requirement.
  ```

`docs/Usage.md`, "## Not supported": insert after the `TRITON_INTERPRET=1` bullet:
```
- CPython other than 3.10 to 3.14 (`_PYTHONS` in `intj/plan.py`): the launch
  path reads CPython's int and float objects directly (`runtime/cpython_abi.h`),
  so a version it was not tested on is refused rather than read with a
  neighbour's layout.
```

`AGENTS.md`: replace lines 17-23 (as Task 5 left them; drop every `check.py` / `python_intf/` mention) with:
```
`intj/runtime/` also holds the launcher runtime itself: `intj_runtime.h`, the helpers
included by every rendered module, and `cpython_abi.h`, the CPython layer it includes.

`intj/tools/cpp_detect.py` checks the THPVariable layout against Torch's C++
headers: `python -m intj.tools.cpp_detect`.
```
Insert a new section before `## Refusals are loud and early`. It carries the rules from `python_intf/AGENTS.md` that still apply:
```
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
The publication order (`_init` release-stores `state`, then the shim the
entry) is untested on non-TSO hosts.
```

`ci/AGENTS.md`:
- Line 27: change to `| `test-cpu` | GPU-free tests: the files `test-cpu.sh` lists, minus tests marked `gpu` |`.
- Rules, lines 43-47, as Task 2 left them. Replace with:
  ```
  - A test that needs a GPU, in a file `test-cpu.sh` lists, is marked
    `@pytest.mark.gpu`. A new GPU-free test file goes in that list.
    `test_launcher.py` stays out: collecting it queries the GPU (`knob_helpers`).
  - Every cell's python has a wheel of the pinned triton: each cell installs it
    and gets a rocm image. A python without one gets no cell.
  ```

`TODO.md`:
- Replace the bullet `**The triton half below 3.10.**` (lines 32-39) with:
  ```
  - **CPython 3.15.** Every triton intj accepts (`triton>=3.7`) requires
    `<3.15`, and `check()` refuses 3.15 (`_PYTHONS` in `intj/plan.py`), so the
    3.15/3.15t torch pins in `ci/matrix.json` have no cell. Add it once triton
    ships a wheel and `tests/test_python_compat.py` and `tests/test_runtime.py`
    pass on its default and free-threaded builds.
  ```
- Lines 91-93: change `CPython 3.10+ compiles a call site` to `CPython compiles a call site`, and delete ` (3.8 and 3.9 do not)`.
- Line 121: change `passes `intj/tools/check.py`.` to `passes `tests/test_python_compat.py`.`

Leave `MIGRATION_GAP.md` alone: "Free-threaded builds with Triton installed" is still untested. Leave `CONCETPS.md` alone too: its bare `cpython_abi.h` still names the file. `benchmarks/` needs no doc change.

- [ ] **Step 19: Run the verification gate (Global Constraints) with DUMP=task-6, PREV=task-5**

Expected render-dump result: `deletions-only=<every file>`, with no `same`, `changed`, `only-old` or `only-new`. Every module, `no_gpu` and GPU alike, loses exactly the line `#define INTJ_CPYTHON_STATIC_COMPILE_HEADER "cpython_abi.h"` (Note 1 above). The tests deleted here rendered nothing through `_LOADED`: `check()` and the old probe compiled the header by hand. The new refusal test is refused before any render. Confirm that this one line is the whole difference:
```bash
for f in $DUMPS/task-6/*.c; do diff <(grep -v '^\s*$' $DUMPS/task-5/${f##*/}) <(grep -v '^\s*$' $f); done \
  | grep '^[<>]' | sort | uniq -c
```
Expected: a single line `<N> < #define INTJ_CPYTHON_STATIC_COMPILE_HEADER "cpython_abi.h"`, where N is the file count. The 3.8/3.9 branches all live in headers, not the template, and were compiled out on 3.12, so the binaries do not change.

- [ ] **Step 20: Commit**

```bash
git add -A intj tests ci benchmarks pyproject.toml README.md docs/Usage.md AGENTS.md ci/AGENTS.md TODO.md
git commit -m "refactor!: require Python 3.10; drop the CPython ABI layer

cpython_abi.h moves to intj/runtime/ and intj_runtime.h includes it
directly; python_intf/ (the header table and its RenderKey field) and
tools/check.py go, with every 3.8/3.9 branch. check() still refuses an
untested CPython, now through plan._PYTHONS (3.10-3.14), and
tests/test_python_compat.py takes over check.py's int, float and
exception checks. CI loses the py3.8/py3.9 cells, the triton-free test
branch, tests/run_python_matrix.sh and the per-cell gpu flag.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 7: Annotation redesign: `Arg`, `Spec` (RUNTIME/ASSUME/NEVER), `ONE`/`DIV16`/`RANGE32`, `annotations=`, `spec_default`

**Fact representation.** `ONE`, `DIV16` and `RANGE32` are members of
`class Fact(str, enum.Enum)` in `intj/annotation.py`:

```python
ONE = "equal_to_one"
DIV16 = "aligned_16"
RANGE32 = "pointer_range_32"
```

- Each value is the `CanonicalAnnotation` field and the `fact_applies` name
  for that fact.
- `intj` exports the three members. The class itself is reachable only as
  `intj.annotation.Fact`, because the spec drops the `Fact` export.
- `FACT_NAMES = tuple(f.value for f in Fact)` holds plain `str`s, and only
  those reach `RenderKey`/`RenderContext`.
- `Spec(str, enum.Enum)` (`RUNTIME="runtime"`, `ASSUME="assume"`,
  `NEVER="never"`) is reachable as `intj.annotation.Spec`.
- `Arg.spec` accepts any mapping (or the pair tuple). It is stored as a tuple
  of `(Fact, Spec)` pairs in `Fact` order, so `Arg` is a hashable value:

  ```python
  Arg(spec={DIV16: ASSUME, ONE: NEVER}).spec == ((ONE, NEVER), (DIV16, ASSUME))
  ```

**Files:**
- Modify: `intj/annotation.py`.
  - Delete `Fact`, `EqualTo`, `Aligned`, `PointerRange`, `_checked_facts` (29-72).
  - Delete `SpecializationPolicy`, `_Auto`, `_Never`, `Assume`, `Exactly`,
    `AUTO`, `NEVER` (75-141).
  - Delete `Annotation`, `Argument`, `Constexpr` (172-257).
  - Add `Spec`, `Fact`, `RUNTIME`/`ASSUME`/`NEVER`/`ONE`/`DIV16`/`RANGE32`,
    `FACT_NAMES`, `_FACT_AMOUNTS`, `_spec_items` and `Arg`.
  - `CanonicalAnnotation` (298-340): the three fact fields become `Spec`;
    delete `tensor_only` and `none_ok`.
  - `_tensor_annotation` (399-428) becomes `_is_tensor_hint`.
  - Delete `_annotation_source` (431-448), `_merge_field` (451-475),
    `_FACT_CLASSES` and `_specialization_modes` (478-512), `_assumed` and
    `_never` (558-568).
  - `_canonical_types` (548-555) drops `AUTO`.
  - `_merge_annotations` (571-847) is replaced by `resolve_annotations`,
    `_resolve_param`, `_check_signature_hint`, `_fixed_facts`, `_baked_types`
    and `_resolve_modes`.
  - Keep `__getattr__`, `CacheKeyField`, `ResolvedParam`, `canonical_value`,
    `_type_name`, `_normalize_type_field`, `_TENSOR_NAMES` and
    `_OPTIONAL_TENSOR_NAMES` unchanged. Keep `DeviceBinding` only if Task 3
    kept it.
- Modify: `intj/specialization.py`.
  - Mode comparisons at 59 (`_cache_key_fields`), 302 (`_TensorRange.__init__`)
    and 376-429 (`compiler_input`).
  - Docstrings at 286-296 (`_TensorRange`) and 341-352 (`compiler_input`).
  - Import `Spec`.
- Modify: `intj/render/context.py`.
  - Mode comparisons at 310 (`ranged`), 430-432 (`_needs_generic_decode`),
    574-575 (`range_check`), 610-613 (`one_code`, `one_tests_value`,
    `align_code`, `range_code`) and 694-695 (`_checks`).
  - Delete `ParamView.tensor_only`/`none_ok` (103-104), their arguments
    (585-586) and the `_decoder` `"tensor"` branch (640-641).
  - Remove `"tensor"` from the `decoder` docstring list (97-100).
- Modify: `intj/render/entry.c.jinja`.
  - Delete the `{% if p.tensor_only %}` ... `{% else %}` / `{% endif %}` arms
    of `decode_auto_argument` (265-275, 309), keeping the else body.
  - Delete the `{% elif p.decoder == 'tensor' %}` branch (406-410).
- Modify: `intj/runtime/intj_runtime.h`.
  - Delete `intj_not_a_tensor` (724-731) and `intj_decode_tensor` (784-798).
  - The comment at 733 now says `Arg(ptr_range=True)`.
- Modify: `intj/plan.py`.
  - Imports (19-25).
  - `_check_values`: the `mappings` entry (222-231), plus the new `annotations`
    value and `spec_default` checks.
  - `_annotate` (296-313).
  - `_baked_options` (333-356).
  - `_mark_dynamic` message (374).
- Modify: `intj/options.py`.
  - `MakeLauncherOption.extra_annotation` (35) becomes `annotations` and
    `spec_default`.
  - `MakeLauncherKwargs` (69).
  - `__post_init__` snapshot list (48).
- Modify: `intj/launcher.py`: `make_launcher` docstring (440-441, 465-467).
- Modify: `intj/__init__.py`: docstring, imports and `__all__`.
- No change:
  - `intj/compiler.py` reads no mode, only `annotation.baked_value` and
    `.dynamic`.
  - `intj/scalar_types.py`: `fact_applies(name, fact)` takes the field names,
    which are the `Fact` values.
- Test: `tests/test_annotation.py`.
  - Add the new-behavior tests (Step 1).
  - Delete the tests of removed API (Step 2).
  - Migrate the rest (Step 3).
- Test: `tests/test_invariant_host.py`.
  - Add binder cases `untyped_dns` and `spec_default_never`, which are the
    mutation proof.
  - Migrate `_POLICIES`, `check`, `check_binder` and the ptr-range tests.
- Test: `tests/test_launcher.py`.
  - Migrate per the table.
  - Replace `test_tensor_annotated_param_takes_only_a_tensor` and
    `test_optional_tensor_param_takes_a_tensor_or_none` with
    `test_tensor_hints_are_ignored_at_launch`.
- Test: `tests/test_runtime.py`: `_AUTO`/`_NEVER` construction (229-232).
- Test: `tests/test_grid.py`, `tests/test_delayed.py`,
  `tests/test_launcher_object.py` and `tests/test_return_compiled.py`: whatever
  Task 3 left using the old names.
- Modify: `benchmarks/bench_launch.py` (`main`, 220-345) and
  `benchmarks/bench_ffi_compare.py` (30, 190-200, 284-292).
- Docs: `docs/Usage.md`, `README.md` and `AGENTS.md` (Step 22).

**Interfaces:**
- Consumes:
  - Task 2 removed `CanonicalAnnotation.tuned` and `.exact_key`, `plan_tuning`,
    and the `chain` argument of `plan._annotate`.
  - Task 3 removed `BindValue`, `CanonicalAnnotation.bind_value`, the bound
    decoders and checks in `context.py`, the bound-pointer branch of
    `plan._warn_unverifiable`, and every bind test.
  - Task 5 removed `TorchAccessMode`, so no test or benchmark passes
    `torch_access_mode`. `check()` needs a C++ compiler and torch headers,
    which a `spec_key` call builds against.
  - Task 6: Python >= 3.10, for `dataclass(kw_only=True)` and `types.UnionType`.
  - Task 0: the `$INTJ_RENDER_DUMP` plugin `tests/render_dump.py`.
- Produces:
  - `intj.Arg(*, type=UNSET, spec=(), value=UNSET, ptr_range=False, power_of_two_or_zero=False)`,
    a frozen, keyword-only, hashable dataclass.
  - `intj.RUNTIME`, `intj.ASSUME`, `intj.NEVER` are `intj.annotation.Spec`
    members. `intj.ONE`, `intj.DIV16`, `intj.RANGE32` are
    `intj.annotation.Fact` members.
  - `intj.annotation.resolve_annotations(jit_func, annotations: Mapping[str, Arg] | None, spec_default: Spec = Spec.RUNTIME) -> tuple[ResolvedParam, ...]`.
  - `CanonicalAnnotation(kind, types, equal_to_one: Spec, aligned_16: Spec, pointer_range_32: Spec, facts, power_of_two_or_zero, baked_value, key_fields=(), dynamic=False, triton_typed=False, ptr_range=False)`.
    `fact_modes() -> tuple[tuple[str, Spec], ...]`.
  - `MakeLauncherOption.annotations: Mapping[str, Arg] | None = None` and
    `MakeLauncherOption.spec_default: Spec = Spec.RUNTIME`.
  - `make_launcher(..., annotations=, spec_default=)`. `extra_annotation` is
    gone.

`export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv`
and run every command from the repo root.

- [ ] **Step 1: Write the new-behavior tests at the head of `tests/test_annotation.py`**

  Replace lines 1-108 at 377e2fb (the imports, the helpers, and every test up
  to and including `test_annotation_constructor_errors`) with:

```python
# pyright: standard

import dataclasses
import importlib.util
import json
from typing import Any, cast

import pytest
import triton
import triton.language as tl

import intj
from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg
from intj.annotation import UNSET, Fact, Spec, resolve_annotations
from intj.errors import UnsupportedKernel
from intj.specialization import call_layout


def kernel_from_source(tmp_path, source):
    path = tmp_path / "annotated_kernel.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # pyright: ignore[reportAttributeAccessIssue]  # 3.8 stubs lack it
    return module.kernel


def kernel_with_params(tmp_path, params, decorator="@triton.jit"):
    return kernel_from_source(
        tmp_path,
        f"import intj\nimport triton\nimport triton.language as tl\n\n"
        f"{decorator}\ndef kernel({params}):\n    pass\n",
    )


def _modes(annotation):
    return (annotation.equal_to_one, annotation.aligned_16, annotation.pointer_range_32)


def _check(kernel, **keywords: Any):
    """Runs every check the first call of `kernel`'s host launcher would."""
    intj.make_launcher(kernel, no_gpu=True, **keywords).__self__.check()


@triton.jit(do_not_specialize=["base"])
def large_pointer_offset(base, out, first, second):
    first_offset = tl.cast(first, tl.int32) * (2**30 - 512)
    second_offset = tl.cast(second, tl.int32) * 512
    ptr = base + first_offset + second_offset
    tl.store(out, ptr.to(tl.int64) - base.to(tl.int64))


def test_public_annotation_names():
    for name in ("Arg", "RUNTIME", "ASSUME", "NEVER", "ONE", "DIV16", "RANGE32"):
        assert name in intj.__all__
    for name in (
        "Argument",
        "Constexpr",
        "Annotation",
        "SpecializationPolicy",
        "AUTO",
        "Assume",
        "Exactly",
        "Fact",
        "EqualTo",
        "Aligned",
        "PointerRange",
    ):
        assert name not in intj.__all__ and not hasattr(intj, name)
    assert (RUNTIME, ASSUME, NEVER) == tuple(Spec)
    assert [s.value for s in Spec] == ["runtime", "assume", "never"]
    assert all(isinstance(s, str) for s in Spec)
    assert (ONE, DIV16, RANGE32) == tuple(Fact)
    assert intj.INT_TYPES == (tl.int32, tl.int64, tl.uint64)
    assert intj.FLOAT_TYPES == (tl.float32,)
    assert "UNSET" not in intj.__all__
    assert Arg().type is UNSET and Arg(type=None).type is None


def test_arg_is_an_immutable_keyword_only_value():
    arg = Arg(type=[tl.int64, tl.int32], spec={DIV16: ASSUME, ONE: NEVER})
    same = Arg(type=(tl.int64, tl.int32), spec={ONE: NEVER, DIV16: ASSUME})
    assert arg.type == (tl.int64, tl.int32)
    assert arg.spec == ((ONE, NEVER), (DIV16, ASSUME))
    assert arg == same and hash(arg) == hash(same)
    assert dataclasses.replace(arg, ptr_range=True).spec == arg.spec
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(arg, "value", 1)
    with pytest.raises(TypeError):
        Arg(tl.int32)  # pyright: ignore[reportCallIssue]  # keyword-only


@pytest.mark.parametrize(
    "build,error,match",
    [
        (lambda: Arg(type=[]), ValueError, "type sequence must not be empty"),
        (lambda: Arg(value=[1]), TypeError, "unhashable"),
        (lambda: Arg(ptr_range=cast(Any, 1)), TypeError, "ptr_range must be bool"),
        (
            lambda: Arg(power_of_two_or_zero=cast(Any, 1)),
            TypeError,
            "power_of_two_or_zero must be bool",
        ),
        (lambda: Arg(spec=cast(Any, [DIV16])), TypeError, "spec must map"),
        (lambda: Arg(spec=cast(Any, None)), TypeError, "spec must map"),
    ],
    ids=["empty-type", "unhashable", "ptr-range", "power", "list", "none"],
)
def test_arg_constructor_errors(build, error, match):
    with pytest.raises(error, match=match):
        build()


@pytest.mark.parametrize(
    "spec",
    [{DIV16: "assume"}, {"aligned_16": ASSUME}, {"aligned_16": "assume"}],
    ids=["str-behavior", "str-fact", "str-both"],
)
def test_arg_spec_refuses_plain_strings_equal_to_members(spec):
    """A str-enum member equals its string, and hashes like it, but only members count."""
    assert DIV16 == "aligned_16" and hash(DIV16) == hash("aligned_16")
    assert ASSUME == "assume"
    with pytest.raises(TypeError, match="spec must map ONE, DIV16 or RANGE32"):
        Arg(spec=cast(Any, spec))


@pytest.mark.parametrize(
    "params,arg,field",
    [
        ("x: tl.constexpr", Arg(spec={DIV16: NEVER}), "spec"),
        ("x: tl.constexpr", Arg(ptr_range=True), "ptr_range"),
        ("x", Arg(power_of_two_or_zero=True), "power_of_two_or_zero"),
    ],
)
def test_a_field_for_the_other_kind_is_refused(tmp_path, params, arg, field):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=rf"'x' is a .*; Arg\({field}="):
        _check(kernel, annotations={"x": arg})


def test_arg_type_declares_a_runtime_type_or_allowlist(tmp_path):
    kernel = kernel_with_params(tmp_path, "p, n, f, z, B: tl.constexpr")
    p, n, f, z, b = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {
                "p": Arg(type=tl.pointer_type(tl.float16)),
                "n": Arg(type=intj.INT_TYPES),
                "f": Arg(type=intj.FLOAT_TYPES),
                "z": Arg(type=None),
                "B": Arg(type=[tl.int32, tl.int16]),
            },
        )
    )
    assert (p.kind, p.types, p.triton_typed) == ("argument", ("*fp16",), False)
    assert n.types == ("i32", "i64", "u64")
    assert f.types == ("fp32",)
    assert z.types == (None,)
    assert (b.kind, b.types) == ("constexpr", ("i16", "i32"))


@pytest.mark.parametrize("default", [RUNTIME, NEVER])
def test_the_default_fills_only_facts_the_type_can_hold(tmp_path, default):
    """A fact the declared, baked or Triton type cannot hold is NEVER, whatever the default."""
    kernel = kernel_with_params(
        tmp_path,
        "u, t: tl.int64, q: tl.pointer_type(tl.float32), r: float, s: bool, "
        "i, p, f, z, m, pn, b, C: tl.constexpr",
    )
    modes = {
        r.name: _modes(r.annotation)
        for r in resolve_annotations(
            kernel,
            {
                "i": Arg(type=intj.INT_TYPES),
                "p": Arg(type=tl.pointer_type(tl.float16)),
                "f": Arg(type=tl.float32),
                "z": Arg(type=None),
                "m": Arg(type=(tl.int32, tl.pointer_type(tl.float32))),
                "pn": Arg(type=(tl.pointer_type(tl.float32), None)),
                "b": Arg(value=16),
            },
            default,
        )
    }
    d = default
    assert modes == {
        "u": (d, d, d),  # untyped: an integer or a pointer
        "t": (NEVER, d, NEVER),  # Triton int: ONE by the typed rule, no RANGE32
        "q": (NEVER, d, d),  # Triton pointer
        "r": (NEVER, NEVER, NEVER),  # Triton float
        "s": (NEVER, NEVER, NEVER),  # Triton bool
        "i": (d, d, NEVER),
        "p": (NEVER, d, d),
        "f": (NEVER, NEVER, NEVER),
        "z": (NEVER, NEVER, NEVER),
        "m": (d, d, d),  # an allowlist holds what one of its types holds
        "pn": (NEVER, d, d),
        "b": (NEVER, ASSUME if d is RUNTIME else NEVER, NEVER),  # baked i32 16
        "C": (NEVER, NEVER, NEVER),  # no fact applies to a constexpr
    }


def test_spec_entries_set_their_facts_and_the_default_fills_the_rest(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n")
    x, n = (
        r.annotation
        for r in resolve_annotations(
            kernel, {"x": Arg(spec={DIV16: ASSUME}), "n": Arg(spec={ONE: NEVER})}
        )
    )
    assert _modes(x) == (RUNTIME, ASSUME, RUNTIME)
    assert x.facts == (("aligned_16", 16),)
    assert _modes(n) == (NEVER, RUNTIME, RUNTIME)
    assert n.facts == ()


def test_explicit_runtime_entries_are_the_default(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    every = {ONE: RUNTIME, DIV16: RUNTIME, RANGE32: RUNTIME}
    assert resolve_annotations(kernel, {"x": Arg(spec=every)}) == resolve_annotations(
        kernel, None
    )


def test_arg_value_bakes_runtime_and_constexpr_parameters(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, BLOCK: tl.constexpr")
    resolved = resolve_annotations(
        kernel, {"n": Arg(value=16), "BLOCK": Arg(value=128)}
    )
    _, n, block = resolved
    assert (n.baked, n.annotation.types) == (16, ("i32",))
    assert n.annotation.baked_value == ("int", "16")
    # resolved from the value, as Triton specializes a passed 16; an i32
    # holds no RANGE32
    assert _modes(n.annotation) == (NEVER, ASSUME, NEVER)
    assert (block.baked, block.annotation.baked_value) == (128, ("int", "128"))
    assert [p.call_index for p in call_layout(resolved)] == [0, None, None]


def test_ptr_range_is_off_unless_annotated(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    x, y = (
        r.annotation.ptr_range
        for r in resolve_annotations(kernel, {"x": Arg(ptr_range=True)})
    )
    assert (x, y) == (True, False)
    # Triton's do_not_specialize leaves no pointer range to measure
    kernel = kernel_with_params(tmp_path, "x", "@triton.jit(do_not_specialize=['x'])")
    with pytest.raises(ValueError, match="dead ptr_range"):
        resolve_annotations(kernel, {"x": Arg(ptr_range=True)})


def test_power_of_two_or_zero_keys_a_constexpr_integer_in_one_byte(tmp_path):
    from intj.specialization import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "N: tl.constexpr")
    (n,) = resolve_annotations(
        kernel, {"N": Arg(type=tl.int64, power_of_two_or_zero=True)}
    )
    assert n.annotation.power_of_two_or_zero
    assert [(f.kind, f.width) for f in _cache_key_fields(n.annotation)] == [
        ("payload", 1)
    ]


def test_spec_default_never_fixes_every_open_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, f, BLOCK: tl.constexpr")
    x, n, f, block = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {"n": Arg(spec={DIV16: RUNTIME}), "f": Arg(type=tl.float32)},
            Spec.NEVER,
        )
    )
    assert _modes(x) == (NEVER, NEVER, NEVER)
    assert _modes(n) == (NEVER, RUNTIME, NEVER)
    assert _modes(f) == (NEVER, NEVER, NEVER)  # no fact applies, and no error
    assert _modes(block) == (NEVER, NEVER, NEVER)  # no fact applies to a constexpr


def test_spec_default_never_keys_no_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    never = intj.make_launcher(kernel, spec_default=NEVER, no_gpu=True)
    assert len({never.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 1
    default = intj.make_launcher(kernel, no_gpu=True)
    assert len({default.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 3


def test_spec_default_must_be_runtime_or_never(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(ValueError, match="spec_default=ASSUME"):
        _check(kernel, spec_default=ASSUME)
    with pytest.raises(TypeError, match="spec_default must be RUNTIME or NEVER"):
        _check(kernel, spec_default=cast(Any, "never"))


@pytest.mark.parametrize(
    "decorator,spec",
    [
        ("do_not_specialize=['x']", {ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
        ("do_not_specialize=['x']", {DIV16: NEVER}),
        ("do_not_specialize_on_alignment=['x']", {DIV16: NEVER}),
    ],
)
def test_a_never_entry_agrees_with_do_not_specialize(tmp_path, decorator, spec):
    kernel = kernel_with_params(tmp_path, "x", f"@triton.jit({decorator})")
    assert resolve_annotations(kernel, {"x": Arg(spec=spec)}) == resolve_annotations(
        kernel, None
    )


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize(
    "decorator,fact",
    [
        ("do_not_specialize=['x']", ONE),
        ("do_not_specialize=['x']", DIV16),
        ("do_not_specialize=['x']", RANGE32),
        ("do_not_specialize_on_alignment=['x']", DIV16),
    ],
)
def test_do_not_specialize_refuses_a_runtime_or_assume_entry(
    tmp_path, decorator, fact, behavior
):
    kernel = kernel_with_params(tmp_path, "x", f"@triton.jit({decorator})")
    flag = decorator.split("=")[0]
    with pytest.raises(ValueError, match=rf"{flag} fixes {fact.name} at NEVER"):
        _check(kernel, annotations={"x": Arg(spec={fact: behavior})})


def test_do_not_specialize_on_alignment_leaves_one_and_range32_open(tmp_path):
    kernel = kernel_with_params(
        tmp_path, "x", "@triton.jit(do_not_specialize_on_alignment=['x'])"
    )
    (x,) = resolve_annotations(kernel, {"x": Arg(spec={ONE: ASSUME, RANGE32: NEVER})})
    assert _modes(x.annotation) == (ASSUME, NEVER, NEVER)


@pytest.mark.parametrize("names", ["[1]", "['n']"], ids=["index", "name"])
def test_do_not_specialize_by_index_refuses_as_by_name(tmp_path, names):
    """Triton takes `do_not_specialize` by position too; intj reads its resolved flag."""
    kernel = kernel_with_params(
        tmp_path, "x, n", f"@triton.jit(do_not_specialize={names})"
    )
    with pytest.raises(
        ValueError,
        match=r"parameter 'n': do_not_specialize fixes DIV16 at NEVER; RUNTIME is refused",
    ):
        _check(kernel, annotations={"n": Arg(spec={DIV16: RUNTIME})})
    x, n = resolve_annotations(kernel, None)
    assert _modes(x.annotation) == (RUNTIME, RUNTIME, RUNTIME)
    assert _modes(n.annotation) == (NEVER, NEVER, NEVER)


@pytest.mark.parametrize(
    "params", ["x: tl.int64", "x: int", "x: 'tl.int64'", "x: tl.pointer_type(tl.float32)"]
)
def test_arg_type_on_a_triton_typed_parameter_is_refused(tmp_path, params):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"'x' has the Triton type \S+; Arg\(type="):
        _check(kernel, annotations={"x": Arg(type=tl.int64)})


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize("params", ["x: tl.int64", "x: int", "x: tl.uint8"])
def test_triton_typed_integer_refuses_one_other_than_never(tmp_path, params, behavior):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"Triton type \w+ fixes ONE at NEVER"):
        _check(kernel, annotations={"x": Arg(spec={ONE: behavior})})
    (x,) = resolve_annotations(kernel, {"x": Arg(spec={ONE: NEVER, DIV16: ASSUME})})
    assert _modes(x.annotation) == (NEVER, ASSUME, NEVER)
    assert x.annotation.triton_typed


@pytest.mark.parametrize(
    "params,arg",
    [
        ("x", Arg(type=tl.float32, spec={DIV16: NEVER})),
        ("x", Arg(type=tl.int32, spec={RANGE32: NEVER})),
        ("x", Arg(type=intj.INT_TYPES, spec={RANGE32: ASSUME})),
        ("x", Arg(type=tl.pointer_type(tl.float32), spec={ONE: NEVER})),
        ("x", Arg(type=None, spec={ONE: ASSUME})),
        ("x", Arg(type=tl.int1, spec={DIV16: RUNTIME})),
        ("x: float", Arg(spec={DIV16: NEVER})),
        ("x: bool", Arg(spec={ONE: NEVER})),
        ("x: tl.pointer_type(tl.float32)", Arg(spec={ONE: NEVER})),
        ("x", Arg(value=1.5, spec={DIV16: NEVER})),
    ],
)
def test_a_fact_listed_for_a_type_it_does_not_apply_to_is_refused(
    tmp_path, params, arg
):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"'x': \w+ does not apply"):
        _check(kernel, annotations={"x": arg})


def test_an_untyped_or_mixed_parameter_may_list_any_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    every = {ONE: NEVER, DIV16: ASSUME, RANGE32: NEVER}
    mixed = (tl.int32, tl.pointer_type(tl.float32))
    x, y = resolve_annotations(
        kernel, {"x": Arg(spec=every), "y": Arg(type=mixed, spec=every)}
    )
    assert _modes(x.annotation) == _modes(y.annotation) == (NEVER, ASSUME, NEVER)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize("hint", ["intj.Arg(type=tl.int32)", "None"])
def test_an_intj_annotation_in_the_kernel_signature_is_refused(tmp_path, future, hint):
    kernel = kernel_from_source(
        tmp_path,
        future + "import intj\nimport triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_tensor_hints_are_ignored(tmp_path, future):
    """`torch.Tensor`, `tl.tensor` and their `| None` forms mean nothing, as in Triton."""
    forms = (
        "torch.Tensor",
        "tl.tensor",
        "torch.Tensor | None",
        "None | tl.tensor",
        "Optional[torch.Tensor]",
        "typing.Optional[tl.tensor]",
        "typing.Union[torch.Tensor, None]",
        "Union[None, tl.tensor]",
    )
    params = ", ".join(f"p{i}: {form}" for i, form in enumerate(forms))
    kernel = kernel_from_source(
        tmp_path,
        future + "import typing\nfrom typing import Optional, Union\n"
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel({params}, z):\n    pass\n",
    )
    *hinted, z = (p.annotation for p in resolve_annotations(kernel, None))
    assert hinted == [z] * len(forms)
    p0 = resolve_annotations(kernel, {"p0": Arg(type=intj.INT_TYPES)})[0]
    assert p0.annotation.types == ("i32", "i64", "u64")
    # a call passes what Triton takes there: here ints, and None
    launch = intj.make_launcher(kernel, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, *([7] * len(forms)), None)
    assert nparams == len(forms)


def test_a_union_with_anything_else_is_unsupported(tmp_path):
    kernel = kernel_from_source(
        tmp_path,
        "import typing\nimport torch\nimport triton\n\n"
        "@triton.jit\ndef kernel(x: typing.Union[torch.Tensor, int]):\n    pass\n",
    )
    with pytest.raises(ValueError, match="unsupported annotation"):
        resolve_annotations(kernel, None)


def test_annotations_name_parameters_and_hold_args(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n")
    with pytest.raises(ValueError, match=r"unknown annotations parameter\(s\) \['nn'\]"):
        _check(kernel, annotations={"nn": Arg()})
    for value in (tl.int32, None, tl.constexpr):
        with pytest.raises(TypeError, match=r"annotations\['x'\] must be an Arg"):
            _check(kernel, annotations={"x": cast(Any, value)})


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("extra_annotation", {}),
        ("bind_args", {}),
        ("kernel_cache", None),
        ("torch_access_mode", None),
        ("bind_device", 0),
    ],
)
def test_removed_make_launcher_keywords_are_refused(tmp_path, keyword, value):
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(
        TypeError, match=rf"unexpected keyword argument\(s\) \['{keyword}'\]"
    ):
        intj.make_launcher(kernel, **cast(Any, {keyword: value}))


def test_verify_annotation_checks_an_assumed_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    launch = intj.make_launcher(
        kernel,
        annotations={"x": Arg(type=tl.int32, spec={DIV16: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    launch.__self__.spec_key(0, 32)
    with pytest.raises(ValueError, match="'x' violates aligned_16"):
        launch.__self__.spec_key(0, 17)
```

- [ ] **Step 2: Delete the old tests of removed API from `tests/test_annotation.py`**

  Delete these functions, with line hints as of 377e2fb:

  - `test_annotation_sources_merge_field_by_field` (111-126).
  - `test_annotation_sources_merge_equivalent_type_sets` (150-159).
  - `test_tensor_annotations_resolve_as_unannotated_but_tensor_only` (240-273).
  - `test_optional_tensor_annotations_resolve_as_unannotated_but_none_ok`
    (276-323).
  - `test_tensor_annotation_rejects_non_tensor_declarations` (326-346).
  - `test_annotation_sources_reject_conflicts` (416-441).
  - `test_external_fact_subclass_is_rejected` (551-562).
  - `test_exactly_assumes_its_facts_and_never_the_rest` (714-778).
  - `test_auto_is_what_the_decorator_flags_make_it` (781-802).
  - `test_exactly_conflicts_like_never_and_assume` (805-847).
  - `test_exactly_without_facts_is_never` (850-872).
  - `test_exactly_is_exported` (904-907).

  Delete the old `_modes` (710-711), because Step 1 defines it.
  `test_bound_values_still_refuse_auto_specialization` already left with
  Task 3.

  These deletions are covered by the new tests from Step 1:
  - Merging and conflicts are gone: there is one source.
  - Tensor hints: `test_tensor_hints_are_ignored`.
  - Decorator flags: `test_a_never_entry_agrees_with_do_not_specialize` and
    `test_do_not_specialize_refuses_a_runtime_or_assume_entry`.
  - `Exactly`: per-fact entries.

- [ ] **Step 3: Migrate the kept tests in `tests/test_annotation.py`**

  Every `_merge_annotations(k, extra)` becomes `resolve_annotations(k, extra)`.
  Apply the spelling table in Step 15, then make these shape changes:

  - `test_ptr_range_is_off_unless_either_source_turns_it_on` (129-147):
    delete it. Step 1's `test_ptr_range_is_off_unless_annotated` replaces it.
  - `test_none_and_unset_remain_distinct_after_merge` becomes
    `test_none_and_unset_remain_distinct`:
    `resolve_annotations(kernel, {"x": Arg(type=None), "y": Arg()})`, with the
    same asserts.
  - `test_raw_inline_shorthands_and_decorator_modes` becomes
    `test_triton_annotations_and_decorator_modes`. Use kernel
    `"x: tl.int32, y: tl.constexpr, z"` with
    `@triton.jit(do_not_specialize=['x'], do_not_specialize_on_alignment=['z'])`.
    Assert:
    - `x` is `("argument", ("i32",))` with `(NEVER, NEVER, NEVER)`.
    - `y` is `("constexpr", None)`.
    - `z` is `(None, RUNTIME, NEVER, RUNTIME)`, read as
      `(z.types, *_modes(z))`.
  - `test_make_launcher_accepts_legacy_constexpr_annotations`: only the
    `resolve_annotations(kernel, None)` rename.
  - `test_assumptions_merge_independently_and_types_sort` becomes
    `test_assumptions_and_types_sort`:

```python
def test_assumptions_and_types_sort(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    types = [tl.pointer_type(tl.float32), None, tl.pointer_type(tl.int32)]
    annotation = resolve_annotations(
        kernel, {"x": Arg(type=types, spec={RANGE32: ASSUME, DIV16: ASSUME})}
    )[0].annotation
    assert annotation.types == (None, "*fp32", "*i32")
    assert annotation.facts == (("aligned_16", 16), ("pointer_range_32", 32))
    assert _modes(annotation) == (NEVER, ASSUME, ASSUME)  # no type holds ONE
```

  - `test_equivalent_inputs_have_one_canonical_form`: the two
    `Arg(type=[...], spec={DIV16: ASSUME, RANGE32: ASSUME})` with the type list
    and spec order permuted. Keep `one == two` and the hash. Add:

```python
    blob = json.dumps(dataclasses.asdict(one[0].annotation), sort_keys=True)
    assert '"aligned_16": "assume"' in blob and '"equal_to_one": "never"' in blob
```

  - `test_canonical_baked_values_preserve_python_kind_and_bits`: change
    `intj.Constexpr(value=None)` to `Arg(value=None)` (kernel
    `x: tl.constexpr`).
  - `test_annotations_reject_invalid_inputs`: replace the parametrize with:

```python
@pytest.mark.parametrize(
    "params,arg,match",
    [
        ("x", Arg(type=tl.float16), "unsupported"),
        ("x: tl.constexpr", Arg(type=tl.float32), "unsupported"),
        ("x", Arg(type=None, spec={ONE: ASSUME}), "ONE does not apply"),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME, DIV16: ASSUME}), "impossible i32"),
        ("x", Arg(value=object()), "baked values"),
        ("x", Arg(type=tl.pointer_type(tl.int32), value=0), "pointer"),
        (
            "x: tl.constexpr",
            Arg(type=[tl.int32, tl.float64], power_of_two_or_zero=True),
            "power_of_two_or_zero",
        ),
        ("x", Arg(type=tl.int32, ptr_range=True), "dead ptr_range"),
        ("x", Arg(spec={RANGE32: NEVER}, ptr_range=True), "dead ptr_range"),
        ("x", Arg(value=16, ptr_range=True), "dead ptr_range"),
    ],
)
def test_annotations_reject_invalid_inputs(tmp_path, params, arg, match):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=match):
        resolve_annotations(kernel, {"x": arg})
```

  - `test_baked_values_resolve_exact_types_and_reject_bad_facts`:
    - Kernel `"x, y: tl.constexpr"`.
    - `"x": Arg(type=[tl.int64, tl.int32], value=17, spec={ONE: NEVER, DIV16: NEVER})`.
    - `"y": Arg(type=tl.int64, value=17)`.
    - The refusal uses
      `Arg(type=tl.int32, value=17, spec={DIV16: ASSUME})` and still matches
      `"violates aligned_16"`.
  - `test_baked_ints_resolve_auto_facts_from_their_value` becomes
    `test_baked_ints_resolve_runtime_facts_from_their_value`.
    - Rename the `specialize` column to `spec`. `intj.AUTO` and `None` become
      `{}`.
    - `intj.Assume(intj.Aligned(16))` becomes `{DIV16: ASSUME}`, and
      `intj.Assume(intj.EqualTo(1))` becomes `{ONE: ASSUME}`.
    - `intj.NEVER` (value 0) becomes `{ONE: NEVER, DIV16: NEVER}`.
    - In the expected tuples, `"assume"`/`"never"` become `ASSUME`/`NEVER`.
      `"auto"` appears only in the `True`, `1.0` and `None` rows. Their `u1`,
      `fp32` and `None` types hold neither fact, so those rows now expect
      `(("u1",), NEVER, NEVER)`, `(("fp32",), NEVER, NEVER)` and
      `((None,), NEVER, NEVER)`.
    - The body builds `Arg(value=value, spec=spec)`.
    - The `facts` assert compares `mode is ASSUME`.
  - `test_baked_float_takes_what_triton_passes_as_fp32`: `Arg(type=type_, value=1e39)`.
    `UNSET` stays a valid `type`.
  - `test_baked_float_beyond_a_declared_fp32_is_refused`: `Arg(type=tl.float32, value=1e39)`.
  - `test_baked_ints_refuse_facts_their_value_breaks`: the parametrize is
    `({DIV16: ASSUME}, 1, "violates aligned_16")` and
    `({ONE: ASSUME}, 16, "violates equal_to_one")`. The body builds
    `Arg(value=value, spec=spec)`.
  - `test_exactly_adds_no_key_bytes` becomes `test_fixed_facts_add_no_key_bytes`:

```python
@pytest.mark.parametrize(
    "ty,fixed,assumed",
    [
        (tl.int32, {ONE: NEVER, DIV16: ASSUME}, {DIV16: ASSUME}),
        (
            tl.pointer_type(tl.float32),
            {DIV16: NEVER, RANGE32: ASSUME},
            {RANGE32: ASSUME},
        ),
    ],
)
def test_fixed_facts_add_no_key_bytes(tmp_path, ty, fixed, assumed):
    """With every fact the type holds fixed, nothing is keyed.

    Assuming the same fact alone measures the others, in one descriptor byte.
    """
    from intj.specialization import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "x")

    def key_fields(spec):
        resolved = resolve_annotations(kernel, {"x": Arg(type=ty, spec=spec)})
        return _cache_key_fields(resolved[0].annotation)

    assert key_fields(fixed) == ()
    assert [field.kind for field in key_fields(assumed)] == ["descriptor"]
```

  - `test_baked_constexpr_chooses_narrowest_matching_type`: `Arg(type=[tl.int64, tl.int32], value=17)`.
  - `test_make_launcher_resolves_before_target_discovery`:
    - Kernel `kernel_with_params(tmp_path, "x")`.
    - `intj.make_launcher(kernel, annotations={"x": Arg(type=tl.float16)}).__self__.check()`.
  - `test_layout_canonical_key_fields_cover_dynamic_and_fixed_parameters`
    (the `bound` parameter is gone with Task 3):
    - `"typed": Arg(type=[tl.int16, tl.int32])`.
    - `"power": Arg(type=tl.int64, power_of_two_or_zero=True)`.
    - `"nothing": Arg(type=None)`.
    - `"fixed": Arg(spec={DIV16: NEVER})`. `fixed: tl.int32` is Triton-typed,
      so its `ONE` is already `NEVER`.
    - `"baked": Arg(type=tl.int32, value=4, spec={ONE: NEVER, DIV16: NEVER})`.
    - The expected field list is the one Task 3 left.
  - `test_compiler_input_applies_fixed_and_automatic_fields`:
    - Kernel `"x, n, BLOCK: tl.constexpr"`. The kind now comes only from the
      signature.
    - `"x": Arg(type=tl.pointer_type(tl.float32), spec={DIV16: ASSUME, RANGE32: ASSUME})`.
    - `"n": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER})`.
    - `"BLOCK": Arg(type=tl.int32)`.
  - `test_compiler_input_canonical_overrides`: add a leading `params` column,
    because a constexpr now needs `tl.constexpr` in the signature:

```python
@pytest.mark.parametrize(
    "params,annotation,value,inferred,signature,constant,attrs",
    [
        ("x", Arg(), 1, ("constexpr", 1), "constexpr", ("int", "1"), ()),
        ("x", Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}), 1, ("i32", None), "i32", (), ()),
        ("x", Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}), 1, None, "i32", (), ()),
        ("x", Arg(type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}), None, None, "*fp32", (), ()),
        ("x", Arg(type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}), 0, None, "*fp32", (), ()),
        ("x", Arg(type=tl.float64), 1.25, None, "fp64", (), ()),
        ("x", Arg(type=(tl.int32, tl.int64), spec={ONE: NEVER, DIV16: NEVER}), 2**31, ("i64", None), "i64", (), ()),
        ("x", Arg(type=(tl.int32, tl.int64)), 1, ("constexpr", 1), "constexpr", ("int", "1"), ()),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME}), 7, None, "constexpr", ("int", "1"), ()),
        ("x", Arg(type=tl.int32, spec={DIV16: ASSUME}), 16, ("i32", "D"), "i32", (), (("tt.divisibility", 16),)),
        ("x", Arg(type=tl.int32), 16, ("i32", "D"), "i32", (), (("tt.divisibility", 16),)),
        ("x", Arg(type=None), None, None, "constexpr", ("none",), ()),
        ("x: tl.constexpr", Arg(type=tl.int8), -128, None, "constexpr", ("int", "-128"), ()),
        ("x: tl.constexpr", Arg(type=tl.int64, power_of_two_or_zero=True), -(2**32), None, "constexpr", ("int", "-4294967296"), ()),
        ("x: tl.constexpr", Arg(), -0.0, None, "constexpr", ("float64", "8000000000000000"), ()),
    ],
)
def test_compiler_input_canonical_overrides(
    monkeypatch, tmp_path, params, annotation, value, inferred, signature, constant, attrs
):
    kernel = kernel_with_params(tmp_path, params)
    params_ = call_layout(resolve_annotations(kernel, {"x": annotation}))
    # ... body unchanged from here, `params` renamed `params_`; the final
    # guard compares `annotation != Arg(type=tl.int32, spec={ONE: ASSUME})`
```

  - `test_compiler_input_baked_values_follow_declaration_order`:
    - Kernel `"a, b: tl.constexpr, c, d: tl.constexpr"`.
    - `"a": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER})`.
    - `"b": Arg(value=original)`.
    - `"c": Arg(type=tl.float64, value=2.5)`.
    - `"d": Arg(type=tl.int16)`.
  - `test_compiler_input_compares_tagged_constants_not_python_equality`: only
    the `resolve_annotations(kernel, None)` rename.
  - Unchanged:
    - `test_do_not_specialize_pointer_keeps_large_offset`.
    - `test_global_pointer_annotation_accepts_both_triton_address_space_abis`.
    - `test_layout_key_fields_are_grouped_by_descending_alignment`, as Task 3
      left it.
    - `CompilerBackendStub`.

- [ ] **Step 4: Add the mutation-proof binder cases and migrate `tests/test_invariant_host.py`**

  1. Replace the imports (39-57):

```python
from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, Arg, make_launcher  # noqa: E402
from intj import backend as backends  # noqa: E402
from intj import specialization  # noqa: E402
from intj.annotation import Spec, canonical_value, resolve_annotations  # noqa: E402
```

  2. In `check()`, use `make_launcher(jit, annotations=extra, no_gpu=True, verify_annotation=True)`
     and `resolved = resolve_annotations(jit, extra if compiled_extra is None else compiled_extra)`.
  3. `test_axpy_keys_as_triton_compiles`: `{"n": Arg(type=(tl.int32, tl.int64, tl.uint64))}`.
  4. Change `Argument(ptr_range=...)` to `Arg(ptr_range=...)` in
     `test_ptr_range_keys_as_triton_compiles`,
     `test_host_invariant_catches_an_ignored_ptr_range` and
     `test_ptr_range_looks_up_twice_as_triton`.
  5. In `test_ptr_range_looks_up_twice_as_triton`, use `annotations={"p": annotation}`
     and `resolve_annotations(one_pointer, {"p": annotation})`.
  6. `test_ptr_range_reads_only_what_it_keys` gets the same renames, and its
     else-arm becomes:

```python
    else:
        annotation = Arg(
            spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}
            if case == "NEVER skips storage"
            else {RANGE32: ASSUME}
        )
```

  7. Replace `_POLICIES` (395-403) with `_SPECS` below. In `_argument`, use
     `fields["spec"] = rng.choice(_SPECS)` and `return Arg(**fields)`. In
     `_constexpr`, use `return Arg(**fields)`.

```python
_SPECS = (
    {},
    {ONE: NEVER, DIV16: NEVER, RANGE32: NEVER},
    {DIV16: ASSUME},
    {ONE: ASSUME},
    {RANGE32: ASSUME},
    {ONE: NEVER, DIV16: ASSUME, RANGE32: NEVER},
    {DIV16: NEVER, RANGE32: NEVER},
    {ONE: NEVER},
)
```

     A spec that lists a fact the drawn type cannot hold now raises
     `ValueError`, and `random_annotations`' rejection loop draws again.
  8. In `random_annotations` and `random_cases`, use
     `resolve_annotations(mixed, ...)`. Keep only the `if a.baked_value:` skip.
  9. In `_likely_fits`, write `a.equal_to_one is Spec.ASSUME`,
     `a.aligned_16 is Spec.ASSUME` and `a.pointer_range_32 is Spec.ASSUME`.
  10. Append to `TYPED_KERNELS`:

```python
@triton.jit(do_not_specialize=["n"])
def untyped_dns(n):
    pass

@triton.jit(do_not_specialize=["p"])
def pointer_dns(p):
    pass

@triton.jit(do_not_specialize_on_alignment=["n"])
def untyped_dnsa(n):
    pass
```

  11. Replace `binder_case`, `BINDER_CASES` and `check_binder`'s head:

```python
def binder_case(typed, case):
    """Returns the kernel, its annotations, the kernel whose binder is the truth, and spec_default.

    `Arg(type=...)` means what Triton's own annotation of that type does, and
    `spec_default=NEVER` what `do_not_specialize` of every parameter does.
    """
    if case == "argument_pointer":
        extra = {"p": Arg(type=tl.pointer_type(tl.float32))}
        return one_pointer, extra, typed.typed_pointer, Spec.RUNTIME
    if case == "untyped":
        return one_pointer, None, one_pointer, Spec.RUNTIME
    if case == "spec_default_never":
        return one_pointer, None, typed.pointer_dns, Spec.NEVER
    jit = getattr(typed, case)
    return jit, None, jit, Spec.RUNTIME


BINDER_CASES = (
    "typed_pointer",
    "typed_pointer_dnsa",
    "argument_pointer",
    "typed_int",
    "typed_i8",
    "typed_u64",
    "typed_int_dns",
    "typed_bool",
    "typed_float",
    "untyped",
    "untyped_dns",
    "spec_default_never",
)


def check_binder(jit, extra, reference, cases, truth, spec_default=Spec.RUNTIME):
    """Asserts every case a host launcher of `jit` accepts keys and compiles as Triton.

    Triton's binder for `reference` is the truth: one intj key never covers
    two of its specializations, and intj's compiler input is what it gives.

    Returns:
        How many cases were keyed (the rest were refused).
    """
    launch = make_launcher(
        jit, annotations=extra, spec_default=spec_default, no_gpu=True
    )
    params = call_layout(resolve_annotations(jit, extra, spec_default))
    # ... the rest of the body unchanged
```

  12. In `test_keys_and_compiles_as_tritons_binder_specializes`, use
      `jit, extra, reference, spec_default = binder_case(typed, case)` and
      `check_binder(jit, extra, reference, binder_values(tensors), truth, spec_default) > 10`.
  13. In `test_pointer_refuses_what_tritons_launcher_refuses`, use
      `jit, extra, _, _ = binder_case(typed, case)` and pass
      `annotations=extra`.
  14. Add, after `test_keys_and_compiles_as_tritons_binder_specializes`:

```python
def test_one_assumed_under_do_not_specialize_on_alignment(typed, truth):
    """`do_not_specialize_on_alignment` fixes only DIV16: ONE may be assumed.

    The assumed 1 compiles as a constexpr, so `n` is not launched at all.
    """
    jit = typed.untyped_dnsa
    annotations = {"n": Arg(spec={ONE: ASSUME})}
    (n,) = resolve_annotations(jit, annotations)
    assert (n.annotation.equal_to_one, n.annotation.aligned_16) == (ASSUME, NEVER)
    launch = make_launcher(jit, annotations=annotations, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, 7)
    assert nparams == 0
    source = compiler_input(jit, call_layout((n,)), (7,), truth)
    assert source.signature == (("n", "constexpr"),)
    assert source.constants == (((0,), ("int", "1")),)
```

- [ ] **Step 5: Run the new tests: they fail at import**

  Run:

  ```
  PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_annotation.py tests/test_invariant_host.py -q
  ```

  Expected: both modules error at collection with
  `ImportError: cannot import name 'ASSUME' from 'intj'`.

- [ ] **Step 6: Add `Spec`, `Fact`, the constants and `Arg` to `intj/annotation.py`**

  Replace the module docstring and imports (1-27) with the block below. `struct`
  stays for `canonical_value`, and `Sequence` stays for `_normalize_type_field`.

```python
"""Argument annotations understood by intj launchers.

`make_launcher(annotations={name: Arg(...)}, spec_default=...)` is the only
source of intj annotations. `resolve_annotations` combines them with the
kernel signature and Triton's `do_not_specialize*` into one
`CanonicalAnnotation` per parameter.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import struct
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _imports
from .errors import UnsupportedKernel
from .scalar_types import (
    fact_applies,
    fits,
    inferred_type,
    is_integer,
    is_pointer,
    narrowness,
)

if TYPE_CHECKING:
    import triton.language as tl

    INT_TYPES = (tl.int32, tl.int64, tl.uint64)
    FLOAT_TYPES = (tl.float32,)
```

  Replace lines 29-257 with the block below. That range is `Fact` through
  `Constexpr`, including `_Unset`/`UNSET` and `_normalize_type_field`; Task 3
  already removed `BindValue`.

```python
class Spec(str, enum.Enum):
    """How one fact of one runtime argument specializes.

    `RUNTIME` compiles the fact in when the call's value has it, and keys it;
    `ASSUME` always compiles it in, a promise unless `verify_annotation=True`;
    `NEVER` never does. Only `RUNTIME` is keyed.
    """

    RUNTIME = "runtime"
    ASSUME = "assume"
    NEVER = "never"


class Fact(str, enum.Enum):
    """A property Triton compiles differently.

    `ONE`: an integer equal to 1, compiled as a constexpr 1. `DIV16`: an
    integer or data pointer divisible by 16 (`tt.divisibility = 16`).
    `RANGE32`: a tensor whose storage is under 2 GiB (`tt.pointer_range =
    32`). Each value names the `CanonicalAnnotation` field holding its `Spec`.
    """

    ONE = "equal_to_one"
    DIV16 = "aligned_16"
    RANGE32 = "pointer_range_32"


RUNTIME = Spec.RUNTIME
ASSUME = Spec.ASSUME
NEVER = Spec.NEVER
ONE = Fact.ONE
DIV16 = Fact.DIV16
RANGE32 = Fact.RANGE32

#: The facts' field names, plain strs, in the order every per-fact tuple holds them.
FACT_NAMES: tuple[str, ...] = tuple(fact.value for fact in Fact)

#: What an assumed fact compiles as, in `CanonicalAnnotation.facts`.
_FACT_AMOUNTS = {"equal_to_one": 1, "aligned_16": 16, "pointer_range_32": 32}


@dataclasses.dataclass(frozen=True)
class _Unset:
    """The type of `UNSET`: a field left unspecified, distinct from `None`."""


UNSET = _Unset()


def _normalize_type_field(value: object) -> object:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        value = tuple(value)
        if not value:
            raise ValueError("intj: type sequence must not be empty")
    return value


def _spec_items(value: object) -> tuple[tuple[Fact, Spec], ...]:
    try:
        items = dict(cast("Mapping[object, object]", value))
    except (TypeError, ValueError):
        items = None
    if items is None or not all(
        type(fact) is Fact and type(spec) is Spec for fact, spec in items.items()
    ):
        raise TypeError(
            "intj: Arg spec must map ONE, DIV16 or RANGE32 to RUNTIME, ASSUME or NEVER"
        )
    return tuple((fact, cast(Spec, items[fact])) for fact in Fact if fact in items)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Arg:
    """An intj annotation of one kernel parameter, given in `annotations=`.

    Every field is optional. The kernel signature decides whether the
    parameter is a `tl.constexpr` or a runtime one: `spec` and `ptr_range`
    apply to a runtime parameter, `power_of_two_or_zero` to a constexpr, and
    one given for the other kind raises `ValueError` at `check()`.

    Attributes:
        type: A dtype, pointer type or `None`, or a nonempty sequence of them
            as an allowlist (`INT_TYPES`); `UNSET` keeps Triton's inference.
            Refused on a parameter with a Triton type annotation.
        spec: Each listed fact's `Spec`. Given as a mapping, stored as
            `((fact, spec), ...)` in `Fact` order. An unlisted fact takes
            `spec_default` if the type can hold it, else `NEVER`.
        value: A value baked into the module, removing the parameter from the
            call.
        ptr_range: Measures a passed tensor's pointer range as Triton does:
            `ptr_range()` when the tensor has one, else its storage size. Off by
            default, which saves an attribute lookup per tensor and call.
        power_of_two_or_zero: Promises an integer that is 0 or +-2**k, keyed in
            one byte.

    Raises:
        TypeError: `spec` does not map `Fact`s to `Spec`s, a flag is not a
            bool, or `value` is unhashable.
        ValueError: `type` is an empty sequence.
    """

    type: Any = UNSET
    spec: Mapping[Fact, Spec] | tuple[tuple[Fact, Spec], ...] = ()
    value: object = UNSET
    ptr_range: bool = False
    power_of_two_or_zero: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", _normalize_type_field(self.type))
        object.__setattr__(self, "spec", _spec_items(self.spec))
        if not isinstance(cast(object, self.ptr_range), bool):
            raise TypeError("intj: ptr_range must be bool")
        if not isinstance(cast(object, self.power_of_two_or_zero), bool):
            raise TypeError("intj: power_of_two_or_zero must be bool")
        if self.value is not UNSET:
            hash(self.value)
```

  Keep `__getattr__` (260-268) and `CacheKeyField` (271-284) as they are.
  Delete the old `FACT_NAMES` (294-295); the block above defines it.

- [ ] **Step 7: Make the `CanonicalAnnotation` fact fields hold `Spec`**

  Replace the class (298-340, as Tasks 2-3 left it without `tuned`,
  `exact_key` and `bind_value`) with:

```python
@dataclasses.dataclass(frozen=True)
class CanonicalAnnotation:
    """The resolved, validated annotation of one parameter, as keyed and rendered.

    `equal_to_one`, `aligned_16` and `pointer_range_32` each hold the fact's
    `Spec`. A fact the type cannot hold is `NEVER`, and so is each of a
    constexpr's.
    """

    kind: str
    types: tuple[str | None, ...] | None
    equal_to_one: Spec
    aligned_16: Spec
    pointer_range_32: Spec
    facts: tuple[tuple[str, int], ...]
    power_of_two_or_zero: bool
    baked_value: tuple[object, ...]
    key_fields: tuple[CacheKeyField, ...] = ()
    #: a tl.constexpr named in `dynamic_options`: passed and keyed with the
    #: dynamic values, not among the kernel arguments
    dynamic: bool = False
    #: the type comes from a Triton annotation (`x: float`): values convert
    #: the way Triton's launcher extracts them
    triton_typed: bool = False
    #: `Arg(ptr_range=True)`: a tensor's `ptr_range()`, when it has one,
    #: decides its pointer range
    ptr_range: bool = False

    def fact_modes(self) -> tuple[tuple[str, Spec], ...]:
        """Returns each fact's `(name, Spec)`, in `FACT_NAMES` order."""
        return tuple(
            zip(FACT_NAMES, (self.equal_to_one, self.aligned_16, self.pointer_range_32))
        )
```

- [ ] **Step 8: Replace the merge with `resolve_annotations`**

  In `intj/annotation.py`:
  - Delete `_annotation_source` (431-448), `_merge_field` (451-475),
    `_FACT_CLASSES` and `_specialization_modes` (478-512), `_assumed` and
    `_never` (558-568), and `_merge_annotations` (571-847).
  - Keep `ResolvedParam`, `canonical_value`, `_TENSOR_NAMES`,
    `_OPTIONAL_TENSOR_NAMES` and `_type_name` as they are.
  - Replace `_tensor_annotation` (399-428) and `_canonical_types` (548-555),
    and append the resolution:

```python
def _is_tensor_hint(value: object) -> bool:
    """Whether an annotation, an object or a postponed string, is a tensor hint.

    `torch.Tensor`, `tl.tensor`, or either `| None` (`Optional[...]`,
    `Union[..., None]`): Triton ignores these, and so does intj.
    """
    import sys
    import types
    import typing

    _imports.ensure_triton_imported()
    if type(value) is str:
        text = "".join(value.split()).replace("typing.", "")
        return text in _TENSOR_NAMES or text in _OPTIONAL_TENSOR_NAMES
    torch = sys.modules.get("torch")
    tensor = _imports.tl.tensor
    classes = (tensor,) if torch is None else (tensor, torch.Tensor)
    if any(value is cls for cls in classes):
        return True
    if typing.get_origin(value) in (typing.Union, types.UnionType):
        args = typing.get_args(value)
        if len(args) == 2 and type(None) in args:
            other = args[0] if args[1] is type(None) else args[1]
            return any(other is cls for cls in classes)
    return False


def _canonical_types(value: object, kind: str) -> tuple[str | None, ...] | None:
    if value is UNSET:
        return None
    choices = cast("tuple[object, ...]", value) if isinstance(value, tuple) else (value,)
    names = {_type_name(choice, kind) for choice in choices}
    return tuple(sorted(names, key=lambda name: (name is not None, name or "")))


def resolve_annotations(
    jit_func: Any,
    annotations: Mapping[str, Arg] | None,
    spec_default: Spec = Spec.RUNTIME,
) -> tuple[ResolvedParam, ...]:
    """Resolves each kernel parameter's annotation.

    Args:
        jit_func: The Triton `JITFunction`.
        annotations: `Arg`s by parameter name, as `make_launcher` takes them;
            `check()` has already refused any value that is not an `Arg`.
        spec_default: `RUNTIME` or `NEVER`: the `Spec` of each fact that a
            runtime parameter's type can hold and nothing else decides.

    Returns:
        One `ResolvedParam` per kernel parameter, in signature order.

    Raises:
        UnsupportedKernel: An `Arg` or `None` is written in the kernel signature.
        ValueError: An unknown parameter name, an unsupported signature
            annotation, a field for the other kind of parameter, or a
            conflicting or impossible combination.
    """
    _imports.ensure_triton_imported()
    given = dict(annotations or {})
    unknown = set(given) - {param.name for param in jit_func.params}
    if unknown:
        raise ValueError(f"intj: unknown annotations parameter(s) {sorted(unknown)}")
    return tuple(
        _resolve_param(index, param, given.get(param.name, Arg()), spec_default)
        for index, param in enumerate(jit_func.params)
    )


def _resolve_param(
    index: int, param: Any, arg: Arg, spec_default: Spec
) -> ResolvedParam:
    """Resolves one parameter: its kind and Triton type from the signature, then `arg`."""
    name = cast(str, param.name)
    # the type Triton's binder stamps on the argument: `int`, `bool`, `float`,
    # `tl.int64`, `"tl.int64"`, pointer types, ... -- whatever it recognizes
    triton_type = cast(str, param.annotation_type)
    kind = "constexpr" if param.is_constexpr else "argument"
    if kind == "argument" and not triton_type:
        _check_signature_hint(param._param.annotation, name)
    if kind == "constexpr" and (arg.spec or arg.ptr_range):
        field = "spec" if arg.spec else "ptr_range"
        raise ValueError(
            f"intj: parameter {name!r} is a tl.constexpr; Arg({field}=...) "
            "applies to runtime parameters"
        )
    if kind == "argument" and arg.power_of_two_or_zero:
        raise ValueError(
            f"intj: parameter {name!r} is a runtime parameter; "
            "Arg(power_of_two_or_zero=...) applies to tl.constexpr parameters"
        )
    if triton_type and arg.type is not UNSET:
        raise ValueError(
            f"intj: parameter {name!r} has the Triton type {triton_type}; "
            "Arg(type=...) cannot replace it"
        )
    raw_type = _imports.tl.str_to_ty(triton_type, None) if triton_type else arg.type
    types = _canonical_types(raw_type, kind)
    baked = arg.value
    power = arg.power_of_two_or_zero
    if power and types is not None and not all(is_integer(ty) for ty in types):
        raise ValueError(
            f"intj: parameter {name!r} power_of_two_or_zero needs an integer type"
        )
    tag = () if baked is UNSET else canonical_value(baked)
    if baked is not UNSET:
        types = _baked_types(name, kind, types, baked)
        if power and (
            type(baked) is not int or not (baked == 0 or abs(baked).bit_count() == 1)
        ):
            raise ValueError(
                f"intj: parameter {name!r} baked value is not a power of two or zero"
            )
    modes = (
        (Spec.NEVER, Spec.NEVER, Spec.NEVER)  # no fact applies to a constexpr
        if kind == "constexpr"
        else _resolve_modes(
            name,
            _fixed_facts(param, triton_type),
            types,
            dict(cast("tuple[tuple[Fact, Spec], ...]", arg.spec)),
            spec_default,
            baked,
            arg.ptr_range,
        )
    )
    facts = tuple(
        (field, _FACT_AMOUNTS[field])
        for field, mode in zip(FACT_NAMES, modes)
        if mode is Spec.ASSUME
    )
    annotation = CanonicalAnnotation(
        kind,
        types,
        *modes,
        facts,
        power,
        tag,
        triton_typed=bool(triton_type),
        ptr_range=arg.ptr_range,
    )
    return ResolvedParam(name, index, annotation, baked)


def _check_signature_hint(raw: object, name: str) -> None:
    """Accepts a runtime parameter's unannotated or tensor-hinted signature.

    Raises:
        UnsupportedKernel: An `Arg` or `None` (intj's old inline shorthand):
            intj annotations go in `annotations=`.
        ValueError: Any other annotation Triton does not type.
    """
    if raw is inspect.Parameter.empty or _is_tensor_hint(raw):
        return
    text = "".join(raw.split()) if isinstance(raw, str) else None
    if (
        type(raw) is Arg
        or raw is None
        or text == "None"
        or text is not None
        and text.startswith(("Arg(", "intj.Arg("))
    ):
        raise UnsupportedKernel(
            f"intj: parameter {name!r} is annotated {raw!r} in the kernel "
            "signature; intj annotations go in "
            f"make_launcher(annotations={{{name!r}: Arg(...)}})"
        )
    raise ValueError(f"intj: parameter {name!r} has unsupported annotation {raw!r}")


def _fixed_facts(param: Any, triton_type: str) -> dict[str, str]:
    """Returns the facts Triton fixes at NEVER for a runtime parameter, each with why."""
    fixed: dict[str, str] = {}
    if triton_type:
        # Triton's binder keeps a typed parameter's annotated type and never
        # folds 1: `("i32",) + specialize_impl(...)[1:]`
        fixed["equal_to_one"] = f"its Triton type {triton_type}"
    if param.do_not_specialize_on_alignment:
        fixed["aligned_16"] = "do_not_specialize_on_alignment"
    if param.do_not_specialize:  # specialize=False drops the pointer range too
        fixed.update(dict.fromkeys(FACT_NAMES, "do_not_specialize"))
    return fixed


def _baked_types(
    name: str, kind: str, types: tuple[str | None, ...] | None, baked: object
) -> tuple[str | None, ...] | None:
    """Returns the type a baked value fixes.

    A runtime value is checked as `verify_annotation` checks a passed one: one
    declared type, range included; else the type Triton infers, which a union
    must list (any float is an fp32). A typed constexpr takes the narrowest
    declared type that fits.

    Raises:
        ValueError: The value fits no allowed type, or is a pointer.
    """
    if kind == "constexpr":
        if types is None:
            if (
                not isinstance(baked, (_imports.tl.dtype, _imports.JITFunction))
                and type(baked) is not str
            ):
                inferred_type(baked)  # Enforce Triton's scalar integer domain.
            return None
        matching = [ty for ty in types if fits(baked, ty)]
        if not matching:
            raise ValueError(f"intj: parameter {name!r} baked value does not fit type")
        return (min(matching, key=narrowness),)
    inferred = inferred_type(baked)
    if types is None or len(types) != 1:
        if types is not None and inferred not in types:
            raise ValueError(
                f"intj: parameter {name!r} baked value has no allowed type"
            )
        return (inferred,)
    if is_pointer(types[0]):
        raise ValueError(f"intj: parameter {name!r} cannot bake a pointer value")
    if not fits(baked, types[0]):
        raise ValueError(f"intj: parameter {name!r} baked value does not fit type")
    return types


def _resolve_modes(
    name: str,
    fixed: Mapping[str, str],
    types: tuple[str | None, ...] | None,
    entries: Mapping[Fact, Spec],
    spec_default: Spec,
    baked: object,
    ptr_range: bool,
) -> tuple[Spec, Spec, Spec]:
    """Resolves a runtime parameter's facts, in `FACT_NAMES` order.

    A `fixed` fact, or one the type cannot hold, is NEVER; any other takes
    its `spec` entry, else `spec_default`. A baked value then decides each
    `RUNTIME` fact it can hold.

    Raises:
        ValueError: An entry names a fact the type cannot hold, or sets a fixed
            fact to anything but NEVER; a dead `ptr_range`; ONE and DIV16 both
            assumed on an integer; or a baked value breaking an assumed fact.
    """
    # untyped, a value may be an integer or a pointer: every fact applies; an
    # allowlist holds a fact if one of its types does
    branches = types if types is not None else ("i32", "*fp32")
    holds = {
        field: any(fact_applies(branch, field) for branch in branches)
        for field in FACT_NAMES
    }
    for fact, spec in entries.items():
        if not holds[fact.value]:
            raise ValueError(
                f"intj: parameter {name!r}: {fact.name} does not apply to "
                f"type {list(branches)}"
            )
        if fact.value in fixed and spec is not Spec.NEVER:
            raise ValueError(
                f"intj: parameter {name!r}: {fixed[fact.value]} fixes "
                f"{fact.name} at NEVER; {spec.name} is refused"
            )
    # the default fills only the facts the type can hold and Triton leaves
    # open; an entry for any other fact can only be NEVER, checked above
    one, aligned, pointer_range = (
        entries.get(
            Fact(field),
            spec_default if holds[field] and field not in fixed else Spec.NEVER,
        )
        for field in FACT_NAMES
    )
    if ptr_range and (
        pointer_range is Spec.NEVER
        or baked is not UNSET
        or not holds["pointer_range_32"]
    ):
        raise ValueError(
            f"intj: parameter {name!r} has dead ptr_range: it needs a passed "
            "pointer whose RANGE32 is not NEVER"
        )
    for branch in branches:
        if (
            one is Spec.ASSUME
            and aligned is Spec.ASSUME
            and fact_applies(branch, "equal_to_one")
            and fact_applies(branch, "aligned_16")
        ):
            raise ValueError(f"intj: parameter {name!r} has impossible {branch} branch")
    if baked is not UNSET:
        assert types is not None
        ty, number = types[0], cast(int, baked)
        if one is Spec.ASSUME and fact_applies(ty, "equal_to_one") and baked != 1:
            raise ValueError(
                f"intj: parameter {name!r} baked value violates equal_to_one"
            )
        if aligned is Spec.ASSUME and fact_applies(ty, "aligned_16") and number % 16:
            raise ValueError(f"intj: parameter {name!r} baked value violates aligned_16")
        # as Triton specializes a passed int: 1 folds into a constexpr, and a
        # multiple of 16 (0 and negatives too) is divisible by 16
        if one is Spec.RUNTIME and fact_applies(ty, "equal_to_one"):
            one = Spec.ASSUME if baked == 1 else Spec.NEVER
        if aligned is Spec.RUNTIME and fact_applies(ty, "aligned_16"):
            divisible = one is not Spec.ASSUME and number % 16 == 0
            aligned = Spec.ASSUME if divisible else Spec.NEVER
    return one, aligned, pointer_range
```

- [ ] **Step 9: Compare `Spec`s in `intj/specialization.py`**

  Import `Spec` from `.annotation`. Change these lines:

  - Line 59 (`_cache_key_fields`): change
    `mode == "auto" and any(fact_applies(ty, field) for ty in types)` to
    `mode is Spec.RUNTIME and any(...)`.
  - Line 302: change `self._measured = annotation.pointer_range_32 == "auto"` to
    `self._measured = annotation.pointer_range_32 is Spec.RUNTIME`.
  - Line 376: change `assumed_one = annotation.equal_to_one == "assume" and fact_applies(`
    to `assumed_one = annotation.equal_to_one is Spec.ASSUME and fact_applies(`.
  - Line 383: change `mode == "auto" and fact_applies(effective, field)` to
    `mode is Spec.RUNTIME and fact_applies(effective, field)`.
  - Lines 402-403:

```python
                    specialize=any(mode is Spec.RUNTIME for _, mode in modes),
                    align=annotation.aligned_16 is Spec.RUNTIME,
```

  - Lines 413-419:

```python
            if fact_applies(effective, "equal_to_one") and (
                annotation.equal_to_one is Spec.ASSUME
                or annotation.equal_to_one is Spec.RUNTIME
                and value == 1
            ):
                ty = "constexpr"
                if annotation.equal_to_one is Spec.ASSUME:
                    value = 1
```

  - Lines 427-429:

```python
                    and (
                        mode is Spec.ASSUME
                        or mode is Spec.RUNTIME
                        and isinstance(inferred_desc, str)
                        and char in inferred_desc
                    )
```

  - `_TensorRange` docstring (286-296): "nothing unless the parameter's
    pointer-range fact is `RUNTIME` (any other behavior discards Triton's
    answer), and then the tensor's own `ptr_range()` under
    `Arg(ptr_range=True)` when it has one, else the storage size."
  - `compiler_input` docstring (341-352): replace "`auto` ones" with
    "`RUNTIME` ones".

- [ ] **Step 10: Compare `Spec`s in `intj/render/context.py`**

  Change the import to `from ..annotation import CacheKeyField, CanonicalAnnotation, Spec`,
  keeping `DeviceBinding` if Task 3 left it. Then:

```python
# 310 (ranged)
            and p.annotation.pointer_range_32 is Spec.RUNTIME
# 430-432 (_needs_generic_decode)
                a.equal_to_one is not Spec.RUNTIME
                or a.aligned_16 is not Spec.RUNTIME
                or a.pointer_range_32 is not Spec.RUNTIME
# 574-575 (_param_view)
    range_check = (a.pointer_range_32 is Spec.RUNTIME and spec_pointer_range) or (
        a.pointer_range_32 is Spec.ASSUME and verify
    )
# 610-613
        one_code=a.equal_to_one is not Spec.NEVER,
        one_tests_value=a.equal_to_one is Spec.RUNTIME,
        align_code=a.aligned_16 is Spec.RUNTIME,
        range_code=a.pointer_range_32 is Spec.RUNTIME and spec_pointer_range,
# 694-695 (_checks): `fact` stays the plain-str field name the template tests
        for fact, mode in a.fact_modes():
            if mode is Spec.ASSUME:
                checks.append(Check(fact, fact, "ValueError"))
```

- [ ] **Step 11: Check that no stale mode string is left in `intj/`**

  Run:

  ```
  git grep -nE "[!=]= ?['\"](auto|assume|never)['\"]" -- intj
  ```

  Expected: no output.

- [ ] **Step 12: Ignore tensor hints: delete the tensor-only decode **

  - `intj/render/context.py`:
    - Delete `ParamView.tensor_only` and `ParamView.none_ok` (103-104).
    - Delete `tensor_only=a.tensor_only, none_ok=a.none_ok,` (585-586).
    - In `_decoder`, delete `if a.tensor_only: return "tensor"` (640-641).
    - Remove `"tensor"` from the `decoder` field's comment list.
  - `intj/render/entry.c.jinja`, in `decode_auto_argument`. Before:

```
{% if p.tensor_only %}
{% if p.none_ok %}
    } else if (o == Py_None) {
      code = INTJ_B_NONE;
{% endif %}
    } else {
      intj_not_a_tensor(o, intj_param_names[{{ p.index }}], {{ 1 if p.none_ok else 0 }});
      return -1;
    }
{% else %}
    } else if (o == Py_True || o == Py_False) {
      ...unchanged scalar arms...
    }
{% endif %}
```

    After: only the `} else if (o == Py_True || o == Py_False) {` ...
    `}` body, with the four `{% %}` lines and the tensor-only arm gone. In
    `intj_pack`, delete:

```
{% elif p.decoder == 'tensor' %}
  if (intj_decode_tensor(&st->torch, args[{{ p.call_index }}],
                         {{ 'INTJ_WANT_PTR_RANGE' if p.ptr_range else 1 if p.range_check else 0 }},
                         {{ 1 if p.none_ok else 0 }}, intj_param_names[{{ i }}], &{{ d }}) != 0)
    return -1;
```

  - `intj/runtime/intj_runtime.h`:
    - Delete `intj_not_a_tensor` and its comment (724-731).
    - Delete `intj_decode_tensor` (784-798).
    - In the `INTJ_WANT_PTR_RANGE` comment (733), write `Arg(ptr_range=True)`.

  Then run:

  ```
  git grep -nE 'tensor_only|none_ok|intj_not_a_tensor|intj_decode_tensor\b' -- intj
  ```

  Expected: no output. `intj_decode_tensor_checked` remains.

- [ ] **Step 13: Wire `annotations` and `spec_default` through `intj/plan.py`**

  - Imports (19-25): `from .annotation import Arg, ResolvedParam, Spec, canonical_value, resolve_annotations`,
    plus `DeviceBinding` if Task 3 left it. Drop `Constexpr` and the
    `_merge_annotations` import with its pyright ignore.
  - `_check_values`: in `mappings`, change `"extra_annotation": option.extra_annotation`
    to `"annotations": option.annotations`. After the mapping loop, add:

```python
    if isinstance(option.annotations, Mapping):
        for name, arg in cast("Mapping[str, object]", option.annotations).items():
            if type(arg) is not Arg:
                raise TypeError(f"intj: annotations[{name!r}] must be an Arg, got {arg!r}")
    spec_default: object = option.spec_default
    if type(spec_default) is not Spec:
        raise TypeError(
            f"intj: spec_default must be RUNTIME or NEVER, got {spec_default!r}"
        )
    if spec_default is Spec.ASSUME:
        raise ValueError(
            "intj: spec_default=ASSUME is refused: it would compile every integer "
            "argument as the constant 1; use RUNTIME or NEVER"
        )
```

  - `_annotate`. Before:

```python
    extra = option.extra_annotation
    if baked_options:
        extra = {
            **(extra or {}),
            **{n: Constexpr(value=v) for n, v in baked_options.items()},
        }
    resolved = _merge_annotations(kernel, extra)
```

    After:

```python
    annotations = option.annotations
    if baked_options:
        annotations = {
            **(annotations or {}),
            **{n: Arg(value=v) for n, v in baked_options.items()},
        }
    resolved = resolve_annotations(kernel, annotations, option.spec_default)
```

    In its docstring, `Constexpr(value=...)` becomes `Arg(value=...)`.
  - `_baked_options`:
    - The call site passes `option.annotations`.
    - Rename the parameter `extra_annotation` to `annotations`.
    - The `Raises:` line now says "`annotations` names one of them too."
    - The message is
      `f"intj: options {twice} also named in annotations; give a tl.constexpr parameter's value in one of them"`.
  - `_mark_dynamic`: the message is
    `f"intj: dynamic option {p.name!r} is also baked by annotations"`.

- [ ] **Step 14: Update `options.py`, `launcher.py` and `__init__.py`**

  - `intj/options.py`:
    - Import with `from .annotation import Arg, Spec`.
    - In `MakeLauncherOption`, replace `extra_annotation: Mapping[str, object] | None = None`
      with:

```python
    annotations: Mapping[str, Arg] | None = None
    spec_default: Spec = Spec.RUNTIME
```

    - `MakeLauncherKwargs` gets the same two keys:
      `annotations: Mapping[str, Arg] | None` and `spec_default: Spec`.
    - The `__post_init__` snapshot loop runs over `("options", "annotations")`.
  - `intj/launcher.py`, in the `make_launcher` docstring:
    - Line 441 becomes "Parameters baked with `Arg(value=...)` are omitted."
    - Replace the `extra_annotation:` entry with:

```
        annotations: Parameter name -> `Arg`: types, specialization facts
            (`spec`), baked values, `ptr_range` and `power_of_two_or_zero`.
        spec_default: The behavior of every fact that neither Triton's
            `do_not_specialize*`, a Triton type nor an `Arg.spec` entry
            decides: `RUNTIME` (the default) or `NEVER`.
```

  - `intj/__init__.py`:
    - Replace the `.annotation` import with
      `from .annotation import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg`.
    - In the docstring, the annotation export lines become:

```
    Arg: a per-parameter annotation, given in `make_launcher(annotations=)`.
    RUNTIME, ASSUME, NEVER: how a fact specializes (`intj.annotation.Spec`).
    ONE, DIV16, RANGE32: the facts (`intj.annotation.Fact`).
```

    - `__all__` is
      `["make_launcher", "MakeLauncherOption", "ClassGlobalWarning", "Arg", "RUNTIME", "ASSUME", "NEVER", "ONE", "DIV16", "RANGE32", "INT_TYPES", "FLOAT_TYPES", "__version__"]`.
      Tasks 4-5 already dropped `KernelCache` and `TorchAccessMode`.

- [ ] **Step 15: Run the new tests: green**

  Run:

  ```
  PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_annotation.py tests/test_invariant_host.py tests/test_scalar_types.py -q
  ```

  Expected: all pass.
  - `test_keys_and_compiles_as_tritons_binder_specializes` has 12 cases × 2
    truths.
  - `test_do_not_specialize_refuses_a_runtime_or_assume_entry` has 8 cases.

- [ ] **Step 16: Mutation proof, part 1: let `spec_default` win over `do_not_specialize`**

  In `intj/annotation.py::_fixed_facts`, delete these two lines:

```python
    if param.do_not_specialize:  # specialize=False drops the pointer range too
        fixed.update(dict.fromkeys(FACT_NAMES, "do_not_specialize"))
```

  With them gone, a `do_not_specialize` parameter's facts take `spec_default`
  (`RUNTIME`) instead of `NEVER`.

- [ ] **Step 17: Mutation proof, part 2: the binder test catches it**

  Run:

  ```
  PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests/test_invariant_host.py -q -k "binder_specializes and dns"
  ```

  Expected: `4 failed, 2 passed`.
  - `untyped_dns` and `typed_int_dns` fail under both truths with
    `AssertionError: intj compiles unlike Triton for ...`:
    - `untyped_dns`: `n=1` compiles as a constexpr, or an aligned tensor gets
      `tt.divisibility`, while Triton's binder of the `do_not_specialize`
      kernel gives neither.
    - `typed_int_dns`: `n=16` gets `tt.divisibility`.
  - `typed_pointer_dnsa` passes.

- [ ] **Step 18: Mutation proof, part 3: revert and rerun**

  Put the two lines from Step 16 back, unchanged. Do not use
  `git checkout`, which would drop the whole task's uncommitted edits. Rerun
  the Step 17 command.

  Expected: `6 passed`.

- [ ] **Step 19: Migrate `tests/test_launcher.py` and the other test files**

  First list the sites:

  ```
  git grep -nE '\b(Argument|Constexpr|Assume|Exactly|EqualTo|Aligned|PointerRange|AUTO|extra_annotation|_merge_annotations)\b' -- tests benchmarks
  ```

  After Tasks 1-6, expect hits in these files:
  - `tests/test_launcher.py`: most of today's ~300 sites. Most bind sites left
    with Task 3.
  - `tests/test_runtime.py`.
  - `tests/test_grid.py`, `tests/test_delayed.py`,
    `tests/test_launcher_object.py` and `tests/test_return_compiled.py`, where
    any non-bind uses survive.
  - `benchmarks/bench_launch.py` and `benchmarks/bench_ffi_compare.py`.

  Rewrite each hit by this table:

  | old | new |
  |---|---|
  | `extra_annotation=` / `option.extra_annotation` / delayed's `"extra_annotation"` key | `annotations=` / `option.annotations` / `"annotations"` |
  | `Argument(...)`, `Constexpr(...)` | `Arg(...)` with the same `type`, `value`, `ptr_range` and `power_of_two_or_zero` |
  | a `Constexpr` on a parameter not `tl.constexpr` in the kernel | annotate the parameter `tl.constexpr` in the kernel (e.g. `_kernel_from_source(..., "N: triton.language.constexpr")`); the kind now comes only from the signature |
  | `specialize=AUTO`, or no `specialize` | no `spec`. A fact the type cannot hold becomes `NEVER` by itself |
  | `Assume(EqualTo(1))`, `Assume(Aligned(16))`, `Assume(PointerRange(32))`, `Assume(F, G)` | `spec={ONE: ASSUME}`, `spec={DIV16: ASSUME}`, `spec={RANGE32: ASSUME}`, both listed |
  | `specialize=NEVER`, `Exactly()` | `NEVER` for each fact the type holds, and nothing for the rest (they are `NEVER` already): untyped or int+pointer mix: `spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}`; integers: `spec={ONE: NEVER, DIV16: NEVER}`; pointers: `spec={DIV16: NEVER, RANGE32: NEVER}`; float, bool, `None`: no `spec`. Renders the same C as before. Where every runtime parameter of a launcher was `NEVER`, `spec_default=NEVER` with no `spec` is the shorter spelling of the same thing |
  | `Exactly(F...)` | the listed facts `ASSUME`, and every other fact the type holds `NEVER`. Renders the same C as before |
  | inline `x: intj.Argument(...)` / `x: None` in a kernel source | drop it from the signature; use `annotations={"x": Arg(...)}` / `Arg(type=None)` |
  | shorthand values in `extra_annotation` (`tl.constexpr`, `tl.int32`, `None`, `torch.Tensor`) | `Arg()` / `Arg(type=tl.int32)` / `Arg(type=None)` / nothing (ignored) |
  | `_merge_annotations(k, e)` | `resolve_annotations(k, e)`, plus `spec_default` as the third argument where the launcher has one |
  | modes `"auto"`, `"assume"`, `"never"` | `RUNTIME`, `ASSUME`, `NEVER` |
  | `match="dead equal_to_one fact"` etc. | `match="ONE does not apply"` etc. |
  | `match=r"... also named in extra_annotation"` | `... also named in annotations` |

  The runtime check messages (`violates aligned_16`) are unchanged: they are
  rendered C.

  Representative rewrites in `tests/test_launcher.py`:

  1. Imports (44-57): replace the `from intj import (AUTO, NEVER, Aligned, ...)`
     block with `from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg`.
  2. An old `NEVER` on a typed parameter lists only the facts the type holds.
     A float, bool or `None` type holds none, so it needs no `spec`.
     `test_checked_ordinary_types`:

```python
@pytest.mark.parametrize(
    "annotation,good,bad",
    [
        (Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}), 7, 2**31),
        (Arg(type=tl.int1), True, 1),
        (Arg(type=tl.float64), 1.25, 1),
        (Arg(type=None), None, 0),
        (Arg(type=(tl.int32, tl.float32), spec={ONE: NEVER, DIV16: NEVER}), 7, None),
    ],
)
def test_checked_ordinary_types(annotation, good, bad, scalar_kernel):
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": annotation},
        verify_annotation=True,
        no_gpu=True,
    )
```

     The same spelling applies to:
     - `test_checked_ordinary_integer_widths` and
       `test_checked_ordinary_reports_type_and_range_separately`
       (`spec={ONE: NEVER, DIV16: NEVER}`).
     - `test_checked_ordinary_allowlist_is_not_coercion`: `(tl.int8, tl.int64, tl.float64)`
       holds `ONE` and `DIV16`.
     - `test_checked_ordinary_pointer_null_and_dtype`
       (`spec={DIV16: NEVER, RANGE32: NEVER}`).
     - `test_checked_ordinary_pointer_allowlist_rejects_missing_torch_dtype`:
       its pointer+int allowlist holds all three facts.

     `test_ordinary_unannotated_none_and_never`'s untyped `x` holds all three
     facts. Spell it
     `never_launch = make_launcher(scalar_kernel, spec_default=NEVER, no_gpu=True)`.
  3. Constexpr rows on `scalar_kernel` take a signature column.
     `test_checked_failures_precede_cold_and_hot_lookup` (its `bind_device`
     parameter is gone with Task 3):

```python
@pytest.mark.parametrize(
    "signature,annotation,bad,error,constraint",
    [
        ("x", Arg(type=tl.int8, spec={ONE: NEVER, DIV16: NEVER}), True, TypeError, "type"),
        ("x", Arg(type=tl.int8, spec={ONE: NEVER, DIV16: NEVER}), 128, OverflowError, "range"),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME}), 2, ValueError, "equal_to_one"),
        ("x", Arg(type=tl.int32, spec={DIV16: ASSUME}), 17, ValueError, "aligned_16"),
        (
            "x: triton.language.constexpr",
            Arg(type=tl.int8, power_of_two_or_zero=True),
            3,
            ValueError,
            "power_of_two_or_zero",
        ),
    ],
)
def test_checked_failures_precede_cold_and_hot_lookup(
    tmp_path, monkeypatch, signature, annotation, bad, error, constraint
):
    monkeypatch.setattr("intj.render.module._LOADED", {})
    kernel = _kernel_from_source(tmp_path, "scalar_kernel", signature)
    factory = make_launcher(
        kernel, annotations={"x": annotation}, no_gpu=True, verify_annotation=True
    )
    # ... unchanged
```

     The same signature-column treatment applies to:
     - `test_baked_constraints_fail_before_materialization`.
     - The `scalar_kernel`/`device_kernel` uses of `Constexpr(type=tl.int32)`
       (461, 495, 593, 679, 814), each through a kernel with
       `x: triton.language.constexpr`. Keep the kernel name, so the render-dump
       file name pairs up.
  4. The `power_kernel` fixture (278-279) becomes
     `_kernel_from_source(tmp_path, "power_kernel", "N: triton.language.constexpr")`.
     Its tests drop `Constexpr()` and keep only the typed `Arg`s.
     `test_bare_constexpr_preserves_descriptor_and_binary64` is parametrized
     `("annotation", [None, Arg()])` and passes
     `annotations=None if annotation is None else {"N": annotation}`.
  5. The parity helpers (3588-3617, 3703-3708):

```python
def _triton_facts(jit_func, args):
    spec = triton_specialization(jit_func, args)
    facts = {}
    for name in ("x", "s"):
        ty, desc = spec[jit_func.arg_names.index(name)]
        if ty == "constexpr":
            facts[name] = (ONE,)  # an integer 1, folded
        elif isinstance(desc, str):
            facts[name] = tuple({"D": DIV16, "S": RANGE32}[char] for char in desc)
        else:
            facts[name] = ()
    return facts


def _exactly(jit_func, name, held, **fields):
    """`Arg` assuming `held` and NEVER for every other fact the parameter's type holds."""
    from intj.scalar_types import fact_applies, inferred_type

    param = jit_func.params[jit_func.arg_names.index(name)]
    ty = param.annotation_type or (
        inferred_type(fields["value"]) if "value" in fields else None
    )
    holds = [f for f in (ONE, DIV16, RANGE32) if ty is None or fact_applies(ty, f.value)]
    return Arg(spec={f: ASSUME if f in held else NEVER for f in holds}, **fields)


def _parity_annotations(jit_func, facts):
    # RUNTIME, then the facts Triton gives x and s: assumed, assumed with every
    # other fact NEVER, or NEVER where it gives none
    yield None
    yield {name: Arg(spec=dict.fromkeys(held, ASSUME)) for name, held in facts.items()}
    yield {
        "f": _exactly(jit_func, "f", ()),
        **{name: _exactly(jit_func, name, held) for name, held in facts.items()},
    }
    unspecialized = [name for name, held in facts.items() if not held]
    if unspecialized:
        yield {
            "f": _exactly(jit_func, "f", ()),
            **{name: _exactly(jit_func, name, ()) for name in unspecialized},
        }


def _baked_annotations(jit_func, args):
    # bake s = args[2]: RUNTIME, then the facts Triton gives it, assumed alone
    # or with every other fact NEVER
    value, facts = args[2], _triton_facts(jit_func, args)["s"]
    yield Arg(value=value)
    yield Arg(value=value, spec=dict.fromkeys(facts, ASSUME))
    yield _exactly(jit_func, "s", facts, value=value)
```

     Callers pass `_parity_annotations(jit, _triton_facts(jit, args))`. The
     annotated launcher in `test_compiled_kernel_hash_matches_triton_launch`
     uses `annotations={n: Arg(spec=dict.fromkeys(f, ASSUME)) for n, f in facts.items()}`.
  6. Replace `test_tensor_annotated_param_takes_only_a_tensor` and
     `test_optional_tensor_param_takes_a_tensor_or_none` (5394-5435) with:

```python
@pytest.mark.parametrize("kernel", [axpy_tensor, axpy_optional])
def test_tensor_hints_are_ignored_at_launch(kernel):
    """A tensor-hinted parameter keys and launches as an unhinted one, ints too."""
    hinted, plain = make_launcher(kernel), make_launcher(axpy)
    x = torch.randn(64, device="cuda")
    y = torch.nn.Parameter(torch.randn(64, device="cuda"))
    o = torch.empty(64, device="cuda")
    hinted(0, 0, 1, x, y, o, 64, 2.0, True, None, 64)
    torch.testing.assert_close(o, 2.0 * x + y.detach())
    device = torch.cuda.current_device()
    for args in ((x, y, o, 64, 2.0, True, None, 64), (x, 16, o, 64, 2.0, False, None, 64)):
        assert hinted.__self__.spec_key(device, *args) == plain.__self__.spec_key(
            device, *args
        )
```

     In `test_spec_key_is_never_coarser_than_triton`'s docstring, replace
     "(tensor-only decode, auto path)" with "(hints Triton and intj ignore)".
  7. `_make_render_key` (4972-4977) and `tests/test_runtime.py` (229-232): build
     `CanonicalAnnotation` by keyword:

```python
    ordinary = CanonicalAnnotation(
        kind="argument",
        types=None,
        equal_to_one=RUNTIME,
        aligned_16=RUNTIME,
        pointer_range_32=RUNTIME,
        facts=(),
        power_of_two_or_zero=False,
        baked_value=(),
    )
    # what resolve_annotations gives a constexpr: no fact applies
    constexpr = dataclasses.replace(
        ordinary,
        kind="constexpr",
        equal_to_one=NEVER,
        aligned_16=NEVER,
        pointer_range_32=NEVER,
    )
```

     In `test_runtime.py`:
     - `_AUTO = CanonicalAnnotation(...)` as `ordinary` above.
     - `_NEVER = dataclasses.replace(_AUTO, equal_to_one=NEVER, aligned_16=NEVER, pointer_range_32=NEVER)`,
       which is what the resolver gives a `do_not_specialize` int.
     - `_CONSTEXPR` as `constexpr` above.
     - Import with `from intj import NEVER, RUNTIME`.

     The hand-built keys only feed `key_layout`, where these modes place the
     same fields.
  8. The delayed and options tests (6960-7015):
     - `annotations={"num_warps": Arg(value=8)}`.
     - The delayed results return `"annotations": {"num_warps": Arg(value=4)}`
       and `{"num_warps": Arg(type=tl.int32)}`.
     - The match is `r"options \['num_warps'\] also named in annotations"`.
     - In `tests/test_launcher_object.py`'s snapshot test (232-242):
       `annotations=annotations`, `annotations["n"] = Arg(value=5)` and
       `assert option.annotations == {...}`.

  Run:

  ```
  PYTHONPATH=$PWD:$PWD/tests $V/bin/python -m pytest tests -q
  ```

  Hold a GPU lock. Expected: all pass.

- [ ] **Step 20: Migrate the benchmarks**

  `benchmarks/bench_launch.py`:
  - Imports: `from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, Arg, make_launcher`.
  - `row()` passes `make_launcher(noop, annotations=annotation, ...)`.
  - Replace the annotation tables in `main()`:

```python
    pointer = tl.pointer_type(tl.float32)
    fixed: dict[str, Arg] = {
        name: Arg(type=pointer, spec={DIV16: ASSUME, RANGE32: ASSUME})
        for name in ("x", "y", "o")
    }
    fixed.update(
        n=Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
        a=Arg(type=tl.float32),  # a float holds no fact: NEVER already
        BLOCK=Arg(type=tl.int32),
    )
    reduced: dict[str, Arg] = {
        name: Arg(type=pointer, spec={DIV16: NEVER, RANGE32: NEVER})
        for name in ("x", "y", "o")
    }
    reduced.update(n=fixed["n"], a=fixed["a"], BLOCK=fixed["BLOCK"])
```

  - The `"baked"` row passes
    `{**fixed, "n": Arg(type=tl.int32, value=n, spec={ONE: NEVER, DIV16: NEVER}), "BLOCK": Arg(type=tl.int32, value=128)}`.
  - `typed_n = {"n": Arg(type=tl.int32)}`.
  - Delete the `"tensor annotated"` and `"generic tensor ann"` rows and the
    `tensors` dict. Those hints are ignored now, so the rows would repeat
    `auto map` and `generic`.
  - The `fixed` pointers' `ONE` is now `NEVER`, where it used to be `auto`.
    That drops a constant-folded dead branch, so the hit path is unchanged.

  `benchmarks/bench_ffi_compare.py`:
  - Imports: `from intj import NEVER, Arg, make_launcher`.
  - The sweep table becomes `f"a{i}": Arg(type={...}[kind])`, and the mixed
    table becomes `Arg(type=tl.pointer_type(tl.float32))`,
    `Arg(type=tl.int32)` and `Arg(type=tl.float32)`.
  - Each `make_launcher(..., extra_annotation=annotation)` there becomes
    `make_launcher(..., annotations=annotation, spec_default=NEVER)`. Every
    parameter there was `NEVER`, so `spec_default=NEVER` spells the same modes
    as the per-fact entries.

  Run:

  ```
  PYTHONPATH=$PWD $V/bin/python benchmarks/bench_launch.py --no-gpu --iters 2000 --batches 3
  ```

  Expected: every row prints, with no exception.

- [ ] **Step 21: Confirm nothing references the removed names**

  `git grep` searches tracked files only. A plain `grep -rn ci/` would hit
  `ci/out/`, which holds ignored copies of old tests. The historical records
  (`docs/superpowers/` and `benchmarks/journals/`) keep the old names on
  purpose.

```
git grep -nE '\b(Argument|Constexpr|Assume|Exactly|EqualTo|Aligned|PointerRange|SpecializationPolicy)\(|\b(AUTO|extra_annotation|_merge_annotations|tensor_only|none_ok|intj_not_a_tensor)\b|\bintj_decode_tensor\(' -- intj tests benchmarks/*.py ci docs/Usage.md README.md AGENTS.md TODO.md MIGRATION_GAP.md CONCETPS.md benchmarks/AGENTS.md ':!tests/render_expect'
git grep -nE '^\s+(Argument|Constexpr|Assume|Exactly|EqualTo|Aligned|PointerRange|Annotation|SpecializationPolicy),$|import .*\b(Argument|Constexpr|Assume|Exactly|EqualTo|Aligned|PointerRange|Annotation|SpecializationPolicy)\b' -- intj tests benchmarks/*.py ':!tests/render_expect'
git grep -nE "[!=]= ?['\"](auto|assume|never)['\"]" -- intj tests ':!tests/render_expect'
```

  Expected: all three print nothing.

- [ ] **Step 22: Update the docs**

  `docs/Usage.md`:

  - **`## make_launcher` code block.** The import line becomes
    `from intj import RUNTIME, make_launcher`. Replace the `extra_annotation=None, ...`
    line with:

```
    annotations=None,      # parameter name -> Arg
    spec_default=RUNTIME,  # a fact's behavior when nothing else decides it: RUNTIME or NEVER
```

  - **`### Argument passing`.** The "baked" bullet becomes:
    "- baked: `annotations={"BLOCK": Arg(value=128)}` fixes the value in the
    module, as does `options=` for a `tl.constexpr` parameter named like a
    compile option."
  - **`#### extra_annotation`.** Rename it to
    "#### `annotations` and `spec_default`", with the body: "`annotations`
    maps parameter names to `Arg`s: types, specialization facts and baked
    values. `spec_default` is the behavior of every fact nothing else decides:
    `RUNTIME` (the default) or `NEVER`. See
    [Argument annotations](#argument-annotations)."
  - **`#### verify_annotation`.** "`PointerRange(32)` means the entire
    underlying storage" becomes "`RANGE32` means the entire underlying
    storage".
  - **`## Argument annotations`** (442 to the end of the "Pointer range"
    subsection; Task 3 already removed "Bound values"). Replace it with the
    block below.

~~~markdown
## Argument annotations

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

### Where they go

intj annotations go only in `annotations=`, one `Arg` per parameter name. An
`Arg`, or `None`, written in the kernel signature raises `UnsupportedKernel`
at `check()`. The signature keeps Triton's meaning:

| written | means |
|---|---|
| `tl.constexpr` | a constexpr parameter |
| a type Triton recognizes (`n: int`, `tl.int64`, `"tl.int64"`, `x: tl.pointer_type(...)`, ...) | a Triton-typed parameter: see [Triton-typed parameters](#triton-typed-parameters) |
| `torch.Tensor`, `tl.tensor`, `Optional[...]`, `... \| None` | nothing: ignored, as Triton ignores them |
| anything else | `ValueError` at `check()` |

### `Arg`

Every field is optional and keyword-only. The signature decides the kind; a
field given for the other kind raises `ValueError` at `check()`:

| field | of | meaning |
|---|---|---|
| `type` | both | one dtype, or a tuple allowlist such as `INT_TYPES` (`tl.int32`, `tl.int64`, `tl.uint64`) or `FLOAT_TYPES` (`tl.float32`). Omitted keeps Triton's inference. On a runtime parameter it checks the inferred type; on a constexpr it picks the narrowest type that fits, then the name. Neither converts the value. Refused on a Triton-typed parameter. |
| `spec` | runtime | a mapping of fact to behavior: see [Specialization facts](#specialization-facts) |
| `value` | both | bakes the value into the module and removes the parameter from the call |
| `ptr_range` | runtime pointer | reads a tensor's `ptr_range()` as Triton does: see [Pointer range](#pointer-range-ptr_rangetrue) |
| `power_of_two_or_zero` | constexpr | keys an integer in one byte: 0 is 0, `2**k` is `k+1`, `-2**k` is `0x80 \| (k+1)`. Other values are refused under `verify_annotation`, else may share a binary. |

### Types

(The existing dtype table and paragraphs, with the column headers `Argument`
and `Constexpr` renamed `runtime` and `constexpr`, `Argument(type=...)`
spelled `Arg(type=...)`, and `Argument(value=...)` spelled `Arg(value=...)`.)

### Triton-typed parameters

A parameter Triton types (`n: tl.int64`, `n: int`, `x: tl.pointer_type(...)`)
takes its signature type from the annotation, not from the value. Its values
convert as Triton's launcher converts them: `3` into a `float` is `3.0`;
`2.5` into an `int` raises `TypeError`; beyond 64 bits raises
`OverflowError`; narrower integers truncate; a pointer takes a tensor of any
dtype, `None` or a non-negative int address; a signed integer takes what has
`__index__`. `verify_annotation` adds no check. The type decides what the
kernel computes, so:

- `Arg(type=...)` raises `ValueError` at `check()`.
- `ONE` is `NEVER`; a `spec` entry setting it to `RUNTIME` or `ASSUME`
  raises `ValueError`. Triton never folds a typed 1: folded, `n` would become
  a constant Triton types as `int32`, so `tl.program_id(0) * n` would compute
  in 32 bits.
- `DIV16` and `RANGE32` resolve as below: they change no type.
- A typed float or bool gets no fact.

### Specialization facts

A **fact** is one property Triton compiles differently; no other value can
be one:

| fact | holds when | applies to | compiles as |
|---|---|---|---|
| `ONE` | the value is 1 | integers | a constexpr 1 |
| `DIV16` | the value or data pointer is a multiple of 16 | integers, pointers | `tt.divisibility = 16` |
| `RANGE32` | the tensor's storage is under 2 GiB | pointers (keyed on AMD) | `tt.pointer_range = 32` |

Each (argument, fact) has one behavior, an `intj.annotation.Spec` exported
as three constants:

| behavior | compiled in | keyed |
|---|---|---|
| `RUNTIME` | when the call's value has it | yes |
| `ASSUME` | always; a promise unless `verify_annotation=True` | no |
| `NEVER` | never | no |

Each fact of a runtime parameter resolves on its own:

1. Triton's `do_not_specialize` fixes all three facts at `NEVER`,
   `do_not_specialize_on_alignment` fixes `DIV16`, and a Triton type fixes
   `ONE`. A `spec` entry setting a fixed fact to `RUNTIME` or `ASSUME` raises
   `ValueError` at `check()`; `NEVER` agrees.
2. Otherwise, the fact's `spec` entry.
3. Otherwise, `spec_default`: `RUNTIME`, the default, or `NEVER`. `ASSUME`
   raises `ValueError` at `check()`: it would compile every integer as the
   constant 1.

`spec_default` fills only facts the type can hold. A fact the declared,
baked or Triton type cannot hold is `NEVER` whatever `spec_default` is:
`ONE` on a pointer, `RANGE32` on an integer, any fact on a float, a bool,
`None` or a constexpr. A `spec` entry naming such a fact raises `ValueError`
at `check()`.

Without a declared or Triton type, a parameter may be an integer or a
pointer, so it holds all three facts. An allowlist holds a fact if one of its
types does. Assuming both `ONE` and `DIV16` on an integer is refused. A baked
integer's `RUNTIME` facts resolve from its value, as Triton specializes a
passed one.

```python
@triton.jit(do_not_specialize_on_alignment=["x"])
def k(x, n): ...

make_launcher(k, annotations={"x": Arg(spec={RANGE32: ASSUME})})  # DIV16 stays NEVER
make_launcher(k, annotations={"x": Arg(spec={DIV16: NEVER})})     # fine: agrees
make_launcher(k, annotations={"x": Arg(spec={DIV16: ASSUME})})    # ValueError at check()
make_launcher(k, spec_default=NEVER)                              # nothing keyed, nothing compiled in
```

On an aligned typed pointer, `spec={RANGE32: ASSUME}` still compiles
`tt.divisibility = 16`, because its `DIV16` is `RUNTIME`. Add `DIV16: NEVER`
to get what a hand-written `ASTSource` attrs entry states; the pointer's
`ONE` is `NEVER` already.

### Pointer range: `ptr_range=True`

(The existing text, with `Argument(ptr_range=True)` spelled
`Arg(ptr_range=True)`, "an `AUTO` fact on AMD, or an assumed one" spelled
"a `RUNTIME` `RANGE32` on AMD, or an `ASSUME`d one", and the closing list
reading "(a non-pointer, `NEVER`, `do_not_specialize`, a baked value)".)
~~~

  The rest of `docs/Usage.md`:
  - **`## Not supported`**: change "Unsupported parameter annotations" to
    "Unsupported parameter annotations (an `Arg` in the kernel signature
    included)".
  - **`## How a launch works`**, step 2: if Task 5 left the sentence
    "The direct `AUTO` path accumulates", it becomes "The unannotated path
    accumulates".
  - **`## Correctness`**: change "(`NEVER` where it derives none, `Assume` of
    what it derives)" to "(`NEVER` where it derives none, `ASSUME` of what it
    derives)".

  `README.md`, line 155: `Argument(ptr_range=True)` becomes
  `Arg(ptr_range=True)`.

  `AGENTS.md`, in "## The invariant": after "Its `test_host_invariant_catches_*`
  tests are the mutation proofs.", append: "Its binder cases `untyped_dns` and
  `typed_int_dns` fail if `spec_default` ever outranks `do_not_specialize`.
  To see it, delete the `do_not_specialize` line of `annotation._fixed_facts`."

  `TODO.md`, `MIGRATION_GAP.md`, `CONCETPS.md`, `ci/AGENTS.md` and
  `benchmarks/AGENTS.md` name none of the changed APIs. Re-run the Step 21
  greps to confirm.

- [ ] **Step 23: Type-check**

  Run:

  ```
  pyright --pythonpath $V/bin/python
  ```

  Expected: `0 errors`.

- [ ] **Step 24: Run the verification gate (Global Constraints) with DUMP=task-7**

  Expected render-dump result, parent (Task 6) against Task 7, with blank lines
  dropped. A fact the type cannot hold now reaches the C as `NEVER` instead of
  `"auto"`, so dead blocks drop out.

  - **Same.**
    - Every kernel whose runtime parameters are all untyped and unbaked: they
      hold every fact, and `RUNTIME` gives the same booleans as `"auto"`.
    - Triton-typed pointers: their `ONE` was already `NEVER`.
    - Triton-typed integers on `HostBackend` builds (`no_gpu=True`, and the
      `host-cuda` truth): `range_code` needs a backend that keys the pointer
      range.
    - Constexpr modes, which the template never reads.
    - Every old per-argument `NEVER`/`Exactly` migrated to per-fact entries,
      and every all-`NEVER` launcher migrated to `spec_default=NEVER`.
    - The `power_kernel`/`scalar_kernel` constexpr tests, now declared
      `tl.constexpr` under the same kernel name.
  - **Deletions-only.** A dead arm is removed and nothing else changes:
    - Triton-typed bool and float parameters lose the `align_code` block
      (`if ((d.bits & 15u) == 0 && intj_has_facts(...)) {...}`) on every
      backend, and the `range_code` block on pointer-range backends.
      Triton-typed integers lose `range_code` on pointer-range backends.
      Their `typed_int`/`typed_float` decoders take no range flag. Examples:
      - `test_invariant_host.py::test_keys_and_compiles_as_tritons_binder_specializes`,
        cases `typed_int`, `typed_i8`, `typed_u64` (`range-hip` truth only),
        `typed_bool` and `typed_float`.
      - The `typed` parity kernel in `test_launcher.py`, on HIP.
    - intj-typed pointer parameters without an old `NEVER`
      (`Arg(type=tl.pointer_type(...))`, the `argument_pointer` binder case,
      pointer/`None` allowlists) lose the
      `if (intj_integer_type(type_i)...) { code = INTJ_B_ONE; } else` arm.
    - Baked runtime parameters (`decoder == 'baked'`, no range flag) lose the
      arms of the facts their baked type cannot hold.
    - intj-typed float, bool or `None` parameters on `HostBackend` builds lose
      the `one_code` and `align_code` arms.
  - **Changed.**
    1. Tensor-hinted kernels (Step 12) now render the unhinted kernel's C. The
       exact-tensor arms and the `intj_decode_tensor` call are gone.
       - `test_invariant_host.py::test_axpy_keys_as_triton_compiles[*tensor_*|*optional_*]`.
       - `test_launcher.py::test_spec_key_is_never_coarser_than_triton[*tensor_*|*optional_*]`.
    2. On backends that key the pointer range (HIP GPU builds, and the
       `range-hip` truth's `PointerRangeHost` in `test_invariant_host.py`):
       - Which parameters: those decoded by `intj_decode_argument` whose
         declared types hold no pointer (an intj `type=` of integers, floats,
         bool or `None`, or such an allowlist), and whose old `RANGE32` was not
         `NEVER`.
       - What changes: the `want_size` argument of that call drops from `1` to
         `0`, besides the deleted `range_code` block.
       - Why: `range_check` is `RANGE32 is RUNTIME and spec_pointer_range`,
         and `RANGE32` is now `NEVER`. The module stops reading the storage
         size of a tensor wrongly passed to a parameter declared non-pointer,
         whose range it keys nowhere and compiles nowhere.
       - Examples:
         - The `*_generic` axpy kernels (their `n` is
           `Arg(type=(tl.int32, tl.int64, tl.uint64))`) carry this on top of
           item 1.
         - Any `test_launcher.py` GPU test whose launcher has
           `Arg(type=tl.int32)`, `Arg(type=tl.float64)` or
           `Arg(type=(tl.int32, tl.int64))` and no `NEVER`, on HIP.
       - Check for each such file:
         `diff <(grep -v '^\s*$' OLD) <(grep -v '^\s*$' NEW) | grep '^>'`
         must print only lines consisting of `0,` (the indented `want_size`
         argument of `intj_decode_argument(`).
    3. `test_invariant_host.py::test_random_annotations_key_as_triton_compiles[*]`:
       the draw changed (`_SPECS`).
  - **Unpaired.** These test ids have no file on the other side and are
    expected:
    - tests renamed or deleted in Steps 2-3, Step 19 rewrite 6, and the
      `test_launcher.py` tensor-only tests;
    - the new ids from Steps 1 and 4.

- [ ] **Step 25: Commit**

```
git add -A intj tests benchmarks docs/Usage.md README.md AGENTS.md
git commit -m "$(cat <<'EOF'
annotations: Arg, Spec (RUNTIME/ASSUME/NEVER), ONE/DIV16/RANGE32

make_launcher takes annotations= (name -> Arg) and spec_default
(RUNTIME or NEVER) instead of extra_annotation. Each fact of a runtime
argument resolves on its own: do_not_specialize*, and a Triton type for
ONE, fix it at NEVER (a RUNTIME/ASSUME entry there is a ValueError), then
the Arg's spec entry, then spec_default. A fact the type cannot hold is
NEVER whatever the default. CanonicalAnnotation holds one Spec per fact;
the key layout is unchanged. The kind comes only from the
kernel signature. An Arg in the signature raises UnsupportedKernel, and
torch.Tensor / tl.tensor / Optional hints are ignored, as Triton ignores
them, so the tensor-only decoder goes.

Removed: Argument, Constexpr, Annotation, SpecializationPolicy, AUTO,
Assume, Exactly, Fact, EqualTo, Aligned, PointerRange, extra_annotation.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

### Task 8: Launch A/B against `develop`, and the branch's test status

**Files:**
- Create: `benchmarks/journals/2026-11-29_simplified-ab_0_<short sha of the simplified HEAD>.md`
- Modify: `README.md` — the "Tested combinations" table and the line under it.

**Interfaces:**
- Consumes: `benchmarks/bench_launch.py --readme` and `--last-key` as left by Tasks 2-5 (the `--readme` torch-mode table has one row, `STATIC_COMPILE`, after Task 5).
- Produces: nothing later tasks use.

- [ ] **Step 1: Export both sides**

```bash
export V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
rm -rf /tmp/intj-ab && mkdir -p /tmp/intj-ab/develop /tmp/intj-ab/simplified
git archive develop | tar -x -C /tmp/intj-ab/develop
git archive simplified | tar -x -C /tmp/intj-ab/simplified
git rev-parse --short develop simplified
```
Expected: two short SHAs (`376e6ca` for `develop`).

- [ ] **Step 2: Run the A/B, holding one GPU lock for the whole run (`locking-gpus` skill)**

Each side gets its own `TRITON_HOME`, so neither reads the other's modules. Three rounds, alternating sides:

```bash
for round in 1 2 3; do
  for side in develop simplified; do
    cd /tmp/intj-ab/$side
    TRITON_HOME=/tmp/intj-ab/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --readme --iters 20000 --batches 7 \
      > /tmp/intj-ab/$side-readme-$round.txt
    TRITON_HOME=/tmp/intj-ab/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --last-key --iters 100000 --batches 9 \
      > /tmp/intj-ab/$side-lastkey-$round.txt
  done
done
cd /mnt/nvme2/jinpli/workspace/home/jinpli/development/intj
```
Expected: 12 output files, each with the launch table (`--readme`) or the repeated/alternating key rows (`--last-key`).

- [ ] **Step 3: Compare**

For each row both sides print (`grid=(1,)`, `grid=(0,)`, argument decoding + spec key, `STATIC_COMPILE` decode, and every `--last-key` row), take the median of the three rounds per side. The hit path is unchanged, so every simplified median is within ±2 ns of develop's, or within ±2% for rows above 100 ns (the `grid=(1,)` rows include the driver call). A row outside that band is a regression to bisect over Tasks 1-7 (rerun this step on the `git archive` of each task's commit), not a number to record and move on from.

- [ ] **Step 4: Write the journal**

`benchmarks/journals/2026-11-29_simplified-ab_0_<sha>.md`, following the sections of `benchmarks/journals/2026-11-24_review-fixes-ab_0_b9da963.md`: a title naming both SHAs; Environment (CPU and `taskset -c 0`, MI308X `gfx942` and the locked GPU index, Python, torch and Triton versions, one `TRITON_HOME` per side, date and time, load average, `CUDA: untested.`); Command (the loop from Step 2); Results (one table per mode: row, develop median, simplified median, delta in ns and %); the three rounds' raw numbers; one sentence stating whether every row is inside the Step 3 band.

- [ ] **Step 5: README status**

In `README.md`, the "Tested combinations" table: in the `3.12 | 3.8.0 | 2.14.1+cu130` row, replace the Coverage cell `Full GPU test suite on sm_89 (RTX 4080 SUPER)` with `Untested on this branch; last full GPU suite on sm_89 at develop 376e6ca`. Replace the sentence "AMD is tested on gfx942 and NVIDIA on sm_89 (Ada); both run the full GPU test suite." with:

```markdown
AMD is tested on gfx942 (full GPU test suite). NVIDIA sm_89 (Ada) ran the full GPU test suite at
`develop` 376e6ca and is untested on this branch.
```

- [ ] **Step 6: Run gate steps 1 and 3 (Global Constraints)**

This task changes no code, so the GPU suite and the render dump (gate steps 2 and 4) are not rerun.

- [ ] **Step 7: Commit**

```bash
git add README.md benchmarks/journals/2026-11-29_simplified-ab_0_*.md
git commit -m "bench: launch A/B of the simplified branch against develop

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Risks and open points

### Tasks 1-2
- Task 2 also removes the tuned-only miss protocol: `_compile_miss`'s `stream`/`controls`, the record's `deps`/`computed`/`meta`, and `intj_fill`'s result. The spec does not name this. Dropping it means reverting Step 14's `intj_fill` to the old call shape and replacing Step 24's expected set.
- Step 24 reads the task-1 and task-2 dump directories (`$DUMPS/task-1`, `$DUMPS/task-2`); keep every task's dump until the branch is done.
- `review/structure.md` still describes `TunedLauncher` and the compat bridge. It is outside the doc list, so both tasks leave it stale.
- `test_launcher.py` edits (Step 17) were type-checked and formatted, not run: the file needs a GPU to collect.

### Tasks 3, 4, 6
- Task 6's `plan._PYTHONS` (3.10-3.14) admits 3.13t, which stays untested.
- Line hints are as of 377e2fb, but Tasks 2 and 5 rewrite the same blocks: `key_layout` arguments, `intj_walk`/`intj_fill`, `build_plan`, `test_python_compat.py`. Apply only each task's part, anchored on symbol names.
- Task 3 renames tests and drops parametrizations, so `render_dump.py` exits 1 on the listed `only-new` files; Step 18's check maps them.
- These remain untested: the full CI image rebuild after Task 6, and `bench_kernel_cache.cpp`, which is hand-built only after Task 4. No gate has run yet: the tasks were prototyped in scratch copies only.

### Task 5
- Suite time grows by an unmeasured amount. Every former INTERPRETER/RUNTIME_SHIM test module is now a C++ build, and `test_invariant_host.py` builds many.
- Nothing at runtime validates `dtype_code`'s ctypes THPDtype read any more. INTERPRETER's `intj_dtype_selfcheck` is gone, and STATIC_COMPILE never ran it. `test_dtype_code_matches_torch` now checks the name bytes.
- STATIC_COMPILE loses its load-time cdata cross-check against the deleted table; only `cpp_detect`, a test and a dev tool, checks `intj_thpvariable.h`.
- Edits to tests that Tasks 2-4 also touch are written against their assumed results: `test_repeated_key_…`, `test_render_key_tracks_…`, the bench_ffi sweep and `digest_flags`. The Step 22 greps catch leftovers.
- `tomli` leaves `dependencies`, but 3.10 tests still import it. The `python_intf` docs are edited, although Task 6 deletes them.

### Task 7
- Step 24 change 2: on pointer-range backends, `intj_decode_argument`'s `want_size` goes from `1` to `0` for non-pointer intj-typed parameters. That is a `changed` line, not a deletion; the gate needs the `grep '^>'` check from Step 24 (or a normalizer) to accept it.
- Step 12 removes the exact-tensor `TypeError`, which is a user-visible relaxation, as the spec decides.
- The kind comes only from the signature, so users or tests that made an unannotated parameter a constexpr through `extra_annotation`'s `Constexpr` break (`power_kernel`, `scalar_kernel` constexpr rows). An inline `x: None` now raises `UnsupportedKernel`.
- Step 19 cannot keep to 2-5 minutes per step: `tests/test_launcher.py` has about 300 sites today. Budget 1-2 hours, depending on how many bind sites Task 3 already removed.
- `test_random_annotations_key_as_triton_compiles` now rejects more draws (listed facts that do not apply); confirm each seed still keys more than 100 cases.
