# BitLesson Knowledge Base

This file is project-specific. Keep entries precise and reusable for future rounds.

## Entry Template (Strict)

Use this exact field order for every entry:

```markdown
## Lesson: <unique-id>
Lesson ID: <BL-YYYYMMDD-short-name>
Scope: <component/subsystem/files>
Problem Description: <specific failure mode with trigger conditions>
Root Cause: <direct technical cause>
Solution: <exact fix that resolved the problem>
Constraints: <limits, assumptions, non-goals>
Validation Evidence: <tests/commands/logs/PR evidence>
Source Rounds: <round numbers where problem appeared and was solved>
```

## Entries

<!-- Add lessons below using the strict template. -->

## Lesson: anchor-cut-deletes-neighbors
Lesson ID: BL-20261129-anchor-cut-deletes-neighbors
Scope: scripted deletions in intj/*.py, intj/render/entry.c.jinja, tests (plan steps that say "delete X")
Problem Description: Deleting a function by slicing from its `def` to the next anchor (`t.index("def A"):t.index("def C")`) also deleted an unrelated helper B that sat between them (`_type_code` between `_levels` and `_param_view` in render/context.py); every caller of B became undefined.
Root Cause: The end anchor was the next function the plan named, not the next definition in the file.
Solution: Use the immediately following definition as the end anchor, then list deleted definitions with `git diff | grep -E '^-(def |    def |static |class |typedef)'` and compare against the plan's delete list before running tests; restore anything unlisted from `git show HEAD:<file>`.
Constraints: pyright catches Python fallout but not a deleted Jinja macro or C helper that nothing references any more; the diff listing covers those.
Validation Evidence: pyright reported 5 `"_type_code" is not defined` errors; after restoring it, pyright 0 errors and the deleted-definition list matched Task 2's delete list exactly.
Source Rounds: 0

## Lesson: gate-in-scratch-worktree
Lesson ID: BL-20261129-gate-in-scratch-worktree
Scope: verification gate (full pytest suite + render dump) for the simplified-intj plan
Problem Description: A full gated suite takes 6-20 min, and editing the working tree while it runs corrupts the run (tests import intj lazily from the tree), so tasks serialize on the suite.
Root Cause: One working tree serves both the gate run and the next task's edits.
Solution: Prepare task N+1 in a detached `git worktree add --detach /tmp/intj-wt <base>`; run its gate there under its own GPU lock while task N's gate runs on the main tree. Render dumps hold no absolute paths except `intj_dlopen("...")`, which the comparer normalizes, and test ids are rootdir-relative, so dumps from either tree compare. Land on the branch with `git cherry-pick` only after the gate passes, and confirm `git diff HEAD <scratch-commit>` is empty. To gate task N+1 while task N's candidate is still staged in the real index, build N+1's tree through a temporary index (`cp .git/index /tmp/x.index; GIT_INDEX_FILE=/tmp/x.index git add -u <paths> && git add <new files>; GIT_INDEX_FILE=/tmp/x.index git write-tree`), edit with plain `mv`/`rm` (never `git mv`/`git rm`, which stage), and `git commit-tree` it onto task N's scratch commit; after N lands, stage the same changes in the real index and require `git write-tree` to reproduce the gated SHA before committing (trees are content-addressed, so the parent commit does not matter).
Constraints: The scratch tree must contain the current render instrumentation (`tests/render_dump.py`, `tests/render_dump_site/`, `tests/test_render_dump.py`, `tests/render_expect/`): copy it into every export, including replays of older trees. Keep every `$DUMPS/task-N` until the next task has compared against it. `git add -A` is blocked while `.hmz/` exists; use `git add -u <paths>`. An exported checker copy also needs the plan file: `render_expect/task_2.py` reads it (`git archive <sha> tests docs/superpowers/plans/...`).
Validation Evidence: Round 0 ran Task 1's gate (main tree, GPU 5) and Task 2's gate (scratch, GPU 1) concurrently; landed trees were identical to the gated ones (empty `git diff`). Round 1 replayed 962d346, 59efb38 and 40a8243 the same way on GPUs 6, 7 and 4. Round 7: Task 6's tree 2ac5084 was gated (GPU 1) while the Task 5 follow-up's 6e79595 gated on GPU 7 from the staged index; after cf5b7f0 landed, the real index reproduced 2ac5084 and c479d88 landed with that tree.
Source Rounds: 0, 1, 7

## Lesson: capture-through-replaced-globals
Lesson ID: BL-20261129-capture-through-replaced-globals
Scope: tests/render_dump.py (render capture), any test plugin that observes a module-global cache
Problem Description: Wrapping `intj.render.module._LOADED` once at pytest configure time recorded nothing after a test did `monkeypatch.setattr("intj.render.module._LOADED", {})` (the on-disk fallback and reentrant compiled-record tests), and renders that bypass the lookup (direct `build`/`render`, module-scoped fixtures) or happen in subprocesses were never seen; the gate compared an incomplete inventory without saying so.
Root Cause: The wrapper was bound to one dict object, not to the global name; direct renders and child processes never touch the lookup.
Solution: Swap the module's `__class__` to a subclass whose `__setattr__` wraps any mapping assigned to `_LOADED` in a delegating recorder (no copy, so a test's own dict still sees every write); wrap `RenderContext.from_key` to dump renders not caused by a just-missed lookup; inject a sitecustomize directory into Python subprocesses' PYTHONPATH from a `subprocess.Popen.__init__` wrapper (only for `sys.executable`, only when the child dumps to the same root); name files of broader-than-function fixtures by fixture, not by first requesting test. Prove it with a self-test that resolves a key twice, replaces the cache, resolves again, renders directly and spawns a subprocess (5 files), twice (cold/warm) with identical renders.
Constraints: `_tested_intj_env()` replaces PYTHONPATH, so a plain PYTHONPATH export never reaches those children; the injection must happen at Popen time, and the bootstrap directory must go FIRST (an earlier `sitecustomize.py` on the child's path shadows it) and then run the shadowed one as `sitecustomize`. Suppress the duplicate render only inside the `load` call that follows a missed lookup of the same key (wrap `load`, also when a test replaces it; restore the prior state in `finally`; recognize wrappers by identity, since `functools.wraps` on a spy copies marker attributes; keep ownership when the owning load delegates to another wrapper with the same key, or a delegating spy adds a cold-only render). Find the shadowed `sitecustomize` with `importlib.machinery.PathFinder.find_spec` on `sys.path` minus the bootstrap dir (a package is valid): a thread-local miss marker cleared on publish stays set after a failed or warm load and hides the next direct render. Subprocess indices are claimed with O_EXCL marker files only when a child dumps, so non-dumping children do not shift names.
Validation Evidence: tests/test_render_dump.py: 6 failed on the Round 0 plugin (2 of 5 dumps), 8 passed after; replayed Task 2 dump has 956 files (18 direct, 26 subprocess) vs 807+ before. Round 2: the Round 1 instrumentation missed `failing_kernel__direct0` (failed load) and `sub0_0` (child with its own sitecustomize, which ran); the repair captures all 7 files cold and warm. Round 3: on the Round 2 plugin a delegating spy added `direct0` only on a cold cache (real test: 2 extra files), a `functools.wraps` spy lost a later `direct0`, a sitecustomize package never ran; the repair captures 11 files identically cold and warm, and the real spy tests give 20 identical files cold and warm.
Source Rounds: 0, 1, 2, 3

## Lesson: aggregate-line-checks-miss-regressions
Lesson ID: BL-20261129-aggregate-line-checks-miss-regressions
Scope: render-dump checks of a planned change (render_expect/*.py), any diff-based verification
Problem Description: Task 2 Step 24 unioned the distinct added lines over all files and compared that set with an expected set; deleting the read-lock guard `if (INTJ_UNLIKELY(!s0))` from one render still printed `unexpected: []` / `never seen: []`. Separately, `difflib.SequenceMatcher` opcodes reported `a,b,a,a -> a,a,a` as an insertion, so a pure deletion was called `changed`.
Root Cause: A set of added lines ignores deletions, placement and multiplicity per file; SequenceMatcher's alignment is heuristic, not a subsequence test.
Solution: For each kept file, build the expected new render from the old one by applying only the planned hunks (each must match the planned number of times; generated regions rendered from the plan's own template text with values parsed from the old render) and require exact equality; require the exact inventory of deleted tests' files from a manifest written by a capture run of only those tests (never derived from OLD, which can itself be missing a file), unique NEW targets for kept files, explicitly named planned new-only files, and no empty dump or file (`render_dump.py OLD NEW --expect FILE`). Require a full parent inventory verified apart from the comparison (`--inventory`: two independent capture runs agree) and derive the whole expected NEW name set from it, or a render both captures lost passes. Tokenize every replaced region as C (comments as whitespace, literals as tokens, `#` at line start as one directive token) and allow only the planned single-declarator declarations in order, each ending as planned (function body / `= {...};`); a directive marker (`#`, `%:`, `??=`) anywhere in the region, after a comment or inside a body, or a second declarator is an error, and an initializer must be braced; character-scan or line-prefix heuristics miss directives, extra declarators and indented or comment-prefixed helpers. Validate every name (inventory, removals, unique renames, derived NEW set, non-file `.c` entries) and stop before reading any file or calling `expected()`. Classify deletions-only with an in-order subsequence test. Always run a negative control (an unplanned one-line deletion) and require a nonzero exit naming the file.
Constraints: An expectation file encodes one task's planned hunks; later tasks need their own (Task 3's normalizer, Task 5/6/7 lists) in the same form.
Validation Evidence: Round 5: the Round 4 scanner accepted `/* c */ #define`, `%:define`, a directive after a body's `{` and `names[1] = ;`; the corrected one fails all six controls. render_expect/task_2.py → as-expected=956 removed=73 exit 0 on the replay; guard deletion → exit 1 naming the file at line 230. Round 2 controls: the Round 1 checker accepted a helper added after `intj_fill`, an OLD missing the deleted key_chain render, and two kept files collapsed into one; the repaired checker fails all three naming the file. Round 3: the Round 2 checker accepted a render missing from both dumps and indented/comment-prefixed helpers inside Part B and before `intj_key_chain`; the repaired checker fails all nine defect controls naming the file.
Source Rounds: 0, 1, 2, 3, 5

## Lesson: nested-test-package-provenance
Lesson ID: BL-20261129-nested-test-package-provenance
Scope: tests that start nested Python processes (pytest-in-pytest, subprocess probes), ci/ wheel mode
Problem Description: tests/test_render_dump.py put the checkout on the nested pytest's PYTHONPATH; under `INTJ_MODE=wheel` (installed intj, `python -I`) the nested run silently tested the checkout instead of the wheel, and still passed.
Root Cause: The nested process's package root was hard-coded to the repository, not taken from the `intj` the outer test imported.
Solution: Derive the package parent from `pathlib.Path(intj.__file__).parents[1]` (the `_tested_intj_env` convention), pass it to every nested process, and assert inside each nested process that `intj.__file__` equals the outer one. Verify in an isolated scratch venv: `python3.12 -m venv`, a `.pth` to the main venv's site-packages (its editable finder `.pth` is not processed), `pip wheel --no-deps --no-build-isolation`, `pip install --no-deps`, then `INTJ_MODE=wheel PYTHON=<venv>/bin/python bash ci/test-cpu.sh`.
Constraints: Never install the wheel into the shared venv; `ninja -C ci wheel` builds with isolation (network). Forcing the checkout path in that wheel run must fail the provenance assertion (negative control).
Validation Evidence: Round 2: wheel-mode test-cpu 317 passed with `ci: intj from /tmp/intj-wheel-venv/...`; with the checkout forced, nested pytest and child loaded the checkout and the test failed.
Source Rounds: 1, 2

## Lesson: plan-file-is-frozen
Lesson ID: BL-20261129-plan-file-is-frozen
Scope: docs/superpowers/plans/2026-11-28-simplified-intj.md during an RLCR run
Problem Description: Round 2 edited the plan's leftover-grep commands (adding a `tests/render_expect/` exclusion a reviewer asked for) and committed it; the loop rejects any modification of the plan file during an active session.
Root Cause: A reviewer-requested change to how a plan step is executed was applied to the plan text instead of to the run's records.
Solution: Keep the plan byte-identical to the session start (restore from `.hmz/rlcr/<run>/plan.md`, check `git diff --quiet 962d346 -- <plan>`); record execution-time adjustments (extra grep exclusions, replaced checks) in the goal tracker's Plan Evolution log, the ledger and the round summary, and apply them when running the step.
Constraints: Files that read the plan (render_expect/task_2.py reads the Step 14 block) rely on it staying fixed.
Validation Evidence: 2631bfe restores the plan (== 962d346 == backup); task_2 check still as-expected=956 errors=0.
Source Rounds: 2

## Lesson: config-change-oracle
Lesson ID: BL-20261129-config-change-oracle
Scope: per-task render checks (render_expect/task_<N>.py) where kept tests change launcher configuration
Problem Description: Task 3 turned bound and fixed-device launchers in kept tests into plain device-keyed ones; their renders have no same-configuration predecessor in the parent dump, so "parent render plus planned edits" cannot predict them, and accepting them unchecked would hide product regressions.
Root Cause: The test changed its input (launcher configuration) in the same commit as the product.
Solution: Make an oracle with the parent product: run the task's new tests against the parent product (worktree at the parent with `tests/` and `benchmarks/` checked out from the task commit, `--continue-on-collection-errors`), and for tests that need removed internals, run the parent test edited only to the new configuration under the new test id. Expect each configuration-changed render to equal the oracle render with the task's planned normalization; pass oracle directories via `INTJ_RENDER_ORACLE`. Cross-check every common file: task render == normalize(oracle render). List drops inside kept tests by name (`DROPPED`) and content-check additions (`expected_added`).
Constraints: The oracle is the parent product by design, so a bug shared by parent and task product is invisible to it (the invariant tests cover behaviour). Tests that fail on the parent product only lose their oracle; same-configuration ones are still checked against the parent dump.
Validation Evidence: Round 4: hybrid run 575 renders (814 passed / 27 failed on removed internals) + 5 oracle renders all equal the Task 3 renders after Step 18's normalization; `--expect task_3` → as-expected=591 added=1 removed=365 errors=0; guard deletion in a configuration-changed render and a missing oracle both exit 1.
Source Rounds: 4

## Lesson: shell-split-test-ids
Lesson ID: BL-20261129-shell-split-test-ids
Scope: capture runs of selected pytest node ids (removal manifests)
Problem Description: The Task 4 manifest run collected 0 tests: one parametrized id contained spaces (`...[kwargs5-kernel_cache must be a KernelCache]`), and both the selector (`read().split()`) and the shell (`$(cat ids)`) split it, so pytest got a truncated id, reported "not found" and ran nothing.
Root Cause: Node ids are line-delimited and may contain spaces; whitespace splitting is wrong at every step.
Solution: Read collected ids with `splitlines()`, and pass them to pytest without the shell: `python -c "import sys, pytest; sys.exit(pytest.main([..., *open(ids).read().splitlines()]))"`. Check the manifest run's summary line (it must run every id) before using its captures.
Constraints: `pytest --collect-only -q` prints one id per line; ids are not shell-safe.
Validation Evidence: Round 5: the rerun passed 24 + skipped 1 of the 25 ids and captured the 21 removal files.
Source Rounds: 5

## Lesson: commit-takes-the-whole-index
Lesson ID: BL-20261129-commit-takes-the-whole-index
Scope: committing a side fix while another task's work sits in the tree (explicit-path staging rule)
Problem Description: Round 6's Task 2 checker commit, made with `git add <two test files> && git commit`, also deleted `intj/torch_intf/` and `intj/tools/abi_detect.py`: Task 5's Step 5 had run `git rm -r` earlier, which stages its deletions.
Root Cause: `git commit` without paths records the whole index, and `git rm` (unlike plain edits) stages as it deletes; explicit-path `git add` only adds to what is already staged.
Solution: Before every side commit, read `git diff --cached --stat` and expect only the intended paths; or commit with `git commit -- <paths>` (only those paths). Recovery when it happens: `git reset --soft HEAD^`, `git restore --staged <swept paths>` (working tree untouched), recommit.
Constraints: Applies whenever a later task's `git rm`/`git mv` precedes an earlier fix's commit in the same tree.
Validation Evidence: 9f6f23b listed 20 files; after soft reset and restore, 8ce1d49 holds only `tests/render_expect/task_2.py` and `tests/test_render_dump.py`, and the deletions stayed in the tree for Task 5.
Source Rounds: 6

## Lesson: predict-renders-from-the-render
Lesson ID: BL-20261129-predict-renders-from-the-render
Scope: render_expect/task_<N>.py for changes whose C edits depend on each parameter's resolved semantics (Task 7's dead fact blocks), configuration-independence claims (tensor hints), and added or reseeded renders
Problem Description: Task 7 drops a fact's code only where the parameter's type cannot hold the fact, so a fixed hunk list cannot say which of 512 renders lose which block; a subsequence or "only these hunk kinds" check would accept a block dropped from the wrong parameter, and the hinted kernels' renders have no same-kernel predecessor. Round 8's checker also read references from the new dump (twins compared with their partner in the same dump, added and reseeded renders compared with themselves), so a shared edit (a want_size flip in plain_generic and both hinted twins) or an unrelated deletion in a self-compared render passed.
Root Cause: The edit is a function of per-parameter type information, which the dump holds only implicitly; and a reference taken from the product under test cannot catch that product's mistakes.
Solution: Read each decoded parameter's type set off the parent render itself (`type_i = intj_infer_type(...)` untyped unless a type allowlist `valid_i = ((type_i == ...))` checks it; a fixed `INTJ_B_*`; a baked `decoded_i.kind`; the `type_i =` choice lines), derive the held facts, and apply exactly the dead-block deletions and the `want_size` flip for that index; NEW must equal the prediction. Never read a reference from NEW: a twin's partner is itself the parent's render (predicted) or an oracle render; every added render is an oracle render of the parent product, made by adding the old-API configuration under the new node id and kernel name to a parent worktree's tests and capturing only those ids (`INTJ_RENDER_ORACLE`); a reseeded random test records the new draw as JSON and injects it into the parent's resolver as the old per-fact modes. Check the oracle environment by including a few ids the parent capture already has (byte-identical). Prove the repair with the reviewer's mutations: the old checker accepts them, the new one rejects them. When a test's later renders shift index after one is dropped, map them by rename and let the dropped names be REMOVED only as other files' rename targets. Change kernels in tests so renders keep their names (`_with_constexpr`: same module and function name).
Constraints: The prediction trusts the parent render's type lines; a parent bug in them would carry over (the invariant tests cover behaviour). An unverified launcher's type allowlist is not in its C, so the predictor cannot see it: name that file's declared types from the test's annotation (`_DECLARED`). The oracle is the parent product, so a bug shared by both is invisible to it.
Validation Evidence: Round 8: the predictor matched 480/498 common files before any special case; `--expect task_7` → as-expected=506 added=19 removed=6 errors=0; 8 controls exit 1. Round 9: the oracle (38 passed, 47 renders, 4 byte-identical to the parent capture) exposed the predictor's allowlist gap in 3 generic-path references that Round 8's self-compared twins hid; repaired checker → added=37 as-expected=506 removed=6 errors=0; the 3 reviewer mutations exit 0 on the Round 8 checker and 1 on the repaired one, and the 8 earlier controls still exit 1.
Source Rounds: 8, 9

## Lesson: python-m-cwd-shadows-pythonpath
Lesson ID: BL-20261129-python-m-cwd-shadows-pythonpath
Scope: running tests or scripts against an exported or scratch tree (RED runs on an older intj, Task 8's archived develop/candidate trees, oracle captures)
Problem Description: A Triton 3.7 RED run of the new helper tests against `HEAD`'s intj (`PYTHONPATH=/tmp/triton37:/tmp/head:$PWD/tests python -m pytest tests/...`, started from the repository root) reported 6 passed: it had tested the working tree's fixed intj, not the export, and only looked like evidence that the old code was fine.
Root Cause: `python -m` puts the current directory first on `sys.path`, ahead of every `PYTHONPATH` entry, so the checkout's `intj/` shadows the export's. (`python script.py` puts the script's own directory first instead.)
Solution: Run from the tree under test (`cd <export> && PYTHONPATH=<triton>:<export>:<repo>/tests python -m pytest <repo>/tests/...`), or from a directory with no `intj/`. Print `intj.__file__` (and `triton.__version__`) from the same command line before trusting a result. A RED that unexpectedly passes is a provenance question first.
Constraints: A Triton override on `PYTHONPATH` still applies from the repository root, since the checkout holds no `triton/`; only packages the checkout holds are shadowed. The scratch-worktree gates are unaffected, because they `cd` into the worktree they test.
Validation Evidence: Round 10: from the repository root, 6 passed with `/tmp/r10-head/intj` on `PYTHONPATH`. From `/tmp/r10-head`, `intj.__file__` was `/tmp/r10-head/intj/__init__.py` and the same tests gave 6 failed (4× DID NOT RAISE, 2× `Unsupported function referenced: typing.Optional`), the real RED (`r10-t7f2-triton37-red.txt`).
Source Rounds: 10

## Lesson: lint-sees-only-tracked-files
Lesson ID: BL-20261129-lint-sees-only-tracked-files
Scope: the gate's "lint before `git write-tree`" step (`ninja -C ci lint` = `pre-commit run --all-files`) for any candidate that adds a file
Problem Description: Round 11's first candidate tree (`a076ed2`) was recorded after `ninja -C ci lint typecheck` passed in the main tree. Then `ninja -C ci lint` inside the gate worktree failed: ruff reformatted the new `intj/kernel_view.py` in the middle of the running gate suite. That candidate was never lint-clean, and its gate had to be stopped and redone.
Root Cause: `pre-commit run --all-files` checks the files `git ls-files` lists. A new file that is not yet tracked or staged is skipped, so the main tree's lint never saw it. pyright did check it, because pyright reads the directory, not git.
Solution: `git add` every new file before the lint that precedes `git write-tree`, then lint and typecheck, then restage and record the tree. As the gate's first step, run `ninja -C <gate-tree>/ci lint` in the scratch worktree before starting the suite, and require `git -C <gate-tree> status --short` to stay empty. That is the only lint run that sees exactly the candidate.
Constraints: Lint in the gate tree rewrites files in place, so it must finish before the suite starts there (BL-20261129-gate-in-scratch-worktree); a rewrite during the run changes the tree under test, and intj hashes its own sources into the render key. When killing a void run, select processes by `/proc/<pid>/cwd`. `pkill -f <worktree path>` also matches the shell running the pkill.
Validation Evidence: Round 11: the main-tree `ninja -C ci lint typecheck` passed with `kernel_view.py` untracked. The gate tree's lint then failed with 1 file reformatted (13 lines in `kernel_view.py`). After `git add` and relint, candidate `990714c` passed lint in the gate tree with an empty status before its suite started (`r11-gate-lint-precheck.txt`), and CI then passed (114 + 509).
Source Rounds: 11

## Lesson: bound-interceptions-by-what-was-validated
Lesson ID: BL-20261129-bound-interceptions-by-what-was-validated
Scope: any intj code that intercepts Triton's pipeline (dependency walk, codegen, compile cache) to change behavior for some functions (Task 7's kernel views)
Problem Description: Rounds 9–11 let intj compile functions native Triton refuses (tensor-hinted callees) by intercepting Triton's walk and then its codegen. Each review found a new call form the walk did not see but codegen compiled through a view created on demand: module attributes, closures, `getattr`, local aliases. Each such case broke the global refusal or Triton's cache identity, in the worst case giving a wrong binary under a shared hash. Round 12 bounded the routing (views only for walked functions) but declined validation before the cache lookup. Its review then showed the routing alone was not enough: intj's builtin table skipped Triton's own hash for every JIT callee, so an unwalked callee was neither walked by intj nor hashed by native. A hinted helper reached through `getattr` then loaded a binary another process had cached under the same key.
Root Cause: The functions intj treated specially were "whatever codegen reaches", which is unbounded, while validation covered only what the walk saw. Removing one of native Triton's checks (the builtin-table hash) without replacing it opened a second gap: the compile key was fixed before codegen ever saw the dependencies it selects.
Solution: Two parts, both needed.
(1) Route at one point. A function compiles differently from native Triton only if the check walked it. The codegen adapter uses `_Views.walked(fn)` and creates no view.
(2) Validate what codegen actually selects before Triton's disk lookup. intj's `ASTSource.hash()` runs the frontend for the exact target and options and records every JIT callee it selects. Each one is either the walked view or a disposable probe walk on a fresh `_Views`, which runs Triton's walk on a copy and applies the global policy. The identity is versioned (`intj-adapted-1`) when a hint was stripped or an unwalked callee was selected, and stays native otherwise. `make_ir` then reuses the prepared IR, so validation and codegen see the same selection.
Before declining a review's "validate earlier" request, list every native check the interception removed and show that something replaces each one.
(3) Round 14: key an adapted compile by what lowering consumes, not by a list of dependencies. Triton lowers from the module `make_ir` returns plus options and target, which are already in its key. So the adapted identity (`intj-adapted-2`) hashes `str(module)`, computed before any pass runs, together with the native hash and the canonical globals. Call bindings, `noinline` and baked values are then covered without enumerating them. What still has to be enumerated is only the decision to leave Triton's identity: a stripped hint, a late callee, a static global, a module attribute codegen read (`get_Attribute` and a recording `getattr` in `builtin_namespace`), or a callee default whose expression does not name a Triton module. A late probe must be unstripped (`_Views(strip=False)`), or it accepts what Triton refuses.
(4) Round 15: record that decision at dispatch, not by spelling. Codegen consults its static-call table (`statically_implemented_functions.get(fn)`) with every called object. So:
- recognize `getattr`/`hasattr` there by identity (`fn is builtins.getattr`), which catches `from builtins import getattr`, and return a static implementation that evaluates the arguments as `visit_Call` does, defers to `call_Function`, and records owner, name and result with `visiting_arg_default_value`;
- record any other non-Triton Python callable there;
- after `CodeGenerator.__init__`, wrap `self.gscope` (already Triton's own copy) to record the names it reads;
- record module-attribute selectors (`cfg.OP = tl.exp`) as well as data;
- key data per owner object (`id(owner)`), not per `__name__`;
- skip reads made while compiling Triton's own functions (`jit_fn.__module__` starts with `triton`), or every `tl.sum` caller loses Triton's identity.

A JIT value's canonical form needs `noinline`, because Triton's `cache_key` leaves it out.
(5) Round 16: put a sound check under the classification, because classification alone stays open-ended (constexpr functions run arbitrary Python). Triton 3.7 and 3.8 store the raw frontend IR as `<name>.source` in every cache group, unconditionally. On a hit under Triton's identity:
- compare that text with `str(prepared module)`, with MLIR locations stripped, since Triton's key leaves the path out too;
- if it differs, compile again under the IR-keyed identity.

A miss lowered intj's own IR, and an IR-keyed hit carries the fingerprint, so neither needs the check.

Other rules from the same round:
- Record `getattr`/`hasattr` by returning recording wrappers wherever codegen looks the builtin up (`builtin_namespace`, the capture scope, a module attribute). The wrappers run inside `call_Function`, after Triton expands the arguments, and record the raw value. Re-parsing arguments in a static implementation diverges from Triton (`getattr(*"ab", 4)`).
- Use one classifier for dot, builtin and default reads: namespace, jit, selector (a class or callable), or datum (`None` included).
- Key launcher interning and `CompilerInput` by a JIT object's identity, which `test_object_constexpr_key...` now counts.
(6) Round 17: the check under the classification must itself be exact, and the classification must make every writer of a Triton cache group lower one IR.
- Never change a value a kernel can see. Round 16's lookup-time `getattr` wrappers made `getattr.__module__` read 7 instead of 19 under Triton's own hash. Intercept the invocation instead: in `call_Function`, when `fn is builtins.getattr`/`hasattr`, hand Triton a bound method of a non-Triton object. Triton unwraps its arguments as it does the builtin's (`hasattr(fn, '__self__')`), and the method makes the one real lookup and records it. This covers aliases, `cfg.GET = getattr` and `str` subclass names.
- Compare IR through MLIR: `ir.parse_mlir_module(path, src.intj_context)` on the cached `.source`, then `str_nodebug()` on both (Triton 3.7 and 3.8 have both). Text stripping of ` loc(` deleted the same text inside a string attribute (inline assembly, `tt.print`). A missing or unparseable record counts as different. Identical raw text may skip the parse.
- A JIT value in the compile's constants that codegen uses other than as a call's callee (compared, read, passed on) leaves Triton's identity at the first lookup (`_Generator.visit` with the callee expressions excluded). Otherwise two same-source objects write one group, and a scheduled writer interleaving mixes one compile's `.source` with another's binary. A direct call keeps Triton's hash.
- On a mismatched hit, keep the prepared module through the retry, so `make_ir` lowers it once. `make_ir` refuses to run the frontend again once the IR was fingerprinted (a module accessor returned 19, then 23).
- A constexpr function's reads resolve as Python resolves names (`_Bindings`: locals with their plain assignments, parameters unknown, closure cells, globals, builtins, module attributes). A call through a callee it cannot resolve may be an accessor. Triton's own walk already refuses a plain function a global, a closure or a module attribute holds.
(7) Round 18: a source record never binds a group's binary. Triton writes a group file by file, so two writers with inputs Triton's key conflates (`7` and `"7"` print alike; same-source JIT objects hash alike) leave one compile's `.source` beside another's binary. Move intj off Triton's write path (`intj/triton_cache.py`):
- Triton compiles only under intj's IR-keyed identity, from a `copy.copy` twin of the source that holds the same prepared module.
- intj reads and writes the group under Triton's own key itself, with the key Triton's `compile` computes (`get_cache_key`, `get_cache_manager`).
- **Publishing.** Copy the IR-keyed artifacts into one private generation directory. Rewrite only the metadata's `hash`, and add a proof (digests of the no-debug frontend IR, the binary, and the metadata minus the key). Publish it with one `put_group`.
- **Reading.** Use a group only if its `.source` parses as the prepared IR and either:
  - its proof matches that IR and the in-memory bytes and metadata `CompiledKernel` read;
  - or, without a proof, intj's own IR-keyed compile yields the same binary and metadata.
- **Everything else** gets the IR-keyed artifact: an inconsistent proof, another cache manager, `always_compile`, overrides, a listener or a stage hook.
- **Eligibility.** Native identity also needs every constant to be a flat exact `int`/`bool`/finite `float`/`None` (or a JIT callee only called). JIT data uses are recorded from every origin.
- **Policy.** Constexpr-function names resolve with Python's scopes (`constexpr_reads.Bindings`: function, lambda, comprehension and class scopes, `global`, `nonlocal`). Any unresolved or mixed callee is refused, unresolved methods included. "Triton's module" means `sys.modules[name] is value`.
(8) Round 19: (7) was withdrawn. The owner capped Task 7's scope: concurrent cache writers and statically unresolved reads are documented limitations, not blockers. Each new layer had broken ordinary cases the parent passed:
- Taking Triton off the native key ignored a `TRITON_KERNEL_OVERRIDE` file, which Triton finds through `src.hash()`.
- Refusing unresolved methods refused `n.bit_length()`.
- Excluding text constants lost plain-string hash parity.
- Requiring binary equality without a proof lost native-first reuse across paths, because debug line info names the path.

Before adding machinery at a boundary Triton owns, run an ordinary-parity battery on the parent and the candidate, with isolated caches, on Triton 3.7 and 3.8:
- a native-key override;
- native first at path A, then intj at path B;
- a plain string constexpr, in both orders;
- a pure constexpr method on a parameter and on a literal;
- globals and direct JIT calls.

Keep only changes that leave all of it as the parent had it. What stays from (7): JIT data uses from every origin, scope-aware name resolution, and the `sys.modules` identity check for Triton's module. A method of an unresolved non-module value is allowed again.
Constraints: Values the code reads must stay the user's objects (the capture scope is Triton's), or identity checks in a `constexpr_function` change under one hash. A probe must never touch the user's JIT object, because Triton's walk caches its hash on the object. Module attributes (`cfg.G`) are recorded under the module's own dict, so the refusal and the identity see them. Relies on Triton calling `src.hash()` before `make_ir`; a release that reorders them loses the IR reuse, though not the check.
Validation Evidence: Round 19. On `1db08c0` the six ordinary regressions failed on 3.8 and 3.7 (r19-gpu-1db08c0-*.txt): the method was refused, the string and path hashes differed, and the override stored 7. They pass on `7538e84` and on the correction. Gate on `24f8589`: 1231 passed and 2 skipped on 3.8, capture `same=868`, `errors=0`. The full 3.7 suite on that tree gave 1229 passed, 3 skipped and 1 known child-environment failure. Round 18 RED on `7538e84` (r18-gpu-red.txt, 18 failed on 3.8 and 18 on 3.7; host 5 and 5): the closure, global and attribute JIT data and the integer and string inputs each mixed one native group between two intj writers; two native writers' mixed group gave the string reader 7 (classified and forced native); and the scope policy admitted a method, a mixed binding and an impostor module while refusing `global tl` and a comprehension's `tl`. GREEN: 18 GPU and all host cases; full suite 1232 passed on 3.8, and on 3.7 everything but the known child-environment failure. Mutants: no JIT record 3, text constants 1, unverified native 1, any proof 2, unresolved callee 2, named module 1; restored, all pass. Gate on `c444b7b`: 1232 passed, capture `same=887` against the prediction, `errors=0`. Round 17 RED on `ad1725b` (r17-gpu-red.txt, 13 failed; r17-host-red.txt, 5): the two builtin-identity kernels stored 7, the indirect and `str`-subclass reads were not refused, the inline-assembly pair returned one binary in both orders (classified and forced onto Triton's identity), the scheduled writer returned A's binary for B, the retry lowered 23 from a second frontend run, and four constexpr-function reads were admitted while a genuine `module = tl` alias was refused. GREEN: 14 GPU and 9 host passed. Each of four mutants fails its tests (accepting any `.source` 5, no JIT-value record 3, dropping the module before the retry 5, no invocation record 3), and the restored code passes 12/12. Full launcher 513 on 3.8, 511 on 3.7 (one environmental failure, also on `ad1725b`). Round 16 RED (r16-gpu-red.txt, 18 failed; r16-host-red.txt, 2): `FN.noinline` read without a call, a walked-and-passed outlined helper, a `getattr` JIT selector and a constexpr function's `getattr` all reused one artifact; one launcher gave two same-source helpers one key; `None`, a class, a tuple, the presence collision and the starred call were misclassified; a metaclass `__eq__` ran. GREEN: 20 GPU and 2 host passed. With the cache-hit check removed (mutant), the forced-native seam test fails 2/2, and it passes once restored. Full launcher 499; Triton 3.7 63 GPU + 87 host. Round 15 RED (r15-gpu-red.txt, 15 failed): imported getattr, hasattr, a getattr-selected lambda and `cfg.OP` as exp/log all shared one hash; same-named owners hid a list; a noinline constexpr callee shared both the launcher key and the hash; a getattr default was refused. GREEN 19 passed; full launcher 479 (hash parity); Triton 3.7 51 GPU + 85 host; gate on `da6a3ba`: 1162 passed. Round 14 RED (r14-gpu-red.txt, 17 failed): swapped callees 16/20 and noinline shared a hash; plain, getattr, alias, default and tuple globals reused the first value's binary; getattr and alias reads were not refused; the late Optional helper launched. GREEN: 18 passed in both cache orders, each equal to a cold build; Triton 3.7 27 GPU + 77 host; hash-parity tests unchanged; gate on `91cd39b`: 1137 passed / 2 skipped. Round 12: with `walked()` routing, a `getattr`-called hinted helper fails its first GPU launch (gate on `1e4d6e9`, 1089 passed). Round 13 RED (r13-gpu-red.txt): the return-hinted `getattr` helper loaded native's cached binary in the native-first order, and the walked helper's `cfg.G` was missing from the identity. GREEN: both refused before lookup in both cache orders, versioned identity for an unhinted late helper, two `cfg.G` values give distinct identities, and gate on `6a93945`: 1110 passed / 2 skipped.
Source Rounds: 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19

## Lesson: placement-claims-need-a-page-of-placements
Lesson ID: BL-20261130-placement-claims-need-a-page-of-placements
Scope: benchmark rulings that attribute an out-of-band host-path row to "code layout" (Task 8 A/B, benchmarks/journals)
Problem Description: Round 13 ruled the persistent `--last-key` 32 repeat row (+2.89 ns against a 2.65 ns band) "code layout, no source change". The evidence was identical instruction counts on every tree and `-falign-functions=64` moving develop by 20 cycles. A pre-registered test with 8 placements within 128 bytes then found simplified slower at 7 of 8 (+3.79 ns, outside), so that evidence did not establish placement.
Root Cause: Equal instruction counts do not mean equal machine code, and one flag moving one binary shows sensitivity, not that both sides average equal. The uop cache's set mapping depends on address bits up to the page offset, which a shared object keeps fixed (page-aligned mapping, no ASLR below 4 KB), so 128 bytes samples only a few mappings.
Solution: First count retired work (instructions, branches, taken branches `0x20C4`, `MEM_INST_RETIRED` loads `0x81D0` / stores `0x82D0`, issued uops `0x01AE`) and the front end (`IDQ.DSB_UOPS` `0x0879`, `IDQ.MITE_UOPS` `0x0479`) with `perf_event_open` on both sides. Then sample the counter that differs by IP to find the function, keeping the rate under `perf_event_max_sample_rate` (2000/s here; period 3000017 over 3×10⁷ call pairs). Then pre-register a placement test:
- pad the rendered module's `.text` with `-include pad_N.h` (a top-level `.skip N`), appended below intj;
- use N = 272·k for k = 0..15, which covers one page and every 16-byte phase;
- verify every `.text` function moves by N, and check the sha of the module each timed process mapped;
- time both sides with the plan's command and compare the medians over placements against the band.
Constraints: The A/B band is two-sided: the reviewer counts a faster row as a miss. A placement-robust fix can therefore miss on the fast side wherever develop's own default build pays the penalty: Round 14's `-freorder-blocks-algorithm=simple` put 32 repeat at −0.54 ns, but 32 alternate at −4.99 ns, where develop runs 335–536 MITE uops per call. Report that row against develop's counters, not only its time. Padding reaches the timed process through Triton's `compile_so_from_src` cache, because the extra flags sit below its key. The rendered module embeds `_intj_launcher_base`'s path inside `TRITON_HOME`, so builds in different homes are not byte-identical; compare section addresses and `.text` instead. A tool call ends at 10 minutes, so run long timing scripts with `setsid nohup … &` and poll. Rerun a killed timing run from the start, never resume it.
Validation Evidence: Round 13 (continued). Retired work is identical: 1927 instructions, 332 branches, 65 taken, 391 loads, 146 stores and 1738.6 issued uops per call. MITE uops track cycles at every placement, 89–99 % of them in `intj_call`, and they enter at Task 2 (95 → 550 per call). The 128-byte test gives D = +3.79 ns (outside). The page test gives D = −0.28 ns (band 2.73), with per-placement deltas from −9.73 to +10.48 ns. Journal `2026-11-30_simplified-placement_0_f1e460a.md`, commit `3dc984a`.
Source Rounds: 13, 14

## Lesson: render-expectations-before-the-candidate-tree
Lesson ID: BL-20261130-render-expectations-before-the-candidate-tree
Scope: Task 7 render gate (tests/render_expect/task_7.py ADDED, task_7.oracle, task_7_oracle/make_oracle.py) whenever a round adds a test that renders a module
Problem Description: Round 14's first candidate tree (`9d132fc`) passed its full locked suite (1137 passed), and then failed the exact comparison: `errors=63`, every new test's renders `only-new`, because `ADDED` in `task_7.py` did not list them. Editing the checker changed the tree, so the 16-minute suite had to run again on `91cd39b` before landing.
Root Cause: A new rendering test needs three checker inputs in the same tree as the test itself: an old-API oracle test in `make_oracle.py` (same node id, kernel name and launch count), the regenerated manifest `task_7.oracle`, and its render names in `ADDED`. Only the first two were done before the tree was recorded.
Solution: Before `git write-tree`:
1. Capture the new tests alone (`-p render_dump`) and list their render names.
2. Mirror each test's launches in `make_oracle.py`.
3. Regenerate the oracle from a fresh `c479d88` worktree, and check the earlier renders stay byte-identical.
4. Add the names to `ADDED`.
5. Run the exact comparison on that capture, which must give `errors=0`.

Only then stage, lint, and record the tree.
Constraints: The oracle tests must reproduce the render count (one file per module resolution), not the behaviour: refusals on Task 7 are plain calls under `_first_call` on Task 6. Hinted helpers are written unhinted for Task 6. A subprocess build renders too (`..._sub0_0.c`), and its oracle test goes in the matching Task 6 test file, which the recipe's pytest command must then list. When one round lands two commits, each tree carries only its own tests' entries:
- write the first tree's checker files (manifest without the second commit's lines, recipe without its section, `ADDED` without its names) before recording that tree;
- build the second tree through a temporary index on top of the first;
- reproduce each manifest from its own tree's recipe.
Validation Evidence: Round 14: `9d132fc`'s comparison gave `errors=63 (names; no file read)`. After adding the 63 names, the same capture gave `added=157 as-expected=506 errors=0 removed=6`, and the re-gated `91cd39b` capture equals it (`same=663`).
Source Rounds: 14, 15

## Lesson: isolate-the-triton-cache-in-identity-tests
Lesson ID: BL-20261130-isolate-the-triton-cache-in-identity-tests
Scope: GPU tests that compare compiled hashes, native refusals or results across modules (`tests/test_launcher.py` identity and parity tests)
Problem Description: Round 16's starred-`getattr` test passed natively ("DID NOT RAISE"), although native Triton refuses `getattr(*"ab", 4)`. A RED run of the buggy intj had stored its binary under Triton's own key in the default `~/.triton/cache`, and native Triton reused it. Two parity tests also failed there. Earlier runs had stored the same native key from another pytest tmp path, so the recorded `.source` differed only in its `loc(...)` paths.
Root Cause: The default Triton cache is shared across runs, branches and RED/GREEN states, and Triton's key leaves out file paths and every input intj adds. So a test that does not set its own cache reads artifacts it never built.
Solution:
- Give every test that compares hashes or native behavior across modules its own `TRITON_CACHE_DIR` (`monkeypatch.setenv(..., tmp_path / "cache")`).
- Make cross-run comparisons ignore what Triton's key ignores: strip MLIR locations before comparing recorded IR.
- When a test unexpectedly passes or fails on a cache path, check `ls ~/.triton/cache/<key>` and the recorded `.source` first.
- Round 18: a native group written from another checkout path (the gate worktree) has the same frontend IR, locations aside, but a different binary (its debug line info names the path). intj's no-proof verification then rightly takes its own identity, so a hash-parity test on the shared cache depends on which checkout wrote last. A verified native hit also skips Triton's `compile` altogether, so a test that patches `triton.compiler.compile` to capture a miss needs a cold cache too. Give both kinds their own `TRITON_CACHE_DIR`.
Constraints: The polluted default cache is not cleaned; the default cache belongs to the user. Hash-parity tests that compile natively first and compare must keep working on a warm shared cache, which is why the check strips locations.
Validation Evidence: Round 16: with an isolated cache, native Triton raised `AssertionError` for the starred call, and the test passed. With locations stripped, `test_only_a_default_triton_s_key_misses_gets_intj_s_identity` and `test_a_constexpr_callee_s_noinline_is_in_the_launcher_key` pass on the polluted default cache (15 passed), and a fresh cache gives byte-identical IR for both kernels.
Source Rounds: 16, 18

## Lesson: judge-each-binding-candidate
Lesson ID: BL-20261201-judge-each-binding-candidate
Scope: static policies over flow-insensitive name bindings (`intj/constexpr_reads.py` `dynamic_reads`, any check that resolves a name to every value its assignments give)
Problem Description: Round 19's `dynamic_reads` refused `reader = getattr; dtype = reader(tl, "int32"); reader = min`. The parent (`7538e84`) and native Triton accept it. `Bindings` resolves `reader` to both values, `[getattr, min]`, and the rule required every candidate to be `getattr`/`hasattr` before the Triton-module exception applied. So a harmless ordinary builtin beside the lookup refused the call. The parent's opposite rule, taking only the first accessor among the candidates, was order-dependent: `[getattr, vars]` passed and `[vars, getattr]` was refused.
Root Cause: A policy written for a single resolved callee was applied to the whole candidate list at once, as "all candidates alike" (Round 19) or "the first that matches" (parent). Neither judges each value the name can hold.
Solution: Judge each candidate on its own, and pass the call only if every candidate passes.
- an unknown candidate: the unknown-callee rule (method exception included);
- a known non-accessor: passes, as it does alone;
- `getattr`/`hasattr`: passes only on proven Triton-module targets;
- any other accessor: refused.

In code: filter the candidates to the accessors (`accessors = [c for c in callees if id(c) in _ACCESSOR_IDS]`) before the lookup check. Pin it with three controls: a mixed known-ordinary case that passes (`rebound`), a mixed non-lookup accessor that stays refused (`accessors`, which kills an `any(...)` mutant), and the existing unknown-alternative case (`mixed`).
Constraints: Bindings stay flow-insensitive on purpose: a later rebinding can run before the call in a loop. The per-candidate rule also changes the parent's order-dependent outcome for `[getattr, vars]` (now refused in both orders). Say so when reporting parent parity.
Validation Evidence: Round 20 RED (`r20-gpu-red.txt`): on `f289616`, the GPU test and the `rebound` host case fail on Triton 3.8 and 3.7. On `7538e84` both pass (the parent also fails `accessors` and the four Round 18 scope fixes). GREEN (`r20-gpu-green.txt`): 12/12 targeted cases and 296 tests in the cache and annotation files, on both versions. Mutant `any(...)` (`r20-host-mutant.txt`): only `accessors` fails. Gate on `19852c9`: 1234 passed, 2 skipped, capture `same=869` against the prediction, `errors=0`.
Source Rounds: 19, 20

## Lesson: split-tests-keep-render-names
Lesson ID: BL-20261130-split-tests-keep-render-names
Scope: splitting a test module whose tests render modules (tests/test_launcher.py, tests/test_annotation.py) under the render-dump gate
Problem Description: The loop refused to stop while `test_launcher.py` (6699 lines) and `test_annotation.py` (2061) exceeded 2000 lines. Render files are named by node id (`tests_test_launcher.py_test_x__kernel__0.c`), and Task 7's exact checker, its 324-entry oracle manifest, `ADDED`, `_TWINS` and `_DECLARED` all key on those names. A render also embeds its kernel's qualified name (`test_launcher.axpy`). Moving tests or kernels would have renamed or changed hundreds of checked renders.
Root Cause: The comparison key (the node id) includes the file path, and a kernel's module is part of the rendered C.
Solution:
- Give the plugin a name home: a module that sets `RENDER_DUMP_FILE = "test_launcher.py"` has its tests' and its module-scoped fixtures' ids read under that file of its directory (`render_dump._render_id`). Cover it with a nested-pytest self-test that fails without the change.
- Keep every `@triton.jit`/`@gluon.jit` kernel, and every assignment a kernel reads, in the home file, and keep there any test that defines a kernel in its own body (the kernel's qualified name then includes the test's module). Moved files import kernels and helpers from the home file (`from test_launcher import ...`).
- Import the fixtures a moved test only takes as parameters (`scalar_kernel,  # noqa: F401`). A body-name scan misses them, and ruff `F401` removes them.
- Prune with `F401` only. `F811` deletes a function-local import that repeats a module-level one, which changes a moved definition.
- Keep all users of a module-scoped launcher fixture in one file, in their original order: the first call resolves the module, so the render lands in the first test that calls it.
- Split by AST: move whole top-level nodes with their leading comments, and check that every definition moved exactly once (the AST dumps before and after are equal). Fail on a moved file that uses a name another moved file defines. Prune imports with ruff `F401` and remove the empty `if/else: pass` blocks that leaves.
- Check that the collected node ids are equal with the file part aside, and that the candidate's capture equals the unsplit tree's capture (`same`).
Constraints: Without GPUs, every test_launcher_*.py file errors at collection, as test_launcher.py always did. They are GPU-only, so CPU CI lists only the new annotation file. `RENDER_DUMP_FILE` names a file name, not a path, so the alias holds from any rootdir.
Validation Evidence: Round 17. The first candidate failed in two ways. It had 158 setup errors, all for parameter-only fixtures. Its capture also differed from the unsplit tree's in 2 of 820 renders, for the two tests that define kernels in their bodies. The landed split (`d0a57dc`) moves 333 definitions, AST-equal, into six `test_launcher_*.py` files (555–1573 lines, home 803), and 104 into `test_annotation_checks.py` (562, home 1524). Its suite gave 1209 passed / 2 skipped. Its capture equals the unsplit tree's (`same=820`), and `--expect task_7` gives `errors=0`. Both collections list the same 1210 tests apart from the new self-test, which passes with the plugin change and fails without it.
Source Rounds: 17

