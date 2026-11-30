# pyright: standard
"""Task 7 (`Arg`/`Spec`): the parent's renders with Step 24's changes, predicted per file.

A fact the parameter's type cannot hold now reaches the C as `NEVER` instead of
`"auto"`, so its dead code drops out. For every decoded parameter `i` the type
set is read off the parent render itself (`intj_infer_type` is untyped and
holds every fact unless a type allowlist `valid_i = ((type_i == ...))` checks
it; a fixed `INTJ_B_*`, a baked value's kind or the `type_i =` choice list
names the types), and exactly these hunks are applied:

- `ONE` not held: the `if (intj_integer_type(type_i)...) { code_i = INTJ_B_ONE; } else`
  arm goes.
- `DIV16` not held: the `if ((decoded_i.bits & 15u) == 0...) {...}` block goes.
- `RANGE32` not held: the storage-size block `if (type_i < INTJ_B_I32 &&
  decoded_i.kind == INTJ_VALUE_TENSOR && ...) code_i |= 1u;` goes, and an
  `intj_decode_argument` call for `decoded_i` passes `want_size` 0 instead of 1.

Nothing else may change. Every reference is a Task 6 render, never one from the
new dump:

- A test and configuration Task 6 had: the parent's render, predicted.
- `tests/test_grid.py`'s two baked-`X` tests use `write_programs_baked`
  (`X: tl.constexpr`): the parent's render with that kernel name, predicted.
- Tensor-hinted kernels (Step 12): their unhinted twin's reference
  (`plain` / `plain_generic` / `axpy`), with only the kernel's name (module
  name and qualified name, 4 lines) changed.
- Every added render, and the 8 `test_random_annotations_key_as_triton_compiles[*]`
  renders whose seeded draw changed with `_SPECS` (Step 4): the Task 6
  product's render of the same configuration (an oracle dump named in
  `INTJ_RENDER_ORACLE`, directories `:`-separated), predicted.

How the oracle is made, on the parent tree c479d88 (`task_7_oracle/`):

- `record_draws.py`, run on the Task 7 tree, writes each seed's
  `random_annotations` draw as JSON (`draws.json`: types, spec entries,
  values).
- `make_oracle.py tree`, run on a c479d88 worktree, adds to its tests, under
  Task 7's node ids and kernel names, the old-API configuration of each added
  render:
  - `spec_default=NEVER` as `Argument(specialize=NEVER)`;
  - `{DIV16: ASSUME}` as `Assume(Aligned(16))`, `{ONE: ASSUME}` as
    `Assume(EqualTo(1))`;
  - a tensor-hinted kernel or helper as the same one unhinted (Task 6 read
    hints as tensor-only);
  - the binder's new `untyped_dns` and `plain_generic` cases as they are;
  - each seed's recorded draw, its spec entries injected as Task 6's per-fact
    modes (`RUNTIME` "auto", `ASSUME` "assume", `NEVER` "never", unlisted
    unset).

  It then captures those tests with `-p render_dump`, `make_oracle.py`'s
  docstring giving the commands. The renders the parent capture also holds
  are byte-identical to it.
- `make_oracle.py manifest` records each render's sha256 in `task_7.oracle`.
  `_oracle` refuses a render that hashes otherwise, and the candidate's own
  file or directory, whatever `INTJ_RENDER_ORACLE` names.

`task_7.removed` is a capture run, on the parent tree (c479d88), of only the
test ids Task 7 deletes or renames; `ADDED` lists the new ids' files.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

_L = "tests_test_launcher.py_test_"
_H = "tests_test_invariant_host.py_test_"
_BENCH = f"{_L}benchmark_matrix_runs_without_gpu_False___noop__sub0_"

#: `bench_launch.py --no-gpu` no longer times the two tensor-hinted rows
#: (Step 20): the 2nd and 4th launcher it built. The rows after them shift down.
_IN_TEST_REMOVED = (f"{_BENCH}1.c", f"{_BENCH}3.c")

REMOVED = (
    *Path(__file__).with_suffix(".removed").read_text().split(),
    *_IN_TEST_REMOVED,
)

ONLY_OLD = (
    r"^tests_test_launcher\.py_test_(tensor_annotated_param_takes_only_a_tensor"
    r"|optional_tensor_param_takes_a_tensor_or_none)_(auto|generic)___",
    r"^tests_test_launcher\.py_test_benchmark_matrix_runs_without_gpu_False___noop__sub0_[13]\.c$",
)

_RENAMES: tuple[tuple[str, str], ...] = (
    # Step 19: X is a tl.constexpr of its own kernel now
    (
        r"^(tests_test_grid\.py_test_grid_(?:cpp_reuses_baked_value_and_prepends_extra|py_receives_baked_values))__write_programs__0\.c$",
        r"\1__write_programs_baked__0.c",
    ),
    # Step 19: the signature column
    (
        r"^(tests_test_launcher\.py_test_checked_failures_precede_cold_and_hot_lookup_)(annotation[0-3]-)",
        r"\1x-\2",
    ),
    (
        r"^(tests_test_launcher\.py_test_checked_failures_precede_cold_and_hot_lookup_)(annotation4-)",
        r"\1x_triton.language.constexpr-\2",
    ),
    # Step 19 rewrite 4: `[None, Arg()]` for `[tl.constexpr, Constexpr()]`
    (
        r"^(tests_test_launcher\.py_test_bare_constexpr_preserves_descriptor_and_binary64_)constexpr___",
        r"\1None___",
    ),
    # the shifted benchmark rows
    *(
        (rf"^{re.escape(_BENCH)}{a}\.c$", f"{_BENCH}{b}.c")
        for a, b in ((2, 1), (4, 2), (5, 3), (6, 4), (7, 5))
    ),
)

#: new ids (Steps 1, 4 and 19, and the unhinted twins of the tensor-hinted cases)
ADDED = (
    "tests_test_annotation.py_test_spec_default_never_keys_no_fact__kernel__0.c",
    "tests_test_annotation.py_test_spec_default_never_keys_no_fact__kernel__1.c",
    "tests_test_annotation.py_test_tensor_hints_are_ignored_evaluated___kernel__0.c",
    "tests_test_annotation.py_test_tensor_hints_are_ignored_postponed___kernel__0.c",
    "tests_test_annotation.py_test_verify_annotation_checks_an_assumed_fact__kernel__0.c",
    *(
        f"{_H}{name}"
        for truth in ("host-cuda", "range-hip")
        for name in (
            f"keys_and_compiles_as_tritons_binder_specializes_{truth}-spec_default_never___one_pointer__0.c",
            f"keys_and_compiles_as_tritons_binder_specializes_{truth}-untyped_dns___untyped_dns__0.c",
            f"one_assumed_under_do_not_specialize_on_alignment_{truth}___untyped_dnsa__0.c",
            f"axpy_keys_as_triton_compiles_{truth}-plain_generic___axpy__0.c",
        )
    ),
    *(
        f"{_L}tensor_hints_are_ignored_at_launch_{kernel}___{name}__0.c"
        for kernel in ("axpy_tensor", "axpy_optional")
        for name in ("axpy", kernel)
    ),
    f"{_L}spec_key_is_never_coarser_than_triton_plain___axpy__0.c",
    f"{_L}spec_key_is_never_coarser_than_triton_plain_generic___axpy__0.c",
    # the hint regressions (Rounds 9, 10): hinted __kernel__0, plain __kernel__1
    *(
        f"tests_test_annotation.py_test_tensor_hints_launch_as_the_unhinted_kernel_{hint}-{future}___kernel__{n}.c"
        for hint in (
            "optional",
            "typing-optional",
            "union",
            "typing-union",
            "quoted-optional",
            "quoted-tensor",
            "aliased-optional",
            "aliased-union",
            "inner-quoted",
            "constexpr-tensor",
            "whole-alias",
            "string-alias",
            "none-alias",
        )
        for future in ("evaluated", "postponed")
        for n in (0, 1)
    ),
    *(
        f"tests_test_annotation.py_test_a_hinted_helper_launches_as_the_unhinted_one_{future}___kernel__{n}.c"
        for future in ("evaluated", "postponed")
        for n in (0, 1)
    ),
    # Round 11: JIT identity in both cache orders; a module-qualified hinted helper
    *(
        f"{_L}a_constexpr_function_sees_the_jit_function_itself_{first}___identity_store__0.c"
        for first in ("triton", "intj")
    ),
    *(
        f"{_L}a_module_qualified_hinted_helper_compiles_from_its_view_{default}___qualified_store__0.c"
        for default in ("no-default", "default")
    ),
    # Round 12: a callee the check never walked (hinted __0, then plain __1)
    *(
        f"{_L}a_callee_the_check_never_walked_compiles_as_triton_compiles_it__late_store__{n}.c"
        for n in (0, 1)
    ),
    # Round 13: callees codegen selects, a module attribute, a Gluon helper
    *(
        f"{_L}a_callee_selected_by_codegen_is_validated_before_the_cache_lookup_{first}___late_return_store__{n}.c"
        for first in ("native", "intj")
        for n in (0, 1)
    ),
    *(
        f"{_L}a_module_attribute_a_walked_helper_reads_is_in_its_identity__attribute_store__{n}.c"
        for n in (0, 1)
    ),
    *(
        f"{_L}callees_selected_by_codegen_are_checked_as_triton_checks_them_{form}___{kernel}__{n}.c"
        for form, kernel in (
            ("local-alias", "aliased_store"),
            ("constexpr-argument", "passed_store"),
        )
        for n in (0, 1)
    ),
    f"{_L}a_gluon_kernel_compiles_a_hinted_helper_from_its_view__gluon_scaled_copy__0.c",
    *(
        f"{_L}optional_and_union_hints_compile_and_launch_{future}___hinted_store__0.c"
        for future in ("evaluated", "postponed")
    ),
    # Round 14: bindings, noinline and global values (each launched in one shared
    # cache, then a cold one), compile-time refusals, defaults, a closure hint
    *(
        f"{_L}{test}_{first}___{kernel}__{n}.c"
        for test, kernel in (
            ("each_callee_codegen_binds_is_in_the_identity", "bound_store"),
            ("a_late_callee_s_noinline_is_in_the_identity", "late_store"),
        )
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"{_L}each_global_value_codegen_reads_is_in_the_identity_{store}-{promise}-{first}___{store}__{n}.c"
        for store, promise in (
            ("walked_store", True),
            ("getattr_store", True),
            ("alias_store", True),
            ("default_store", False),
            ("tuple_store", True),
        )
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"{_L}a_module_read_the_check_cannot_see_is_refused_when_codegen_makes_it_{store}___{store}__0.c"
        for store in ("getattr_store", "alias_store")
    ),
    f"{_L}a_late_callee_meets_triton_s_own_check__late_optional_store__0.c",
    *(
        f"{_L}only_a_default_triton_s_key_misses_gets_intj_s_identity__{store}__0.c"
        for store in ("triton_default_store", "user_default_store")
    ),
    *(
        f"tests_test_annotation.py_test_a_tensor_hint_through_a_closure_keys_as_unhinted__{kernel}__0.c"
        for kernel in ("kernel", "plain")
    ),
    # Round 15: reads at dispatch, a constexpr callee's noinline, getattr
    # defaults, and the layout flag under each compiler (a subprocess build)
    *(
        f"{_L}an_imported_getattr_is_a_read_like_the_builtin__imported_getattr_store__{n}.c"
        for n in range(9)
    ),
    *(
        f"{_L}hasattr_on_a_module_is_a_read_{first}___hasattr_store__{n}.c"
        for first in (0, 1)
        for n in range(5)
    ),
    *(
        f"{_L}a_selector_codegen_reads_is_in_the_identity_{store}-{first}___{store}__{n}.c"
        for store in ("selected_callable_store", "builtin_selector_store")
        for first in (0, 1)
        for n in range(4)
    ),
    f"{_L}each_module_owner_meets_the_policy_on_its_own__two_owners_store__0.c",
    f"{_L}a_constexpr_callee_s_noinline_is_in_the_launcher_key__passed_store__0.c",
    *(
        f"{_L}a_constexpr_callee_s_noinline_is_in_the_identity_{first}___passed_store__{n}.c"
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"{_L}a_default_reads_globals_as_triton_lets_it_{form}-{case}___{form}_store__0.c"
        for form in ("literal", "dot", "builtin")
        for case in ("default", "override")
    ),
    *(
        f"{_L}each_value_a_getattr_default_binds_gets_its_binary_{first}___builtin_store__{n}.c"
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"tests_test_launcher_object.py_test_the_layout_flag_reaches_only_a_compiler_that_takes_it_{cxx}___k__sub0_0.c"
        for cxx in ("g", "clang")
    ),
    # Round 16: constexpr values, JIT selectors, constexpr-function reads, JIT
    # objects in one launcher, one read classification, the cache-hit check
    *(
        f"{_L}a_constexpr_callee_s_noinline_is_keyed_however_codegen_uses_it_{case}-{first}___{store}__{n}.c"
        for case, store in (
            ("read-not-called", "noinline_value_store"),
            ("walked-and-passed", "walked_and_passed_store"),
        )
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"{_L}{test}_{first}___{store}__{n}.c"
        for test, store in (
            ("a_jit_function_getattr_selects_is_in_the_identity", "selector_is_store"),
            (
                "a_constexpr_function_s_dynamic_read_meets_the_policy",
                "constexpr_read_store",
            ),
        )
        for first in (0, 1)
        for n in range(4)
    ),
    *(
        f"{_L}one_launcher_tells_same_source_helpers_apart__{store}__0.c"
        for store in ("passed_default_store", "identity_store")
    ),
    *(
        f"{_L}dot_builtin_and_default_reads_agree_{store}-{outcome}___{store}__0.c"
        for store, outcome in (
            ("none_getattr_store", "refused"),
            ("none_default_store", 1),
            ("class_getattr_store", 5),
            ("class_dot_store", 5),
            ("class_default_store", 5),
        )
    ),
    f"{_L}a_supported_tuple_read_through_getattr_is_admitted__nested_tuple_store__0.c",
    f"{_L}a_presence_test_does_not_hide_a_value_read__presence_then_value_store__0.c",
    f"{_L}starred_builtin_arguments_expand_as_triton_expands_them__starred_getattr_store__0.c",
    *(
        f"{_L}a_cached_binary_is_used_only_for_the_ir_it_was_built_from_{first}___imported_getattr_store__{n}.c"
        for first in (0, 1)
        for n in range(2)
    ),
    # Round 17: real builtins, every getattr invocation, MLIR-compared IR, a
    # path-only match, competing writers, the retry's prepared IR
    *(
        f"{_L}a_kernel_sees_the_real_builtins_{store}-{first}___{store}__0.c"
        for store in ("module_name_store", "identity_store")
        for first in ("intj", "native")
    ),
    *(
        f"{_L}every_invocation_of_getattr_meets_the_policy_{store}___{store}__{n}.c"
        for store in ("held_store", "qualified_store", "string_key_store")
        for n in range(9)
    ),
    *(
        f"{_L}ir_that_differs_only_inside_a_string_is_other_ir_{first}-{kind}___say_store__{n}.c"
        for first in (0, 1)
        for kind, count in (("classified", 4), ("forced-native", 2))
        for n in range(count)
    ),
    *(
        f"{_L}the_same_kernel_from_another_path_reuses_triton_s_binary__passed_store__{n}.c"
        for n in range(2)
    ),
    *(
        f"{_L}competing_writers_never_mix_one_group__identity_store__{n}.c"
        for n in range(3)
    ),
    *(
        f"{_L}a_retry_lowers_the_ir_its_identity_fingerprints__read_store__{n}.c"
        for n in range(2)
    ),
    # Round 18: JIT data of any origin, an integer and its text, mixed native
    # groups, and intj's own published generations
    *(
        f"{_L}jit_data_from_any_origin_leaves_triton_s_identity_{origin}___{origin}_store__{n}.c"
        for origin in ("closure", "global", "attribute")
        for n in range(8)
    ),
    *(
        f"{_L}two_intj_writers_never_mix_one_group_{origin}-{reader}___{origin}_store__{n}.c"
        for origin in ("closure", "global", "attribute")
        for reader in (0, 1)
        for n in range(3)
    ),
    *(
        f"{_L}an_integer_and_its_text_are_two_inputs__scalar_store__{n}.c"
        for n in range(8)
    ),
    *(
        f"{_L}intj_writers_of_an_integer_and_its_text_never_mix_{reader}___scalar_store__{n}.c"
        for reader in (0, 1)
        for n in range(3)
    ),
    *(
        f"{_L}a_group_two_native_writers_mixed_is_not_used_{kind}___scalar_store__{n}.c"
        for kind in ("classified", "forced-native")
        for n in range(2)
    ),
    f"{_L}intj_publishes_one_generation_with_its_proof__passed_store__0.c",
    *(
        f"{_L}a_proof_that_disagrees_with_its_files_is_not_used_{tampered}___passed_store__{n}.c"
        for tampered in ("proof", "binary")
        for n in range(2)
    ),
    *(
        f"{_L}an_interrupted_publication_leaves_native_triton_its_own__passed_store__{n}.c"
        for n in range(2)
    ),
)

#: renders whose parent test now draws other annotations (Step 4's `_SPECS`)
_REDRAWN = tuple(
    f"tests_test_invariant_host.py_test_random_annotations_key_as_triton_compiles_{truth}-{seed}___mixed__0.c"
    for truth in ("host-cuda", "range-hip")
    for seed in range(4)
)

#: tensor-hinted render -> (its unhinted twin, the twin's and its kernel names)
_TWINS: dict[str, tuple[str, str, str]] = {
    **{
        f"{_H}axpy_keys_as_triton_compiles_{truth}-{kind}_{path}___{kernel}__0.c": (
            f"{_H}axpy_keys_as_triton_compiles_{truth}-{twin}___axpy__0.c",
            "axpy",
            kernel,
        )
        for truth in ("host-cuda", "range-hip")
        for kind, kernel in (("tensor", "axpy_tensor"), ("optional", "axpy_optional"))
        for path, twin in (("annotated", "plain"), ("generic", "plain_generic"))
    },
    **{
        f"{_L}spec_key_is_never_coarser_than_triton_{kind}_{path}___{kernel}__0.c": (
            f"{_L}spec_key_is_never_coarser_than_triton_{twin}___axpy__0.c",
            "axpy",
            kernel,
        )
        for kind, kernel in (("tensor", "axpy_tensor"), ("optional", "axpy_optional"))
        for path, twin in (("annotated", "plain"), ("generic", "plain_generic"))
    },
    **{
        f"{_L}tensor_hints_are_ignored_at_launch_{kernel}___{kernel}__0.c": (
            f"{_L}tensor_hints_are_ignored_at_launch_{kernel}___axpy__0.c",
            "axpy",
            kernel,
        )
        for kernel in ("axpy_tensor", "axpy_optional")
    },
}

#: the type allowlist of an inferred parameter whose launcher does not verify, so
#: its C never checks it: the test's `Arg(type=...)`, by decoded index
_DECLARED: dict[str, dict[str, set[str]]] = {
    # `n` is `Arg(type=(tl.int32, tl.int64, tl.uint64))` on a GPU launcher
    f"{_L}spec_key_is_never_coarser_than_triton_plain_generic___axpy__0.c": {
        "3": {"integer"}
    },
}

#: what the Task 6 product renders for the same configuration: an oracle dump
_ORACLED = frozenset(_REDRAWN) | (frozenset(ADDED) - frozenset(_TWINS))

_DIRS: dict[str, Path] = {}


def bind(old: Path, new: Path) -> None:
    # NEW is never read as a reference, only refused as an oracle
    _DIRS.update(old=old, new=new)


def rename(name: str) -> str:
    for pattern, replacement in _RENAMES:
        new, n = re.subn(pattern, replacement, name)
        if n:
            return new
    return name


def _render(path: Path) -> list[str]:
    import render_dump

    if not path.is_file():
        raise ValueError(f"no render {path}")
    return render_dump.lines(path)


#: each oracle render's sha256, as `render_dump.lines` reads it (`make_oracle.py manifest`)
_ORACLE_SHA256 = {
    name: digest
    for digest, name in (
        line.split()
        for line in Path(__file__).with_suffix(".oracle").read_text().splitlines()
    )
}


def _oracle(name: str) -> list[str]:
    """Returns the recorded Task 6 oracle render of `name`, found in `INTJ_RENDER_ORACLE`.

    Its content must hash as recorded, and it may not be the candidate's own file.
    """
    digest = _ORACLE_SHA256.get(name)
    if digest is None:
        raise ValueError(f"no recorded oracle render for {name} (task_7.oracle)")
    new = _DIRS["new"]
    for directory in filter(None, os.environ.get("INTJ_RENDER_ORACLE", "").split(":")):
        path = Path(directory) / name
        if not path.is_file():
            continue
        if Path(directory).resolve() == new.resolve() or (
            (new / name).is_file() and os.path.samefile(path, new / name)
        ):
            raise ValueError(f"oracle render {path} is the candidate's own file")
        lines = _render(path)
        got = hashlib.sha256("\n".join(lines).encode()).hexdigest()
        if got != digest:
            raise ValueError(
                f"oracle render {path} is not the recorded Task 6 render "
                f"(sha256 {got[:16]}, recorded {digest[:16]})"
            )
        return lines
    raise ValueError(f"no oracle render for {name} in INTJ_RENDER_ORACLE")


_TYPE_LINE = re.compile(r"^  uint32_t type_(\d+) = (.+);$")
_CHOICE_LINE = re.compile(r"^  (?:else )?if \(.*\) type_(\d+) = (.+);$")
_BAKED_KIND = re.compile(r"^  decoded_(\d+)\.kind = INTJ_VALUE_(\w+);$")
_ALLOWLIST = re.compile(r"^  int valid_(\d+) = \(\((type_\1 == .*?)\)\)")


def _kind(code: str) -> str:
    if code.startswith("INTJ_B_PTR("):
        return "pointer"
    if code == "INTJ_B_NONE":
        return "none"
    if code in ("INTJ_B_FP32", "INTJ_B_FP64"):
        return "float"
    if code == "INTJ_B_U1":
        return "bool"
    if re.fullmatch(r"INTJ_B_[IU]\d+", code):
        return "integer"
    raise ValueError(f"unknown type code {code!r}")


_BAKED_KINDS = {
    "I64": "integer",
    "U64": "integer",
    "FP64": "float",
    "BOOL": "bool",
    "NONE": "none",
}
_HOLDS = {
    "untyped": {"ONE", "DIV16", "RANGE32"},
    "integer": {"ONE", "DIV16"},
    "pointer": {"DIV16", "RANGE32"},
    "float": set(),
    "bool": set(),
    "none": set(),
}


def _holds(old: list[str], declared: dict[str, set[str]]) -> dict[str, set[str]]:
    """Each decoded runtime parameter's held facts, read off the render."""
    kinds: dict[str, set[str]] = {}
    baked: dict[str, str] = {}
    allowed = dict(declared)
    for line in old:
        if m := _BAKED_KIND.match(line):
            baked[m.group(1)] = _BAKED_KINDS[m.group(2)]
        elif m := _ALLOWLIST.match(line):
            index, codes = m.groups()
            allowed[index] = {
                _kind(code)
                for code in re.findall(
                    rf"type_{index} == (INTJ_B_PTR\(|INTJ_B_\w+)", codes
                )
            }
    for line in old:
        if m := _TYPE_LINE.match(line):
            index, value = m.groups()
            if value.startswith("intj_constexpr_type("):
                continue  # no fact applies to a constexpr
            if value.startswith("intj_infer_type("):
                kind = (
                    {baked[index]}
                    if index in baked
                    else allowed.get(index, {"untyped"})
                )
            elif value == "0":
                continue  # the choice lines below name the types
            else:
                kind = {_kind(value)}
            kinds.setdefault(index, set()).update(kind)
        elif m := _CHOICE_LINE.match(line):
            kinds.setdefault(m.group(1), set()).add(_kind(m.group(2)))
    return {i: set().union(*(_HOLDS[k] for k in ks)) for i, ks in kinds.items()}


def _block(i: str, fact: str) -> list[re.Pattern[str]]:
    d = f"decoded_{i}"
    if fact == "ONE":
        return [
            re.compile(
                rf"^  if \(intj_integer_type\(type_{i}\)( && {d}\.bits == 1)?\) \{{$"
            ),
            re.compile(rf"^    code_{i} = INTJ_B_ONE;$"),
            re.compile(r"^  \} else$"),
        ]
    if fact == "DIV16":
        return [
            re.compile(
                rf"^    if \(\({d}\.bits & 15u\) == 0( && intj_has_facts\(&{d}\))?\) \{{$"
            ),
            re.compile(rf"^      if \(type_{i} < INTJ_B_I32\) code_{i} \|= 2u;$"),
            re.compile(
                rf"^      else if \(intj_integer_type\(type_{i}\)\) code_{i} \|= 1u;$"
            ),
            re.compile(r"^    \}$"),
        ]
    return [
        re.compile(
            rf"^    if \(type_{i} < INTJ_B_I32 && {d}\.kind == INTJ_VALUE_TENSOR &&$"
        ),
        re.compile(rf"^        {d}\.storage_nbytes <= 2147483647LL\)$"),
        re.compile(rf"^      code_{i} \|= 1u;$"),
    ]


def _predict(old: list[str], name: str) -> list[str]:
    holds = _holds(old, _DECLARED.get(name, {}))
    new = list(old)
    for i, held in holds.items():
        for fact in ("ONE", "DIV16", "RANGE32"):
            if fact in held:
                continue
            pattern = _block(i, fact)
            k = 0
            while k <= len(new) - len(pattern):
                if all(p.match(new[k + j]) for j, p in enumerate(pattern)):
                    del new[k : k + len(pattern)]
                else:
                    k += 1
        if "RANGE32" not in held:
            for k in range(len(new) - 2):
                if (
                    re.match(
                        r"^  if \(intj_decode_argument\(&st->torch, args\[\d+\],$",
                        new[k],
                    )
                    and new[k + 2].endswith(f"&decoded_{i}) != 0)")
                    and new[k + 1].strip() == "1,"
                ):
                    new[k + 1] = new[k + 1].replace("1,", "0,")
    return new


def _rename_kernel(
    lines: list[str], old_name: str, new_name: str, module: str
) -> list[str]:
    """Renames the kernel in its module-name and qualified-name lines, exactly those."""
    out, count = [], 0
    qualified = re.compile(rf"\b{re.escape(module)}\.{re.escape(old_name)}\b")
    for line in lines:
        renamed = qualified.sub(f"{module}.{new_name}", line)
        if 'PyModuleDef_HEAD_INIT, "' in line or line.startswith(
            "PyMODINIT_FUNC PyInit_"
        ):
            renamed = renamed.replace(f'"{old_name}"', f'"{new_name}"').replace(
                f"PyInit_{old_name}(", f"PyInit_{new_name}("
            )
        count += renamed != line
        out.append(renamed)
    if count != 4:  # header comment, argument-count error, module def, init
        raise ValueError(
            f"kernel name {old_name!r} renamed on {count} lines, planned 4"
        )
    return out


def _reference(name: str) -> list[str]:
    """Returns the Task 6 reference of a twin, an oracled render or a twin's partner."""
    if name in _TWINS:
        twin, plain, hinted = _TWINS[name]
        module = name.split(".py_", 1)[0].removeprefix("tests_")
        return _rename_kernel(_reference(twin), plain, hinted, module)
    if name in _ORACLED:
        return _predict(_oracle(name), name)
    return _predict(_render(_DIRS["old"] / name), name)  # a partner Task 6 had: `plain`


def expected_added(name: str) -> list[str]:
    return _reference(name)


def expected(name: str, old: list[str]) -> list[str]:
    if name in _TWINS or name in _ORACLED:
        return _reference(name)
    if name in _GRID_BAKED:
        return _predict(
            _rename_kernel(old, "write_programs", "write_programs_baked", "test_grid"),
            name,
        )
    return _predict(old, name)


_GRID_BAKED = (
    "tests_test_grid.py_test_grid_cpp_reuses_baked_value_and_prepends_extra__write_programs__0.c",
    "tests_test_grid.py_test_grid_py_receives_baked_values__write_programs__0.c",
)
