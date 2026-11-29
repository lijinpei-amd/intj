# pyright: standard
"""Task 3 (drop binding): the parent's renders with only the planned changes.

Kept tests whose launcher keeps its configuration render as before, minus the
dead binding lines every module carried (Step 18's normalization). Tests whose
launcher configuration changed (a bound or fixed-device launcher became a plain,
device-keyed one) are expected to render what the parent product renders for
the new configuration, normalized the same way: those renders come from
oracle dumps named in `INTJ_RENDER_ORACLE` (directories, `:`-separated), made by
running the Task 3 tests against the parent product, and, for the five direct
backend builds that use removed internals, the parent test with the device keyed.

How the oracles were made (Round 4), both on the parent tree 8ad36c7:

- hybrid: a worktree at 8ad36c7 with `tests/` and `benchmarks/` checked out from
  the Task 3 commit (c919d97), then
  `INTJ_RENDER_DUMP=<hybrid> PYTHONPATH=$tree:$tree/tests gpu-lock.sh python -m
  pytest -p render_dump tests -q -rs -p no:cacheprovider
  --continue-on-collection-errors` (814 passed, 27 failed on removed internals);
- backend: a worktree at 8ad36c7 whose `tests/test_launcher.py` has
  `test_bind_device_cuda_template_backend_branches_compile` renamed to
  `test_template_backend_branches_compile` and its two `DeviceBinding.FIXED` turned
  into `DeviceBinding.NOT_FIXED`, run alone under the same capture (its five renders;
  the test then fails only on its fixed-device `device_symbol` assertion).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

#: Deleted tests and dropped parametrizations: a capture run of only those
#: node ids on the parent tree (8ad36c7).
_CAPTURED = tuple(Path(__file__).with_suffix(".removed").read_text().split())

#: Files a kept test no longer produces, each for a planned reason.
DROPPED = tuple(
    [
        # the four deleted no-GPU benchmark rows (bound tensor, bound pointer,
        # fixed device map, fixed device no-map), last in the row order
        *(
            f"tests_test_launcher.py_test_benchmark_matrix_runs_without_gpu_False"
            f"___noop__sub0_{n}.c"
            for n in (8, 9, 10, 11)
        ),
        # the test's fixed-device launcher is gone
        "tests_test_launcher.py_test_decoration_needs_no_gpu__scale__1.c",
        # the bound launcher's second module lookup is gone
        *(
            "tests_test_launcher.py_test_bind_signature_control_names_avoid_kernel_names"
            f"_public_names{n}-control_names{n}___binding_control_names__1.c"
            for n in range(6)
        ),
    ]
)

REMOVED = _CAPTURED + DROPPED

_DELETED = {
    "test_launcher": """test_bind_device_takes_one_positional_ordinal
        test_bind_device_validates_exact_nonnegative_int32
        test_bind_device_host_ordinals_share_artifact_without_gpu_lookup
        test_bind_device_accepts_every_bound_parameter_name
        test_bind_device_signature_avoids_public_control_names
        test_fixed_device_handles_own_independent_caches
        test_bind_device_dynamic_constexpr_uses_each_handles_map
        test_bind_device_no_map_compiles_once_and_has_no_hash_lookup
        test_bound_handles_each_own_a_cache test_bind_device_releases_selected_state_and_owners
        test_bind_device_reports_driver_lookup_failure
        test_bind_device_launches_annotated_ast_source_on_gpu
        test_bind_requires_every_bound_name_once
        test_bound_launcher_is_fastcall_and_hides_bound_parameters
        test_bind_validates_names_before_loading
        test_bind_uses_declaration_order_and_accepts_method_parameter_names
        test_bind_tensor_infers_effective_type_and_shares_modules
        test_bind_none_materializes_triton_constexpr test_binding_null_and_structural_rules
        test_bind_nulls_and_structural_safety test_bind_checked_dtype_and_unchecked_promises
        test_bind_tensor_rechecks_storage_after_set test_bind_pointer_checks_once_and_warns_at_check
        test_binding_warnings_are_per_parameter_at_check
        test_binding_unchecked_assumptions_keep_structural_safety
        test_binding_checked_source_checks_only_where_values_change
        test_bind_gpu_storage_and_owner_lifetime test_bind_pointer_snapshots_data_ptr_object_on_gpu
        test_bind_null_pointer_reaches_gpu test_bind_inferred_none_reaches_gpu_as_constexpr
        test_bind_mixed_and_baked_values_follow_declaration_order_on_gpu
        test_bind_no_gpu_never_uses_target_driver_or_compiler
        test_bind_retains_extension_and_collects_owner_cycles
        test_bind_native_failure_releases_partial_owners test_binding_refusals_come_before_provisioning
        test_bind_device_bound_tensor_dynamic_num_warps_object_constexprs""".split(),
    "test_launcher_object": """test_bind_and_unbind_derive_new_launchers
        test_bind_on_a_built_launcher_returns_an_unbuilt_one
        test_bind_device_true_points_at_the_method""".split(),
    "test_return_compiled": """test_bound_no_map_keeps_kernel_alive_until_bound_handle_is_released
        test_bound_no_map_compiled_reference_is_gc_traversed""".split(),
    "test_annotation": ["test_bound_values_still_refuse_auto_specialization"],
}

ONLY_OLD = (
    *(rf"^tests_{f}\.py_({'|'.join(names)})_" for f, names in _DELETED.items()),
    # dropped parametrizations of kept tests
    r"^tests_test_launcher\.py_test_repeated_key_uses_last_lookup_before_hash_True_",
    # has_key=False: the deleted keyless Argument(specialize=NEVER) launcher
    r"^tests_test_launcher\.py_test_bind_device_retry_and_reentrant_miss_False_",
    r"^tests_test_launcher\.py_test_bound_launchers_are_fastcall_builtins_",
    r"^tests_test_launcher\.py_test_checked_failures_precede_cold_and_hot_lookup_.*-True_",
    r"^tests_test_launcher\.py_test_spec_key_is_never_coarser_than_triton_.*-bind_device_",
    r"^tests_test_launcher\.py_test_runtime_compiler_input_invariant_.*-handle-map-",
    r"^tests_test_launcher\.py_test_runtime_pointer_compiler_input_invariant_.*-handle-map_",
    r"^tests_test_launcher\.py_test_no_map_compiler_input_invariant_annotation4-",
    r"^tests_test_return_compiled\.py_test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters_bound-",
    r"^tests_test_launcher_object\.py_test_in_place_(and_copying_edits_agree|edits_refused_once_built_allowed_after_check)"
    r"_(bind_args|bind_device_args|unbind_args|unbind_device_args)-",
    # files kept tests no longer produce (DROPPED)
    r"^tests_test_launcher\.py_test_benchmark_matrix_runs_without_gpu_False___noop__sub0_(8|9|10|11)\.c$",
    r"^tests_test_launcher\.py_test_decoration_needs_no_gpu__scale__1\.c$",
    r"^tests_test_launcher\.py_test_bind_signature_control_names_avoid_kernel_names_.*___binding_control_names__1\.c$",
)

#: The only test added without a predecessor: the old bound/fixed variants of
#: `test_bound_launchers_are_fastcall_builtins` are removed, this plain one
#: replaces them (Step 2).
ADDED = (
    "tests_test_launcher.py_test_launchers_are_fastcall_builtins__scalar_kernel__0.c",
)

_L = "tests_test_launcher.py_"
_RENAMES = (
    (
        rf"^{_L}test_repeated_key_uses_last_lookup_before_hash_False___",
        rf"{_L}test_repeated_key_uses_last_lookup_before_hash__",
    ),
    (
        # has_key=True carries the Constexpr(type=tl.int32) map the plan keeps
        rf"^{_L}test_bind_device_retry_and_reentrant_miss_True___",
        rf"{_L}test_retry_and_reentrant_miss__",
    ),
    (
        rf"^{_L}test_bind_device_cuda_template_backend_branches_compile_",
        rf"{_L}test_template_backend_branches_compile_",
    ),
    (
        rf"^{_L}test_bind_device_resolves_without_changing_current_and_checks_first_compile__",
        rf"{_L}test_first_compile_refuses_a_device_that_is_not_current__",
    ),
    (
        rf"^{_L}test_bind_signature_control_names_avoid_kernel_names_(.*)___binding_control_names__0\.c$",
        rf"{_L}test_signature_control_names_avoid_kernel_names_\1___control_names__0.c",
    ),
    (
        rf"^{_L}test_checked_failures_precede_cold_and_hot_lookup_(.*)-False___",
        rf"{_L}test_checked_failures_precede_cold_and_hot_lookup_\1___",
    ),
    (
        rf"^{_L}test_bind_hot_fastcall_creates_no_python_frame__",
        rf"{_L}test_hot_fastcall_creates_no_python_frame__",
    ),
    (
        rf"^{_L}test_spec_key_is_never_coarser_than_triton_(\w+)-dynamic_device___",
        rf"{_L}test_spec_key_is_never_coarser_than_triton_\1___",
    ),
    (
        rf"^{_L}test_runtime_compiler_input_invariant_(.*)-module-(host|gpu)___",
        rf"{_L}test_runtime_compiler_input_invariant_\1-\2___",
    ),
    (
        rf"^{_L}test_runtime_pointer_compiler_input_invariant_(\w+)-module___",
        rf"{_L}test_runtime_pointer_compiler_input_invariant_\1___",
    ),
    (
        rf"^{_L}test_no_map_compiler_input_invariant_(annotation[0-3]-)",
        rf"{_L}test_device_only_key_compiler_input_invariant_\1",
    ),
    (
        rf"^{_L}test_bindings_share_a_launcher_type_with_private_state__",
        rf"{_L}test_launchers_share_a_launcher_type_with_private_state__",
    ),
    (
        r"^tests_test_grid\.py_test_grid_py_receives_baked_and_bound_values__",
        "tests_test_grid.py_test_grid_py_receives_baked_values__",
    ),
    (
        r"^tests_test_grid\.py_test_grid_cpp_fixed_device_reuses_baked_value_and_prepends_extra__",
        "tests_test_grid.py_test_grid_cpp_reuses_baked_value_and_prepends_extra__",
    ),
    (
        r"^(tests_test_return_compiled\.py_test_cache_traversal_survives_no_memory_and_a_visitor_that_reenters)_module-(\w+)___",
        r"\1_\2___",
    ),
)


def rename(name: str) -> str:
    for pattern, replacement in _RENAMES:
        new, n = re.subn(pattern, replacement, name)
        if n:
            return new
    # `_EDITS` lost its four bind entries, so the kept ones renumber 4..7 -> 0..3
    edits = re.match(
        r"^(tests_test_launcher_object\.py_test_in_place_edits_refused_once_built_allowed_after_check"
        r"_(?:replace|chain|resolve)_delayed)-args(\d)-kwargs\d___(.*)$",
        name,
    )
    if edits:
        n = int(edits.group(2)) - 4
        return f"{edits.group(1)}-args{n}-kwargs{n}___{edits.group(3)}"
    return name


#: New names whose launcher configuration changed (Step 18's five same-name
#: files, then the renamed bound/fixed-device cases): expected from an oracle.
_CONFIG_CHANGED = re.compile(
    "|".join(
        [
            r"^tests_test_delayed\.py_test_each_launcher_resolves_its_own_delayed__store__[01]\.c$",
            r"^tests_test_launcher_object\.py_test_decoration_snapshots_mutable_arguments__store__0\.c$",
            r"^tests_test_launcher_object\.py_test_in_place_edit_racing_the_first_call__store__0\.c$",
            r"^tests_test_grid\.py_test_grid_arg_num_zero_skips_launch_and_argument_decode__write_programs__1\.c$",
            r"^tests_test_grid\.py_test_grid_(py_receives_baked_values|cpp_reuses_baked_value_and_prepends_extra)__",
            rf"^{_L}test_template_backend_branches_compile_",
            rf"^{_L}test_first_compile_refuses_a_device_that_is_not_current__",
            rf"^{_L}test_retry_and_reentrant_miss__",
            rf"^{_L}test_hot_fastcall_creates_no_python_frame__",
            rf"^{_L}test_signature_control_names_avoid_kernel_names_",
            rf"^{_L}test_launchers_share_a_launcher_type_with_private_state__",
            rf"^{_L}test_device_only_key_compiler_input_invariant_",
            r"^tests_test_launcher_object\.py_test_in_place_edits_refused_once_built_allowed_after_check_",
        ]
    )
)

_DROP = (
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
_SUB = (
    (" + INTJ_NBOUND", "", 2),
    ("[grid_py, fixed values], [device], *bound)", "[grid_py, fixed values])", 1),
    (
        "C++ exception while binding arguments",
        "C++ exception while initializing a launcher",
        1,
    ),
)


def normalize(lines: list[str]) -> list[str]:
    """Step 18's normalization: the dead binding lines of a plain launcher's render."""
    text = "\n".join(lines) + "\n"
    for block in _DROP:
        if text.count(block) != 1:
            raise ValueError(
                f"dead block found {text.count(block)} times: {block[:30]!r}"
            )
        text = text.replace(block, "")
    for old, new, count in _SUB:
        if text.count(old) != count:
            raise ValueError(f"{old!r} found {text.count(old)} times, planned {count}")
        text = text.replace(old, new)
    return text.splitlines()


def _oracle(name: str) -> list[str]:
    import render_dump

    for directory in filter(None, os.environ.get("INTJ_RENDER_ORACLE", "").split(":")):
        path = Path(directory) / name
        if path.is_file():
            return normalize(render_dump.lines(path))
    raise ValueError(f"no oracle render for {name} in INTJ_RENDER_ORACLE")


def expected(name: str, old: list[str]) -> list[str]:
    target = rename(name)
    if _CONFIG_CHANGED.search(target):
        return _oracle(target)
    return normalize(old)


def expected_added(name: str) -> list[str]:
    return _oracle(name)
