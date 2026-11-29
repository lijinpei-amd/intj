# pyright: standard
"""Task 4 (drop the TSL/ABSL kernel caches): the parent's renders with only Step 11's change.

Every kept render loses exactly the two lines that guarded the slot-layout
`static_assert` with `#ifdef INTJ_CACHE_INTJ`; the assert stays. The INTJ cases
of `tests/test_kernel_cache.py` moved to `tests/test_launcher.py`, and the
INTJ-only tests lost their cache parameter (renames below); the moved kernel's
qualified name follows it into `test_launcher`.
"""

from __future__ import annotations

import re
from pathlib import Path

#: Deleted tests and dropped TSL/ABSL parametrizations: a capture run of only
#: those node ids on the parent tree (77f23c6).
REMOVED = tuple(Path(__file__).with_suffix(".removed").read_text().split())

ONLY_OLD = (
    r"^tests_test_kernel_cache\.py_test_(records_survive_rehash|one_word_map_survives_rehash)_KernelCache\.(TSL|ABSL)_",
    r"^tests_test_launcher\.py_test_(kernel_cache_backends_launch_the_same|cpp_cache_modules_with_different_key_widths"
    r"|kernel_cache_choice_reaches_the_digest|kernel_cache_is_installed_on_demand)_",
    r"^tests_test_launcher\.py_test_render_key_tracks_cache_compiler_language_KernelCache\.(TSL|ABSL)-",
    r"^tests_test_return_compiled\.py_test_(launcher_cache_compiled_reference_is_gc_traversed"
    r"|cache_traversal_survives_no_memory_and_a_visitor_that_reenters)_(tsl|absl)_",
)

_RENAMES = (
    (
        r"^tests_test_kernel_cache\.py_test_block_dim_zero_is_refused__",
        "tests_test_launcher.py_test_block_dim_zero_is_refused__",
    ),
    (
        r"^tests_test_kernel_cache\.py_(test_records_survive_rehash|test_one_word_map_survives_rehash)_KernelCache\.INTJ___",
        r"tests_test_launcher.py_\1__",
    ),
    (
        r"^tests_test_launcher\.py_test_render_key_tracks_cache_compiler_language_KernelCache\.INTJ-c___",
        "tests_test_launcher.py_test_render_key_tracks_compiler_language__",
    ),
    (
        r"^(tests_test_return_compiled\.py_test_(?:launcher_cache_compiled_reference_is_gc_traversed|cache_traversal_survives_no_memory_and_a_visitor_that_reenters))_intj___",
        r"\1__",
    ),
)


def rename(name: str) -> str:
    for pattern, replacement in _RENAMES:
        new, n = re.subn(pattern, replacement, name)
        if n:
            return new
    return name


_GUARDED = (
    "#ifdef INTJ_CACHE_INTJ",
    "/* the key, the hash above two words, and the record with no padding */",
    "static_assert(sizeof(intj_cache_slot) == 8 * (INTJ_NWORDS + (INTJ_NWORDS > 2)) + sizeof(intj_kernel),",
    '              "kernel-cache slot layout");',
    "#endif",
)


def expected(name: str, old: list[str]) -> list[str]:
    if name.startswith("tests_test_kernel_cache.py_"):
        # the kernel moved with its tests: its qualified name, in the header
        # comment and the argument-count error, follows it
        text = "\n".join(old)
        if text.count("test_kernel_cache.keyed_store") != 2:
            raise ValueError("moved kernel's qualified name not found twice")
        old = text.replace(
            "test_kernel_cache.keyed_store", "test_launcher.keyed_store"
        ).split("\n")
    starts = [
        i for i in range(len(old)) if tuple(old[i : i + len(_GUARDED)]) == _GUARDED
    ]
    if len(starts) != 1 or old.count("#ifdef INTJ_CACHE_INTJ") != 1:
        raise ValueError(f"guarded slot assert found {len(starts)} times, planned 1")
    i = starts[0]
    return old[:i] + old[i + 1 : i + 4] + old[i + 5 :]
