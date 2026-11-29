# pyright: standard
"""Task 2 (drop autotune and heuristics): the old render with only the planned hunks.

Each hunk is the plan's (docs/superpowers/plans/2026-11-28-simplified-intj.md,
Task 2 Steps 13-15) as it renders for a module that was never tuned; Part B,
the lookup and the fill, is rendered from the plan's own template text with the
values the old render shows. A hunk that does not match the old render exactly
the planned number of times raises `ValueError`.
"""

from __future__ import annotations

import re
from pathlib import Path

ONLY_OLD = (
    r"^tests_test_tuned\.py_",
    r"^tests_test_tuning\.py_",
    # Step 17 deletes it with key_chain
    r"^tests_test_launcher\.py_test_key_chain_of_a_keyless_launcher_is_one_empty_key__",
)

#: The files the deleted tests leave behind: a capture run of only those tests
#: on the parent tree (59efb38), not a reading of the dump under check.
REMOVED = tuple(Path(__file__).with_suffix(".removed").read_text().split())

_PLAN = (
    Path(__file__).parents[2] / "docs/superpowers/plans/2026-11-28-simplified-intj.md"
)


def _part_b() -> str:
    text = _PLAN.read_text()
    step = text.index(
        "**Step 14: Template, part B: one lookup, and a fill that only stores**"
    )
    start = text.index("```jinja\n", step) + len("```jinja\n")
    return text[start : text.index("```", start)]


def _sub(text: str, pattern: str, replacement: str, count: int | set[int] = 1) -> str:
    """Applies one hunk; `count` is how many times it must match (an int, or a set)."""
    new, n = re.subn(pattern, replacement, text, flags=re.MULTILINE | re.DOTALL)
    allowed = count if isinstance(count, set) else {count}
    if n not in allowed:
        raise ValueError(
            f"hunk matched {n} times, planned {sorted(allowed)}: {pattern[:60]!r}"
        )
    return new


def _lit(text: str) -> str:
    return re.escape(text)


def _region(text: str, first: str, definitions: tuple[str, ...]) -> re.Match[str]:
    """Finds the lines from `first` through the end of the last of `definitions`.

    The region ends at the first column-0 `}` after the last definition starts,
    and holds nothing at column 0 but comments, closing braces and the listed
    definitions, each once and in order: an unplanned helper beside them stays
    in the expected render instead of being replaced with them.
    """
    found = re.search(
        "^"
        + _lit(first)
        + r"\n(?:.*\n)*?"
        + _lit(definitions[-1])
        + r"[^\n]*\n(?:.*\n)*?\}\n",
        text,
        flags=re.MULTILINE,
    )
    if found is None:
        raise ValueError(f"no region from {first[:40]!r}")
    seen: list[str] = []
    for line in found.group(0).splitlines():
        if not line or line[0].isspace() or line.startswith(("/*", "}")):
            continue
        matched = [d for d in definitions if line.startswith(d)]
        if not matched:
            raise ValueError(f"unplanned definition in the replaced region: {line!r}")
        seen += matched
    if seen != list(definitions):
        raise ValueError(f"replaced region holds {seen}, planned {list(definitions)}")
    return found


def expected(name: str, old: list[str]) -> list[str]:
    del name
    import jinja2

    text = "\n".join(old) + "\n"
    return_compiled = "#define INTJ_RETURN_COMPILED 1\n" in text

    # Step 13: the record's comment, and no INTJ_V0_RELEASE
    text = _sub(
        text,
        "^"
        + _lit(
            "/* The final-level record, stored by value in whichever map holds it. */"
        )
        + "$",
        "/* One compiled kernel's record, stored by value in the kernel cache. */",
    )
    text = _sub(text, r"^#define INTJ_V0_RELEASE intj_final_release\n", "")
    # Step 13: intj_pack takes no comp
    text = _sub(
        text,
        r"^(\s+uint32_t device, intj_bound_launcher \*bound), int64_t \*comp,\n\s+int8_t \*ranges\) \{$",
        r"\1, int8_t *ranges) {",
    )
    # Step 13: grid_py takes no tuned record
    grid_py = "static int intj_grid_py(" in text
    text = _sub(
        text,
        "^"
        + _lit(
            " * call's, a dynamic value, the tuned record's (`tuned`), or a fixed one. */"
        )
        + r"\n"
        + _lit(
            "static int intj_grid_py(intj_bound_launcher *bound, PyObject *const *dyn,"
        )
        + r"\n"
        + _lit("                        PyObject *const *kargs, PyObject *tuned,")
        + r"\n([^\n]*)\n"
        + _lit("  (void)dyn; (void)tuned;")
        + "$",
        " * call's, a dynamic value, or a fixed one. */\n"
        "static int intj_grid_py(intj_bound_launcher *bound, PyObject *const *dyn,\n"
        "                        PyObject *const *kargs,\n"
        r"\1" + "\n  (void)dyn;",
        1 if grid_py else 0,
    )

    # Step 14: Part B replaces the walk, intj_computed_names, intj_dep_value
    # and the fill, rendered with the old render's values
    region = _region(
        text,
        "/* The final record with the read lock held, or NULL with it released:",
        (
            "static INTJ_ALWAYS_INLINE intj_final *intj_walk(",
            "static const char *const intj_computed_names[",
            "static int intj_dep_value(",
            "static PyObject *intj_fill(",
        ),
    )
    old_region = region.group(0)
    keyless = "  intj_final *s0 = (intj_final *)bound->fixed_kernel;\n" in old_region
    params = [
        {"range_slot": int(slot), "index": int(index)}
        for slot, index in re.findall(
            r"^  if \(!unbuilt && ranges\[(\d+)\] >= 0\) \{\n"
            r"    PyObject \*index = PyLong_FromLong\((\d+)\);$",
            old_region,
            flags=re.MULTILINE,
        )
    ]
    part_b = jinja2.Template(_part_b(), undefined=jinja2.StrictUndefined).render(
        nwords=0 if keyless else 1,
        nranges=len(params),
        params=params,
        return_compiled=return_compiled,
    )
    part_b = "".join(line + "\n" for line in part_b.splitlines() if line.strip())
    text = text[: region.start()] + part_b + text[region.end() :]

    # Step 13: intj_pack's `(void)comp;` (the walk's and fill's left with Part B)
    text = _sub(text, r"^  \(void\)comp;\n", "")

    # Step 15: intj_call
    text = _sub(
        text,
        "^"
        + _lit("  if (intj_grid_py(bound, dyn, kargs, NULL, &gx, &gy, &gz) != 0)")
        + "$",
        "  if (intj_grid_py(bound, dyn, kargs, &gx, &gy, &gz) != 0)",
        1 if grid_py else 0,
    )
    text = _sub(
        text,
        r"^  int64_t comp\[1\];\n(  int8_t ranges\[\d+\];)\n"
        + _lit(
            "  if (intj_pack(st, dyn, kargs, key, vals, &np, (uint32_t)device_ordinal, bound, comp, ranges) != 0)"
        )
        + r"\n    return NULL;\n"
        + _lit(
            "  int64_t dep[1];\n"
            "  int missed = 0;\n"
            "  intj_final *kernel = intj_walk(st, bound, kargs, key, comp, dep, &missed);\n"
            "  if (INTJ_UNLIKELY(!kernel)) {\n"
            "    if (missed < 0)\n"
            "      return NULL;\n"
            "    PyObject *filled = intj_fill(st, bound, key, np, device_ordinal, stream,\n"
            "                                 gx, gy, gz, args, comp, dep, ranges, launcher);\n"
            "    if (!filled)\n"
            "      return NULL;\n"
            "    Py_DECREF(filled);\n"
            "    kernel = intj_walk(st, bound, kargs, key, comp, dep, &missed);\n"
            "  }\n"
            "  (void)dep;\n"
        ),
        r"\1\n"
        "  if (intj_pack(st, dyn, kargs, key, vals, &np, (uint32_t)device_ordinal, bound, ranges) != 0)\n"
        "    return NULL;\n"
        "  intj_final *kernel = intj_lookup(bound, key);\n"
        "  if (INTJ_UNLIKELY(!kernel)) {\n"
        "    if (intj_fill(st, bound, key, np, device_ordinal, dyn, ranges, launcher) != 0)\n"
        "      return NULL;\n"
        "    kernel = intj_lookup(bound, key);\n"
        "  }\n",
    )
    # Step 15: intj_release (a keyed module's cache), the ops table
    text = _sub(
        text,
        "^"
        + _lit("    intj_cache_free(INTJ_BOUND_CACHE_OF(bound), INTJ_V0_RELEASE);")
        + "$",
        "    intj_cache_free(INTJ_BOUND_CACHE_OF(bound), intj_final_release);",
        0 if keyless else 1,
    )
    text = _sub(
        text,
        "^"
        + _lit(
            "static PyObject *intj_key_chain(void *state, PyObject *const *args, Py_ssize_t nargs);"
        )
        + r"\n"
        + _lit(
            "static const intj_launcher_ops intj_ops = {intj_traverse_state, intj_release, intj_spec_key,"
        )
        + r"\n\s+intj_key_chain\};$",
        "static const intj_launcher_ops intj_ops = {intj_traverse_state, intj_release, intj_spec_key};",
    )
    # Step 15: no intj_key_chain, and intj_spec_key takes no comp
    chain = _region(
        text,
        "/* Debug: the key of every level this call would walk, and whether its final",
        (
            "static PyObject *intj_key_chain(void *state, PyObject *const *args,"
            " Py_ssize_t nargs) {",
        ),
    )
    text = text[: chain.start()] + text[chain.end() :]
    text = _sub(
        text,
        r"^  int64_t comp\[1\];\n(  int8_t ranges\[\d+\];\n"
        r"  if \(intj_pack\(st, args \+ 1, args \+ 1 \+ INTJ_NDYN, key, vals, &np, \(uint32_t\)(?:device|bound->device_ordinal), bound), comp, (ranges\) != 0\))$",
        r"\1, \2",
    )
    return text.splitlines()
