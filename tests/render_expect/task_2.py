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


_TOKEN = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<comment>/\*.*?\*/|//[^\n]*)"
    r"|(?P<literal>\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')"
    r"|(?P<word>[A-Za-z_]\w*|\d[\w.]*)"
    r"|(?P<punct>%:|\?\?=|.)",
    re.DOTALL,
)


class _ScanError(ValueError):
    """A refusal of the scan, with the text offset it reached."""

    def __init__(self, message: str, pos: int) -> None:
        super().__init__(message)
        self.pos = pos


def _no_splice(text: str, start: int, end: int) -> None:
    """Refuses a backslash or `??/` line continuation in `text[start:end]`.

    The preprocessor joins spliced lines before it tokenizes, so a splice can
    hide a directive (or rebuild a name) from the scan. GCC and Clang also
    splice when horizontal whitespace separates the backslash from the newline.
    """
    splice = re.search(r"(\\|\?\?/)[ \t\f\v\r]*\n", text[start:end])
    if splice:
        raise ValueError(
            f"line continuation {splice.group(1)!r} in the replaced region"
        )


#: `#` and its alternative spellings (`%:` digraph, `??=` trigraph).
_DIRECTIVE_MARKERS = ("#", "%:", "??=")


def _tokens(text: str, start: int) -> list[tuple[str, str, int, int]]:
    """Tokenizes C from `start`: (kind, text, begin, end), comments dropped.

    A `#` that starts a line (after blanks) is one "directive" token running to
    the end of its logical line.
    """
    found: list[tuple[str, str, int, int]] = []
    i = start
    while i < len(text):
        line_start = text.rfind("\n", 0, i) + 1
        if text[i] == "#" and not text[line_start:i].strip():
            end = i
            while True:
                end = text.find("\n", end)
                if end < 0:
                    end = len(text)
                    break
                if text[end - 1] != "\\":
                    break
                end += 1
            found.append(("directive", text[i:end], i, end))
            i = end
            continue
        match = _TOKEN.match(text, i)
        assert match is not None and match.lastgroup is not None
        if match.lastgroup not in ("space", "comment"):
            found.append((match.lastgroup, match.group(), i, match.end()))
        i = match.end()
    return found


def _declaration(
    tokens: list[tuple[str, str, int, int]], k: int
) -> tuple[int, str, str]:
    """Reads the top-level declaration whose first token is `tokens[k]`.

    Returns the index past it, its name (the word before its first top-level
    `(` or `[`) and how it ended: "function" (a body), "initializer"
    (`= {...};`) or "declaration" (`;`). One declarator only.
    """
    depth = 0
    name = ""
    initializer = False
    braced = False
    for j in range(k, len(tokens)):
        kind, text, _, _ = tokens[j]
        # anywhere, bodies included: a macro defined there affects later C too,
        # and a comment before `#` is whitespace to the preprocessor
        if kind == "directive" or (kind == "punct" and text in _DIRECTIVE_MARKERS):
            raise _ScanError(
                f"directive {text!r} in declaration {name or '?'!r}", tokens[j][3]
            )
        if kind == "word" and text == "_Pragma":
            raise _ScanError(f"_Pragma in declaration {name or '?'!r}", tokens[j][3])
        if depth == 0:
            if text in "([" and kind == "punct" and not name:
                previous = tokens[j - 1] if j > k else None
                name = previous[1] if previous and previous[0] == "word" else "?"
            elif text == "=" and kind == "punct":
                initializer = True
                following = tokens[j + 1] if j + 1 < len(tokens) else None
                braced = following is not None and following[1] == "{"
            elif text == "," and kind == "punct":
                raise _ScanError(
                    f"second declarator after {name or '?'!r}", tokens[j][3]
                )
            elif text == ";" and kind == "punct":
                if initializer and not braced:
                    raise _ScanError(
                        f"initializer of {name or '?'!r} is not braced", tokens[j][3]
                    )
                return j + 1, name, "initializer" if initializer else "declaration"
        if kind != "punct":
            continue
        if text in "([{":
            depth += 1
        elif text in ")]}":
            depth -= 1
            if text == "}" and depth == 0 and not initializer:
                return j + 1, name, "function"
    raise _ScanError(f"unterminated declaration {name or '?'!r}", tokens[-1][3])


def _region(
    text: str, first: str, planned: tuple[tuple[str, str], ...]
) -> tuple[int, int]:
    """Finds the span from the line `first` through the end of the last planned declaration.

    `planned` lists each declaration's name and how it must end ("function":
    a body; "initializer": `= {...};`). The span is tokenized as C, comments
    being whitespace: only those declarations, in order, each a single
    declarator, may sit in it. A directive, a second declarator, a missing
    body or initializer, or any other declaration raises `ValueError`.
    """
    found = re.search("^" + _lit(first), text, flags=re.MULTILINE)
    if found is None:
        raise ValueError(f"no region from {first[:40]!r}")
    tokens = _tokens(text, found.start())
    k = 0
    end = found.start()
    try:
        for name, ending in planned:
            if k >= len(tokens):
                raise _ScanError(f"region ends before {name!r}", len(text))
            if tokens[k][0] == "directive" or tokens[k][1] in _DIRECTIVE_MARKERS:
                raise _ScanError(
                    f"directive {tokens[k][1]!r} in the replaced region", tokens[k][3]
                )
            k, got, how = _declaration(tokens, k)
            if got != name:
                raise _ScanError(
                    f"unplanned declaration {got!r} in the replaced region",
                    tokens[k - 1][3],
                )
            if how != ending:
                raise _ScanError(
                    f"{name!r} ends as a {how}, planned a {ending}"
                    + (" (no body)" if ending == "function" else " (no initializer)"),
                    tokens[k - 1][3],
                )
            end = tokens[k - 1][3]
    except _ScanError as error:
        _no_splice(text, found.start(), error.pos)  # a splice explains it first
        raise
    if text.startswith("\n", end):
        end += 1
    _no_splice(text, found.start(), end)
    return found.start(), end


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
    region_start, region_end = _region(
        text,
        "/* The final record with the read lock held, or NULL with it released:",
        (
            ("intj_walk", "function"),
            ("intj_computed_names", "initializer"),
            ("intj_dep_value", "function"),
            ("intj_fill", "function"),
        ),
    )
    old_region = text[region_start:region_end]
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
    text = text[:region_start] + part_b + text[region_end:]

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
    chain_start, chain_end = _region(
        text,
        "/* Debug: the key of every level this call would walk, and whether its final",
        (("intj_key_chain", "function"),),
    )
    text = text[:chain_start] + text[chain_end:]
    text = _sub(
        text,
        r"^  int64_t comp\[1\];\n(  int8_t ranges\[\d+\];\n"
        r"  if \(intj_pack\(st, args \+ 1, args \+ 1 \+ INTJ_NDYN, key, vals, &np, \(uint32_t\)(?:device|bound->device_ordinal), bound), comp, (ranges\) != 0\))$",
        r"\1, \2",
    )
    return text.splitlines()
