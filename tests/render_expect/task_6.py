# pyright: standard
"""Task 6 (CPython 3.10 to 3.14 only): the parent's renders minus one line.

Every render loses exactly `#define INTJ_CPYTHON_STATIC_COMPILE_HEADER
"cpython_abi.h"` (Step 8: `intj_runtime.h` includes the header directly), and
nothing else changes; every Task 5 file survives under its own name.
`task_6.removed` is empty: a capture run of only the tests Task 6 deletes, on
the parent tree (6e79595, the Task 5 follow-up), wrote no file, since they
compiled the CPython header by hand.
"""

from __future__ import annotations

from pathlib import Path

REMOVED = tuple(Path(__file__).with_suffix(".removed").read_text().split())

ONLY_OLD: tuple[str, ...] = ()

_DEFINE = '#define INTJ_CPYTHON_STATIC_COMPILE_HEADER "cpython_abi.h"'


def expected(name: str, old: list[str]) -> list[str]:
    found = [i for i, line in enumerate(old) if line == _DEFINE]
    mentions = sum("INTJ_CPYTHON_STATIC_COMPILE_HEADER" in line for line in old)
    if len(found) != 1 or mentions != 1:
        raise ValueError(
            f"header define found {len(found)} times ({mentions} mentions), planned 1"
        )
    return old[: found[0]] + old[found[0] + 1 :]
