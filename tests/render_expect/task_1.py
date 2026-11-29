# pyright: standard
"""Task 1 (drop intj.compat): every kept render is unchanged; compat tests are gone."""

from __future__ import annotations

from pathlib import Path

#: The files the deleted tests leave behind: a capture run of only those tests
#: on the parent tree (962d346), not a reading of the dump under check.
REMOVED = tuple(Path(__file__).with_suffix(".removed").read_text().split())

ONLY_OLD = (
    r"^tests_test_compat\.py_",
    r"^tests_test_tensor_wrapper_compat\.py_",
)


def expected(name: str, old: list[str]) -> list[str]:
    del name
    return old
