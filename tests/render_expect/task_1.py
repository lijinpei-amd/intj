# pyright: standard
"""Task 1 (drop intj.compat): every kept render is unchanged; compat tests are gone."""

from __future__ import annotations

ONLY_OLD = (
    r"^tests_test_compat\.py_",
    r"^tests_test_tensor_wrapper_compat\.py_",
)


def expected(name: str, old: list[str]) -> list[str]:
    del name
    return old
