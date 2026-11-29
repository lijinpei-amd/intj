# pyright: standard
"""The render-dump plugin captures every resolution, and its comparer is exact."""

import os
import pathlib
import re
import subprocess
import sys

import pytest

import intj

TESTS = pathlib.Path(__file__).parent
sys.path.insert(0, str(TESTS))
import render_dump  # noqa: E402

#: The `intj` under test: the checkout, or the installed wheel (ci/ wheel mode).
PACKAGE_PARENT = pathlib.Path(intj.__file__).parents[1]

_INNER = """
import os
import subprocess
import sys

import pytest
import triton

import intj
from intj import make_launcher
from intj.render import context, module


@triton.jit
def probe_kernel(x, n):
    pass


@triton.jit
def failing_kernel(x, n):
    pass


def _log(what):
    with open(os.environ["INTJ_PROBE_LOG"], "a") as log:
        log.write(f"{what} {os.getpid()} {intj.__file__}\\n")


def test_resolve(monkeypatch):
    _log("pytest")
    for _ in range(2):  # a miss (a build or a disk load), then a process hit
        make_launcher(probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    monkeypatch.setattr(module, "_LOADED", {})  # a replaced cache
    make_launcher(probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    context.render(next(iter(module._LOADED)))  # a direct render
    # a child with its own sitecustomize, on a PYTHONPATH it replaces
    here = os.path.dirname(os.path.abspath(__file__))
    script = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); import inner_kernel, intj; "
        "open(os.environ['INTJ_PROBE_LOG'], 'a').write("
        "f'child {os.getpid()} {intj.__file__}\\\\n'); "
        "from intj import make_launcher; "
        "make_launcher(inner_kernel.probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)"
    )
    path = os.pathsep.join([os.path.join(here, "ambient"), os.environ["INTJ_PACKAGE_PARENT"]])
    run = subprocess.run(
        [sys.executable, "-c", script, here],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr


def test_failed_load(monkeypatch):
    keys = []

    def failing(key, *rest):
        keys.append(key)
        raise RuntimeError("no build")

    monkeypatch.setattr(module, "_LOADED", {})
    monkeypatch.setattr(module, "load", failing)
    with pytest.raises(RuntimeError, match="no build"):
        make_launcher(failing_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    context.render(keys[0])  # direct, though its lookup just missed
"""


def _run_inner(tmp_path, out):
    work = tmp_path / "work"
    (work / "ambient").mkdir(parents=True, exist_ok=True)
    (work / "test_inner.py").write_text(_INNER)
    (work / "inner_kernel.py").write_text(
        "import triton\n\n@triton.jit\ndef probe_kernel(x, n):\n    pass\n"
    )
    (work / "ambient" / "sitecustomize.py").write_text(
        "import os\n"
        "with open(os.environ['INTJ_PROBE_LOG'], 'a') as log:\n"
        "    log.write(f'ambient {os.getpid()}\\n')\n"
    )
    log = tmp_path / f"{out.name}.log"
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("INTJ_RENDER_DUMP")},
        "INTJ_RENDER_DUMP": str(out),
        "INTJ_PROBE_LOG": str(log),
        "INTJ_PACKAGE_PARENT": str(PACKAGE_PARENT),
        "PYTHONPATH": os.pathsep.join([str(PACKAGE_PARENT), str(TESTS), str(work)]),
        # the first run builds everything in it, the second loads from it
        "TRITON_HOME": str(tmp_path / "triton-home"),
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "render_dump", "test_inner.py"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    entries = [line.split() for line in log.read_text().splitlines()]
    return sorted(p.name for p in out.iterdir() if p.suffix == ".c"), entries


def test_capture_sees_every_resolution_cold_and_warm(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    names, entries = _run_inner(tmp_path, first)
    resolve = "test_inner.py_test_resolve__probe_kernel__"
    failed = "test_inner.py_test_failed_load__failing_kernel__"
    assert names == sorted(
        [
            resolve + "0.c",
            resolve + "1.c",
            resolve + "2.c",
            resolve + "direct0.c",
            resolve + "sub0_0.c",
            failed + "0.c",
            failed + "direct0.c",
        ]
    )
    # the nested pytest and its child load the intj under test, and the child
    # that dumped also ran its own sitecustomize
    by_role = {entry[0]: entry[1:] for entry in entries}
    assert set(by_role) == {"pytest", "child", "ambient"}, entries
    assert by_role["pytest"][1] == by_role["child"][1] == intj.__file__
    assert by_role["ambient"][0] == by_role["child"][0]
    # warm disk cache, empty directory: the same files, the same renders
    assert _run_inner(tmp_path, second)[0] == names
    for name in names:
        assert render_dump.lines(first / name) == render_dump.lines(second / name)


def _write(directory, name, *lines):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("".join(f"{line}\n" for line in lines))


def _compare(*args):
    run = subprocess.run(
        [sys.executable, str(TESTS / "render_dump.py"), *map(str, args)],
        capture_output=True,
        text=True,
    )
    return run.returncode, run.stdout.splitlines()


def test_a_subsequence_is_deletions_only(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "x.c", "a", "b", "a", "a")
    _write(new, "x.c", "a", "", "a", "a")
    assert _compare(old, new) == (0, ["deletions-only x.c", "deletions-only=1"])


def test_an_edit_is_changed(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "x.c", "a", "", "b", "c")
    _write(new, "x.c", "a", "c")
    _write(old, "y.c", "a")
    _write(new, "y.c", "z")
    assert _compare(old, new) == (
        1,
        ["deletions-only x.c", "changed y.c", "changed=1 deletions-only=1"],
    )


def test_an_empty_dump_is_refused(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "x.c", "a")
    new.mkdir()
    code, out = _compare(old, new)
    assert code == 1 and f"empty-dump {new}" in out
    _write(new, "x.c", "")
    code, out = _compare(old, new)
    assert code == 1 and "empty-file new/x.c" in out


_EXPECT = """
ONLY_OLD = (r"^gone",)
REMOVED = ("gone.c",)
ADDED = {added!r}


def expected(name, old):
    return [line.upper() if line == "b" else line for line in old]


def rename(name):
    return {renames!r}.get(name, name)
"""


@pytest.mark.parametrize(
    "old_files,new_files,expect,code,report",
    [
        ({}, {"keep.c": ["a", "B"]}, {}, 0, "as-expected=1"),
        ({}, {"keep.c": ["a"]}, {}, 1, "unexpected keep.c: expected 2 lines, got 1"),
        (
            {},
            {"keep.c": ["a", "B"], "gone.c": ["x"]},
            {},
            1,
            "unexpected-present gone.c",
        ),
        ({}, {}, {}, 1, "missing keep.c"),
        ({}, {"keep.c": ["a", "B"], "extra.c": ["x"]}, {}, 1, "only-new extra.c"),
        # OLD lacks the deleted test's file: the inventory is not read from OLD
        ({"gone.c": None}, {"keep.c": ["a", "B"]}, {}, 1, "missing-removed gone.c"),
        (
            {"twin.c": ["a", "b"]},
            {"keep.c": ["a", "B"]},
            {"renames": {"twin.c": "keep.c"}},
            1,
            "duplicate-target keep.c: keep.c and twin.c",
        ),
        (
            {},
            {"keep.c": ["a", "B"], "new.c": ["n"]},
            {"added": ("new.c",)},
            0,
            "added=1",
        ),
        ({}, {"keep.c": ["a", "B"]}, {"added": ("new.c",)}, 1, "missing-added new.c"),
    ],
    ids=[
        "planned",
        "unplanned-deletion",
        "kept-deleted-test",
        "missing",
        "extra",
        "missing-removed",
        "duplicate-target",
        "planned-addition",
        "missing-addition",
    ],
)
def test_expect_checks_each_file_and_the_inventory(
    tmp_path, old_files, new_files, expect, code, report
):
    old, new = tmp_path / "old", tmp_path / "new"
    files = {"keep.c": ["a", "b"], "gone.c": ["x"], **old_files}
    for name, content in files.items():
        if content is not None:
            _write(old, name, *content)
    new.mkdir()
    for name, content in new_files.items():
        _write(new, name, *content)
    path = tmp_path / "expect.py"
    path.write_text(
        _EXPECT.format(added=expect.get("added", ()), renames=expect.get("renames", {}))
    )
    got_code, out = _compare(old, new, "--expect", path)
    assert got_code == code, out
    assert any(report in line for line in out), out


def test_expect_files_list_only_eligible_removals():
    paths = sorted((TESTS / "render_expect").glob("task_*.py"))
    assert paths
    for path in paths:
        expect = render_dump._load(str(path))
        assert expect.REMOVED, path
        for name in expect.REMOVED:
            assert any(re.search(p, name) for p in expect.ONLY_OLD), (path, name)
