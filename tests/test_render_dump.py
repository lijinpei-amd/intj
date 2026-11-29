# pyright: standard
"""The render-dump plugin captures every resolution, and its comparer is exact."""

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

TESTS = pathlib.Path(__file__).parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
import render_dump  # noqa: E402

_INNER = """
import os
import subprocess
import sys

import triton

from intj import make_launcher
from intj.render import context, module


@triton.jit
def probe_kernel(x, n):
    pass


def test_resolve(monkeypatch):
    for _ in range(2):  # a miss or a disk load, then a process hit
        make_launcher(probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    monkeypatch.setattr(module, "_LOADED", {})  # a replaced cache
    make_launcher(probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    context.render(next(iter(module._LOADED)))  # a direct render
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); import inner_kernel; "
        "from intj import make_launcher; "
        "make_launcher(inner_kernel.probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)"
    )
    here = os.path.dirname(os.path.abspath(__file__))
    run = subprocess.run(
        [sys.executable, "-c", script, here], env=dict(os.environ), capture_output=True
    )
    assert run.returncode == 0, run.stderr
"""


def _run_inner(tmp_path, out):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / "test_inner.py").write_text(_INNER)
    (work / "inner_kernel.py").write_text(
        "import triton\n\n@triton.jit\ndef probe_kernel(x, n):\n    pass\n"
    )
    # the subprocess resolves the module the test built: same kernel source
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("INTJ_RENDER_DUMP")},
        "INTJ_RENDER_DUMP": str(out),
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(TESTS), str(work)]),
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "render_dump", "test_inner.py"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return sorted(p.name for p in out.iterdir() if p.suffix == ".c")


def test_capture_sees_hits_misses_replaced_caches_direct_renders_and_subprocesses(
    tmp_path,
):
    first, second = tmp_path / "first", tmp_path / "second"
    names = _run_inner(tmp_path, first)
    stem = "test_inner.py_test_resolve__probe_kernel__"
    assert names == [
        stem + "0.c",
        stem + "1.c",
        stem + "2.c",
        stem + "direct0.c",
        stem + "sub0_0.c",
    ]
    # warm disk cache, empty directory: the same files, the same renders
    assert _run_inner(tmp_path, second) == names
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


@pytest.mark.parametrize(
    "new_files,code,report",
    [
        ({"keep.c": ["a", "B"]}, 0, ["as-expected=1 removed=1"]),
        ({"keep.c": ["a"]}, 1, ["unexpected keep.c: expected 2 lines, got 1"]),
        ({"keep.c": ["a", "B"], "gone.c": ["x"]}, 1, ["unexpected-present gone.c"]),
        ({}, 1, ["missing keep.c"]),
        ({"keep.c": ["a", "B"], "extra.c": ["x"]}, 1, ["only-new extra.c"]),
    ],
    ids=["planned", "unplanned-deletion", "kept-deleted-test", "missing", "extra"],
)
def test_expect_checks_each_file_and_the_inventory(tmp_path, new_files, code, report):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "keep.c", "a", "b")
    _write(old, "gone.c", "x")
    new.mkdir()
    for name, content in new_files.items():
        _write(new, name, *content)
    expect = tmp_path / "expect.py"
    expect.write_text(
        textwrap.dedent(
            """
            ONLY_OLD = (r"^gone\\.c$",)

            def expected(name, old):
                return [line.upper() if line == "b" else line for line in old]
            """
        )
    )
    got_code, out = _compare(old, new, "--expect", expect)
    assert got_code == code
    assert all(line in out for line in report), out
