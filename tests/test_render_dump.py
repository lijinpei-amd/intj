# pyright: standard
"""The render-dump plugin captures every resolution, and its comparer is exact."""

import importlib.util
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
import functools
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


@triton.jit
def spy_kernel(x, n):
    pass


@triton.jit
def decorated_kernel(x, n):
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
    # children with their own sitecustomize (a module, then a package with a
    # relative import), on a PYTHONPATH each replaces
    here = os.path.dirname(os.path.abspath(__file__))
    script = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); import inner_kernel, intj; "
        "open(os.environ['INTJ_PROBE_LOG'], 'a').write("
        "f'child-{sys.argv[2]} {os.getpid()} {intj.__file__}\\\\n'); "
        "from intj import make_launcher; "
        "make_launcher(inner_kernel.probe_kernel, no_gpu=True)(0, 0, 1, 0, 1)"
    )
    for hook in ("module", "package"):
        path = os.pathsep.join(
            [os.path.join(here, f"ambient-{hook}"), os.environ["INTJ_PACKAGE_PARENT"]]
        )
        run = subprocess.run(
            [sys.executable, "-c", script, here, hook],
            env={**os.environ, "PYTHONPATH": path},
            capture_output=True,
        )
        assert run.returncode == 0, run.stderr


def test_delegating_spy(monkeypatch):
    saved = module.load
    calls = []

    def spy(key, *rest):
        calls.append(key)
        return saved(key, *rest)

    monkeypatch.setattr(module, "_LOADED", {})
    monkeypatch.setattr(module, "load", spy)
    make_launcher(spy_kernel, no_gpu=True)(0, 0, 1, 0, 1)  # one capture, cold or warm
    assert len(calls) == 1


def test_decorated_failing_spy(monkeypatch):
    keys = []
    saved = module.load

    @functools.wraps(saved)  # copies whatever attributes the saved loader has
    def spy(key, *rest):
        keys.append(key)
        raise RuntimeError("spy")

    monkeypatch.setattr(module, "_LOADED", {})
    monkeypatch.setattr(module, "load", spy)
    with pytest.raises(RuntimeError, match="spy"):
        make_launcher(decorated_kernel, no_gpu=True)(0, 0, 1, 0, 1)
    # a loader that always renders, called directly: its render is direct
    monkeypatch.setattr(module, "load", lambda key, *rest: context.render(key))
    module.load(keys[0], "inner")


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
    (work / "ambient-module").mkdir(parents=True, exist_ok=True)
    (work / "ambient-package" / "sitecustomize").mkdir(parents=True, exist_ok=True)
    (work / "test_inner.py").write_text(_INNER)
    (work / "inner_kernel.py").write_text(
        "import triton\n\n@triton.jit\ndef probe_kernel(x, n):\n    pass\n"
    )
    startup = (
        "import os\n"
        "with open(os.environ['INTJ_PROBE_LOG'], 'a') as log:\n"
        "    log.write(f'ambient-{0} {{os.getpid()}}\\n')\n"
    )
    (work / "ambient-module" / "sitecustomize.py").write_text(startup.format("module"))
    package = work / "ambient-package" / "sitecustomize"
    (package / "__init__.py").write_text("from . import helper\n")
    (package / "helper.py").write_text(startup.format("package"))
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
    # the comparer cases below need no triton; only this one builds launchers
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")
    first, second = tmp_path / "first", tmp_path / "second"
    names, entries = _run_inner(tmp_path, first)
    resolve = "test_inner.py_test_resolve__probe_kernel__"
    failed = "test_inner.py_test_failed_load__failing_kernel__"
    decorated = "test_inner.py_test_decorated_failing_spy__decorated_kernel__"
    assert names == sorted(
        [
            resolve + "0.c",
            resolve + "1.c",
            resolve + "2.c",
            resolve + "direct0.c",
            resolve + "sub0_0.c",
            resolve + "sub1_0.c",
            failed + "0.c",
            failed + "direct0.c",
            "test_inner.py_test_delegating_spy__spy_kernel__0.c",
            decorated + "0.c",
            decorated + "direct0.c",
        ]
    )
    # the nested pytest and its children load the intj under test, and each
    # child that dumped also ran its own sitecustomize, module or package
    by_role = {entry[0]: entry[1:] for entry in entries}
    roles = {
        "pytest",
        "child-module",
        "child-package",
        "ambient-module",
        "ambient-package",
    }
    assert set(by_role) == roles, entries
    assert by_role["pytest"][1] == by_role["child-module"][1] == intj.__file__
    assert by_role["child-package"][1] == intj.__file__
    for hook in ("module", "package"):
        assert by_role[f"ambient-{hook}"][0] == by_role[f"child-{hook}"][0]
    # warm disk cache, empty directory: the same files, the same renders
    assert _run_inner(tmp_path, second)[0] == names
    for name in names:
        assert render_dump.lines(first / name) == render_dump.lines(second / name)


_HOME = """
import triton
from intj import make_launcher

@triton.jit
def home_kernel(x, n):
    pass

def test_here():
    make_launcher(home_kernel, no_gpu=True)(0, 0, 1, 0, 1)
"""

_MOVED = """
import pytest
from intj import make_launcher
from test_home import home_kernel

RENDER_DUMP_FILE = "test_home.py"

@pytest.fixture(scope="module")
def built():
    make_launcher(home_kernel, no_gpu=True)(0, 0, 1, 0, 1)

def test_moved(built):
    make_launcher(home_kernel, no_gpu=True)(0, 0, 1, 0, 1)
"""


def test_a_moved_test_keeps_its_render_names(tmp_path):
    """A module setting `RENDER_DUMP_FILE` has its tests' and its module-scoped
    fixtures' renders named under that file."""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    (work / "test_home.py").write_text(_HOME)
    (work / "test_moved.py").write_text(_MOVED)
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("INTJ_RENDER_DUMP")},
        "INTJ_RENDER_DUMP": str(out),
        "PYTHONPATH": os.pathsep.join([str(PACKAGE_PARENT), str(TESTS), str(work)]),
        "TRITON_HOME": str(tmp_path / "triton-home"),
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "render_dump"]
        + ["test_home.py", "test_moved.py"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert sorted(p.name for p in out.iterdir()) == [
        "test_home.py_built__home_kernel__0.c",
        "test_home.py_test_here__home_kernel__0.c",
        "test_home.py_test_moved__home_kernel__0.c",
    ]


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


_C = (
    "#ifndef NDEBUG\n#define NDEBUG\n#endif\n"
    '  void *gpu = intj_dlopen("/a/b.so");\n'
    "#if defined(A) && \\\n    defined(B)\nint x;\n#endif\n"
    "bound->intern = Py_NewRef(interner);\n"
)


def _verdict(tmp_path, new_text):
    old, new = tmp_path / "old.c", tmp_path / "new.c"
    old.write_text(_C)
    new.write_text(new_text)
    return render_dump.verdict(old, new)


@pytest.mark.parametrize("separator", ["\v", "\f", "\x1c", "\x85", "\u2028"])
def test_only_a_newline_ends_a_c_line(tmp_path, separator):
    """GCC reads `#endif<VT>stmt` as one directive line and drops `stmt`."""
    joined = _C.replace("#endif\nbound->intern", f"#endif{separator}bound->intern")
    assert joined != _C
    assert _verdict(tmp_path, joined) == "changed"


@pytest.mark.parametrize("space", ["\u2028", "\u00a0", "\u3000"])
def test_a_line_of_unicode_space_is_not_blank(tmp_path, space):
    """C whitespace is space, tab, VT, FF and CR; GCC reads U+2028 as a stray token."""
    added = _C.replace("#define NDEBUG\n", f"#define NDEBUG\n{space}\n")
    assert _verdict(tmp_path, added) == "changed"


def test_a_line_of_c_whitespace_is_blank(tmp_path):
    added = _C.replace("#define NDEBUG\n", "#define NDEBUG\n \t\v\f\r\n")
    assert _verdict(tmp_path, added) == "same"


def test_a_blank_line_ending_a_continued_directive_counts(tmp_path):
    split = _C.replace("&& \\\n    defined(B)", "&& \\\n\n    defined(B)")
    assert split != _C
    assert _verdict(tmp_path, split) == "changed"


@pytest.mark.parametrize(
    "literal",
    [
        '"/mnt\\000/b.so"',
        '"/a/b.so" "x"',
        '""',
        '"/a/\\"b.so"',
        '"/a/b.so"  ',
        '"/mnt\u0085/b.so"',
        '"/mnt\u2028/b.so"',
        '"/mnt\u00a0/b.so"',
        '"/mnt\x7f/b.so"',
        '"/mnt\t/b.so"',
        '"/mnt /b.so"',
    ],
    ids=[
        "nul-escape",
        "concatenated",
        "empty",
        "escaped-quote",
        "trailing-space",
        "c1-next-line",
        "line-separator",
        "no-break-space",
        "delete",
        "tab",
        "space",
    ],
)
def test_only_a_plain_driver_path_is_normalized(tmp_path, literal):
    """The generated `intj_dlopen` statement is normalized only around a plain path:
    `"/mnt\\000/b.so"` is a C string that ends at `/mnt`, and GCC keeps a raw
    U+0085 in the string, so `dlopen` looks for another file."""
    edited = _C.replace('intj_dlopen("/a/b.so");', f"intj_dlopen({literal});")
    assert edited != _C
    assert _verdict(tmp_path, edited) == "changed"


def test_a_harmless_blank_line_and_a_driver_path_are_the_same(tmp_path):
    moved = _C.replace("int x;\n", "int x;\n\n  \n").replace("/a/b.so", "/c/d.so")
    assert moved != _C
    assert _verdict(tmp_path, moved) == "same"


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


def expected_added(name):
    return ["n"]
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
        # a planned addition whose content is not the planned one
        (
            {},
            {"keep.c": ["a", "B"], "new.c": ["x"]},
            {"added": ("new.c",)},
            1,
            "unexpected new.c",
        ),
        # both captures lost the same kept file: the parent inventory still has it
        ({"also.c": None}, {"keep.c": ["a", "B"]}, {}, 1, "missing-old also.c"),
        # OLD holds a file the parent inventory does not
        ({}, {"keep.c": ["a", "B"]}, {"stray": "stray.c"}, 1, "extra-old stray.c"),
        # a removed file's name taken by a shifted successor of another file
        (
            {"next.c": ["a", "b"]},
            {"keep.c": ["a", "B"], "gone.c": ["a", "B"]},
            {"renames": {"next.c": "gone.c"}},
            0,
            "as-expected=2",
        ),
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
        "wrong-addition",
        "paired-omission",
        "extra-old",
        "reused-removed-name",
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
    if "stray" in expect:
        _write(old, expect["stray"], "s")
    inventory = tmp_path / "old.inventory"  # what the parent's capture verified
    inventory.write_text("".join(f"{name}\n" for name in sorted(files)))
    new.mkdir()
    for name, content in new_files.items():
        _write(new, name, *content)
    path = tmp_path / "expect.py"
    path.write_text(
        _EXPECT.format(added=expect.get("added", ()), renames=expect.get("renames", {}))
    )
    got_code, out = _compare(old, new, "--expect", path, "--inventory", inventory)
    assert got_code == code, out
    assert any(report in line for line in out), out


@pytest.mark.parametrize("hinted,code", [("b", 0), ("c", 1)])
def test_expect_may_read_either_dump_through_bind(tmp_path, hinted, code):
    """`bind(old, new)` lets an expectation require a render to equal a twin."""
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "hinted.c", "x")
    _write(old, "twin.c", "a")
    _write(new, "hinted.c", hinted)
    _write(new, "twin.c", "b")
    inventory = tmp_path / "old.inventory"
    inventory.write_text("hinted.c\ntwin.c\n")
    path = tmp_path / "expect.py"
    path.write_text(
        "ONLY_OLD = ()\nREMOVED = ()\nDIRS = {}\n\n"
        "def bind(old, new):\n    DIRS.update(old=old, new=new)\n\n"
        "def expected(name, old):\n"
        "    if name == 'hinted.c':\n"
        "        return (DIRS['new'] / 'twin.c').read_text().split()\n"
        "    return ['b']\n"
    )
    got, out = _compare(old, new, "--expect", path, "--inventory", inventory)
    assert got == code, out


def test_expect_requires_the_parent_inventory(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "keep.c", "a")
    _write(new, "keep.c", "a")
    path = tmp_path / "expect.py"
    path.write_text(
        "ONLY_OLD = ()\nREMOVED = ()\n\ndef expected(name, old):\n    return old\n"
    )
    code, _ = _compare(old, new, "--expect", path)
    assert code != 0


def test_expect_files_list_only_eligible_removals():
    paths = sorted((TESTS / "render_expect").glob("task_*.py"))
    assert paths
    for path in paths:
        expect = render_dump._load(str(path))
        # explicit, possibly empty (a task deleting no test), each entry eligible
        assert isinstance(expect.REMOVED, tuple), path
        for name in expect.REMOVED:
            assert any(re.search(p, name) for p in expect.ONLY_OLD), (path, name)


def test_expect_rejects_names_before_reading_any_file(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "keep.c", "a")
    _write(new, "keep.c", "a")
    (old / "stray.c").mkdir()  # not a file: reported by name, never read
    path = tmp_path / "expect.py"
    path.write_text(
        "ONLY_OLD = ()\nREMOVED = ()\n\n"
        "def expected(name, old):\n    raise AssertionError('expected() ran')\n"
    )
    inventory = tmp_path / "old.inventory"
    inventory.write_text("keep.c\nmissing.c\n")  # missing.c: in neither dump
    code, out = _compare(old, new, "--expect", path, "--inventory", inventory)
    assert code == 1, out
    assert "missing-old missing.c" in out and "not-a-file old/stray.c" in out, out
    assert not any("expected() ran" in line or "Traceback" in line for line in out), out


def test_the_plain_comparer_reports_a_directory_by_name(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "x.c", "a")
    _write(new, "x.c", "a")
    (new / "stray.c").mkdir()
    code, out = _compare(old, new)
    assert code == 1 and "not-a-file new/stray.c" in out, out


_REGION = """\
/* first comment
 * continued */
static int f(int x) {
  return x; /* } */
}
static const char *const names[1] = {
    "{", NULL};
static PyObject *g(void) {
  return NULL;
}
"""


def _edit(text, old, new):
    edited = text.replace(old, new, 1)
    assert edited != text, old  # a fixture that edits nothing proves nothing
    return edited


@pytest.mark.parametrize(
    "text,error",
    [
        (_REGION, None),
        # a comment inside a header is whitespace
        (
            _edit(
                _REGION, "PyObject *g(void) {", "PyObject *g /* harmless */ (void) {"
            ),
            None,
        ),
        (
            _edit(
                _REGION, "static PyObject *g", "#define UNPLANNED 1\nstatic PyObject *g"
            ),
            "directive",
        ),
        (
            _edit(_REGION, "static int f", "  #define UNPLANNED 1\nstatic int f"),
            "directive",
        ),
        # a comment is preprocessing whitespace: this is still a directive
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "/* c */ #define UNPLANNED 1\nstatic PyObject *g",
            ),
            "directive",
        ),
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "%:define UNPLANNED 1\nstatic PyObject *g",
            ),
            "directive",
        ),
        # a macro defined inside a discarded body affects later C too
        (
            _edit(
                _REGION,
                "static int f(int x) {",
                "static int f(int x) {\n#define UNPLANNED 1",
            ),
            "directive",
        ),
        # the preprocessor joins spliced lines before it tokenizes
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "%\\\n:define UNPLANNED 1\nstatic PyObject *g",
            ),
            "continuation",
        ),
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "??/\n#define UNPLANNED 1\nstatic PyObject *g",
            ),
            "continuation",
        ),
        # GCC and Clang splice across trailing horizontal whitespace too
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "%\\ \n:define UNPLANNED 1\nstatic PyObject *g",
            ),
            "continuation",
        ),
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "%\\\t\n:define UNPLANNED 1\nstatic PyObject *g",
            ),
            "continuation",
        ),
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "%??/ \n:define UNPLANNED 1\nstatic PyObject *g",
            ),
            "continuation",
        ),
        # a pragma operator acts like a directive, from inside a body too
        (
            _edit(_REGION, "  return x;", '  _Pragma("GCC poison g")\n  return x;'),
            "_Pragma",
        ),
        (
            _edit(_REGION, "NULL};", "NULL}, *const other[1] = {NULL};"),
            "second declarator",
        ),
        (
            _edit(
                _REGION,
                "static PyObject *g(void) {\n  return NULL;\n}",
                "static PyObject *g(void);",
            ),
            "body",
        ),
        (_edit(_REGION, ' = {\n    "{", NULL};', ";"), "initializer"),
        (_edit(_REGION, ' = {\n    "{", NULL};', " = ;"), "initializer"),
        (
            _edit(
                _REGION,
                "static PyObject *g",
                "  static int h(void) { return 7; }\nstatic PyObject *g",
            ),
            "unplanned",
        ),
    ],
    ids=[
        "planned",
        "comment-in-header",
        "directive",
        "indented-directive",
        "comment-prefixed-directive",
        "digraph-directive",
        "directive-in-body",
        "spliced-digraph",
        "trigraph-splice",
        "spaced-splice",
        "tabbed-splice",
        "spaced-trigraph-splice",
        "pragma-operator",
        "second-declarator",
        "missing-body",
        "missing-initializer",
        "unbraced-initializer",
        "helper",
    ],
)
def test_task_2_regions_hold_only_the_planned_declarations(text, error):
    task_2 = render_dump._load(str(TESTS / "render_expect" / "task_2.py"))
    planned = (("f", "function"), ("names", "initializer"), ("g", "function"))
    if error is None:
        start, end = task_2._region(text, "/* first comment", planned)
        assert (start, end) == (0, len(text))
    else:
        with pytest.raises(ValueError, match=error):
            task_2._region(text, "/* first comment", planned)
