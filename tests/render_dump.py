# pyright: standard
"""Dumps the C source of every module intj resolves, and compares two dumps.

With `-p render_dump` and `INTJ_RENDER_DUMP=<dir>` (tests/ on PYTHONPATH), each
render is written to `<dir>/<id>__<kernel>__<n>.c`:

- every lookup in `intj.render.module._LOADED`, cache hit or miss, whatever
  mapping a test has put there (`<n>` counts per test and kernel), so the files
  a test produces do not depend on which earlier test first built a module;
- every render that bypasses the lookup, a test's direct `build` or `render`
  call (`direct<n>`);
- every lookup in a Python subprocess a test starts (`sub<k>_<n>`, `<k>`
  numbering the test's subprocesses that dump), through
  `render_dump_site/sitecustomize.py`.

`<id>` is the test's node id, or, for a fixture broader than one test,
`<scope node id>::<fixture>[<param id>]`, so it does not depend on which test
first requested it. A test module that sets `RENDER_DUMP_FILE = "x.py"` has
its ids read under that file of its directory: tests moved out of `x.py` keep
their renders' names.

`python tests/render_dump.py OLD NEW` compares two dumps, with blank lines
dropped and driver paths in `intj_dlopen("...")` normalized: `same`,
`deletions-only` (NEW is an in-order subsequence of OLD), `changed`, `only-old`
or `only-new`; it exits 1 on `changed` or `only-new`.

`python tests/render_dump.py OLD NEW --expect FILE --inventory FILE` checks a
planned change instead. The inventory lists every file the parent's capture
must hold, verified apart from the comparison (two capture runs agree); OLD
must hold exactly those and NEW exactly their planned successors. FILE may
define `expected_added(name) -> new_lines` to check a planned addition's
content too. FILE defines `expected(name, old_lines) -> new_lines` (raising
`ValueError` where a planned hunk does not apply as planned) and, to read
another file of either dump (a twin a render must equal), `bind(old, new)`,
called with both directories once the names check out; `REMOVED`, the
exact names of the files deleted tests leave behind (established by a capture
run of only those tests, not read from OLD), and `ONLY_OLD`, regexes every
`REMOVED` name must match; it may define `ADDED`, the exact names of planned
new-only files, and `rename(name) -> name`. Every `REMOVED` file must be in OLD
and gone from NEW, unless its name is another file's rename target (a test's
renders shift when one it made goes); every other OLD file must reach its own NEW file with
exactly the expected lines; every `ADDED` file must be new; nothing else may
appear, and neither dump may be empty. It exits 1 otherwise.
"""

from __future__ import annotations

import collections.abc
import functools
import importlib.util
import os
import re
import subprocess
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any

#: Holds the sitecustomize.py that starts capture in a subprocess.
SITE_DIR = Path(__file__).parent / "render_dump_site"


class _State:
    """What every capture hook of one process reads."""

    def __init__(self, root: Path, test: str, child: bool) -> None:
        self.root = root
        self.test = test
        self.child = child  # a subprocess: names its files `sub<k>_<n>`
        self.sub: int | None = None  # the subprocess's claimed `<k>`
        self.counts: dict[str, int] = {}
        # .rendering: our own render; .pending: a lookup's miss, whose load
        # comes next; .loading: the key that load is rendering
        self.local = threading.local()

    def dump(self, key: Any, kind: str = "") -> None:
        from intj.render import context

        if self.child:
            if self.sub is None:
                self.sub = self._claim()
            kind = f"sub{self.sub}_{kind}"
        stem = f"{self.test}__{key.module_name}__{kind}"
        n = self.counts.get(stem, 0)
        self.counts[stem] = n + 1
        self.local.rendering = True
        try:
            source = context.render(key)
        finally:
            self.local.rendering = False
        (self.root / f"{stem}{n}.c").write_text(source)

    def _claim(self) -> int:
        """Returns the first `<k>` no earlier subprocess of this test claimed."""
        claims = self.root / ".claims"
        claims.mkdir(parents=True, exist_ok=True)
        k = 0
        while True:
            try:
                os.close(os.open(claims / f"{self.test}.{k}", os.O_CREAT | os.O_EXCL))
                return k
            except FileExistsError:
                k += 1


class _Recorder(collections.abc.MutableMapping):
    """Stands in for a `_LOADED` mapping, which keeps every entry; dumps each `get`."""

    def __init__(self, data: Any, state: _State) -> None:
        self.data = data
        self.state = state

    def get(self, key: Any, default: Any = None) -> Any:
        found = self.data.get(key, default)
        if hasattr(key, "module_name"):
            self.state.dump(key)
            self.state.local.pending = key if found is None else None
        return found

    def __getitem__(self, key: Any) -> Any:
        return self.data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.data[key] = value

    def __delitem__(self, key: Any) -> None:
        del self.data[key]

    def __iter__(self) -> Any:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


#: Every wrapper `_owned` made. Recognized by identity: `functools.wraps` on a
#: test's spy copies a wrapper's attributes, not its identity.
_WRAPPERS: weakref.WeakSet[Any] = weakref.WeakSet()


def _owned(load: Any, state: _State) -> Any:
    """Wraps `load` so the render of a just-missed lookup's key is not dumped again.

    Only the load called right after its lookup missed owns that key's render,
    including through any loaders it delegates to with the same key (a test's
    spy calling the saved `load`); a test calling `load` itself renders
    directly. Each call restores the state it found, raising or not, so a
    failed or warm load leaves nothing behind.
    """
    if not callable(load) or load in _WRAPPERS:
        return load

    @functools.wraps(load)
    def owned(key: Any, *args: Any, **kwargs: Any) -> Any:
        local = state.local
        previous = getattr(local, "loading", None)
        pending, local.pending = getattr(local, "pending", None), None
        if pending is key:
            local.loading = key  # the load its lookup's miss starts
        elif previous is not key:
            local.loading = None  # a direct call
        # else: the owning load delegating with the same key keeps ownership
        try:
            return load(key, *args, **kwargs)
        finally:
            local.loading = previous

    _WRAPPERS.add(owned)
    return owned


def install(root: Path, test: str, child: bool = False) -> _State:
    """Starts capture in this process; idempotent."""
    from intj.render import context, module

    state = getattr(module, "_render_dump_state", None)
    if state is not None:
        return state
    state = _State(root, test, child)
    root.mkdir(parents=True, exist_ok=True)

    class Watched(type(module)):
        # a test that replaces `_LOADED` or `load` gets them recorded too
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_LOADED" and not isinstance(value, _Recorder):
                value = _Recorder(value, state)
            elif name == "load":
                value = _owned(value, state)
            super().__setattr__(name, value)

    module.__class__ = Watched  # pyright: ignore[reportAttributeAccessIssue]
    module._render_dump_state = state  # pyright: ignore[reportAttributeAccessIssue]
    module._LOADED = module._LOADED  # pyright: ignore[reportAttributeAccessIssue]
    module.load = module.load  # pyright: ignore[reportAttributeAccessIssue]

    from_key = context.RenderContext.__dict__["from_key"].__func__

    def recorded(cls: Any, key: Any) -> Any:
        local = state.local
        if getattr(local, "loading", None) is not key and not getattr(
            local, "rendering", False
        ):
            state.dump(key, "direct")
        return from_key(cls, key)

    context.RenderContext.from_key = classmethod(recorded)  # pyright: ignore[reportAttributeAccessIssue]
    return state


_state: _State | None = None
_popen_init = subprocess.Popen.__init__


def pytest_configure(config: Any) -> None:
    global _state
    out = os.environ.get("INTJ_RENDER_DUMP")
    if not out:
        return
    root = str(Path(out).resolve())
    os.environ["INTJ_RENDER_DUMP"] = root
    _state = install(Path(root), "session")

    def popen_init(self: Any, args: Any, *rest: Any, **kwargs: Any) -> None:
        program = args[0] if isinstance(args, (list, tuple)) and args else None
        env = kwargs.get("env")
        env = dict(os.environ if env is None else env)
        if (
            _state is not None
            and program is not None
            and os.path.realpath(os.fspath(program)) == os.path.realpath(sys.executable)
            # a nested harness dumping elsewhere keeps its own capture
            and env.get("INTJ_RENDER_DUMP", root) == root
        ):
            path = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            # first: a sitecustomize further on would shadow the capture
            # bootstrap, which runs it in turn
            env.update(
                INTJ_RENDER_DUMP=root,
                INTJ_RENDER_DUMP_TEST=_state.test,
                PYTHONPATH=os.pathsep.join([str(SITE_DIR), *path]),
            )
            kwargs["env"] = env
        _popen_init(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = popen_init  # pyright: ignore[reportAttributeAccessIssue]


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _hookimpl(**kwargs: Any) -> Any:
    try:
        import pytest
    except ImportError:  # a subprocess or the comparer: no pytest hooks needed
        return lambda fn: fn
    return pytest.hookimpl(**kwargs)


def _render_id(node: Any) -> str:
    # the node's id, with its file read as the one its module names, if any
    nodeid: str = node.nodeid
    home = getattr(getattr(node, "module", None), "RENDER_DUMP_FILE", None)
    if isinstance(home, str):  # a file name in the same directory
        path, sep, rest = nodeid.partition("::")
        directory = path.rpartition("/")[0]
        nodeid = (f"{directory}/" if directory else "") + home + sep + rest
    return nodeid


@_hookimpl(tryfirst=True)
def pytest_runtest_setup(item: Any) -> None:
    if _state is not None:
        _state.test = _sanitize(_render_id(item))


@_hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef: Any, request: Any) -> Any:
    if _state is None or fixturedef.scope == "function":
        yield
        return
    name = f"{_render_id(request.node)}::{fixturedef.argname}"
    if hasattr(request, "param"):
        ids = fixturedef.ids
        if callable(ids):
            pid = ids(request.param)
        elif ids:
            pid = ids[request.param_index]
        else:
            pid = request.param
        name += f"[{pid}]"
    saved, _state.test = _state.test, _sanitize(name)
    try:
        yield
    finally:
        _state.test = saved


# A module dlopens its driver by absolute path: the launcher base's digest
# directory, or a pytest tmp dir. Neither says anything about the render.
#: the generated driver load around a plain path or soname: ASCII letters,
#: digits and `_./+=,:@%~-` only, so the C string is exactly the text between
#: the quotes (no escape, quote, space, control or other Unicode character)
_DLOPEN = re.compile(
    r'^  void \*gpu = intj_dlopen\("[A-Za-z0-9_./+=,:@%~-]+"\);$', re.ASCII
)
_DLOPEN_LINE = '  void *gpu = intj_dlopen("<path>");'
#: what C reads as whitespace inside a line
_C_SPACE = " \t\v\f\r"


def lines(path: Path) -> list[str]:
    """Returns a dump's lines as C reads them, blanks dropped and the driver path normalized.

    Only the generated `intj_dlopen` statement with a plain path is normalized:
    an escape such as `\\000` would change the string `dlopen` receives.

    Only a newline ends a C line: `str.splitlines` also splits at `\\v`, `\\f`
    and other separators that C reads as whitespace inside one line. A line is
    blank only if every character is C whitespace (`str.strip()` also drops
    U+2028 and other Unicode spaces, which the compiler reads as tokens). A
    blank line after a backslash continuation is kept, since it ends the
    directive.
    """
    kept: list[str] = []
    previous = ""
    for line in path.read_text().split("\n"):
        if line.strip(_C_SPACE) or previous.rstrip(_C_SPACE).endswith("\\"):
            kept.append(_DLOPEN_LINE if _DLOPEN.match(line) else line)
        previous = line
    return kept


def _is_subsequence(new: list[str], old: list[str]) -> bool:
    remaining = iter(old)
    return all(any(line == candidate for candidate in remaining) for line in new)


def verdict(old: Path, new: Path) -> str:
    a, b = lines(old), lines(new)
    if a == b:
        return "same"
    return "deletions-only" if _is_subsequence(b, a) else "changed"


def _dumps(directory: Path) -> set[str]:
    """Returns the names of a dump's render files."""
    return {p.name for p in directory.iterdir() if p.suffix == ".c" and p.is_file()}


def _unusable(*dumps: Path) -> list[str]:
    """Returns what makes a dump unusable by name alone: none, or a `.c` that is no file."""
    problems = [f"empty-dump {d}" for d in dumps if not _dumps(d)]
    problems += [
        f"not-a-file {d.name}/{p.name}"
        for d in dumps
        for p in sorted(d.iterdir())
        if p.suffix == ".c" and not p.is_file()
    ]
    return problems


def _empty_files(*dumps: Path) -> list[str]:
    return [
        f"empty-file {d.name}/{name}"
        for d in dumps
        for name in sorted(_dumps(d))
        if not lines(d / name)
    ]


def main(old_dir: str, new_dir: str) -> int:
    old, new = Path(old_dir), Path(new_dir)
    problems = _unusable(old, new)
    problems += _empty_files(old, new)
    for problem in problems:
        print(problem)
    old_names, new_names = _dumps(old), _dumps(new)
    counts: dict[str, int] = {}
    for name in sorted(old_names | new_names):
        if name not in new_names:
            result = "only-old"
        elif name not in old_names:
            result = "only-new"
        else:
            result = verdict(old / name, new / name)
        counts[result] = counts.get(result, 0) + 1
        if result != "same":
            print(result, name)
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if problems or counts.get("changed") or counts.get("only-new") else 0


def _load(path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_render_expect", path)
    assert spec is not None and spec.loader is not None
    expect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(expect)
    return expect


def _first_difference(want: list[str], got: list[str]) -> str:
    for i, (w, g) in enumerate(zip(want, got)):
        if w != g:
            return f"line {i + 1}: expected {w!r}, got {g!r}"
    return f"expected {len(want)} lines, got {len(got)}"


def _names(path: str) -> set[str]:
    return {
        line.strip() for line in Path(path).read_text().splitlines() if line.strip()
    }


def check(old_dir: str, new_dir: str, expect_path: str, inventory_path: str) -> int:
    """Checks NEW against OLD with the planned change in `expect_path` applied.

    `inventory_path` lists every file the parent's capture must hold, verified
    apart from this comparison. Names come first: OLD must hold exactly the
    inventory and NEW exactly its planned successors (removals, unique renames,
    additions); any name error is reported and ends the check before a single
    file is read or `expected()` runs. Then empty files, then each pair's
    content.
    """
    old, new = Path(old_dir), Path(new_dir)
    expect = _load(expect_path)
    inventory = _names(inventory_path)
    only_old = [re.compile(p) for p in expect.ONLY_OLD]
    removed = set(expect.REMOVED)
    added = set(getattr(expect, "ADDED", ()))
    rename = getattr(expect, "rename", lambda name: name)
    old_names, new_names = _dumps(old), _dumps(new)
    counts: dict[str, int] = {}

    # names: nothing below reads a file
    errors = _unusable(old, new)
    if not inventory:
        errors.append(f"empty-inventory {inventory_path}")
    errors += [f"missing-old {name}" for name in sorted(inventory - old_names)]
    errors += [f"extra-old {name}" for name in sorted(old_names - inventory)]
    # a removed file's name may come back only as another file's successor
    targets = {rename(name) for name in inventory - removed}
    for name in sorted(removed):
        if not any(p.search(name) for p in only_old):
            errors.append(f"ineligible-removal {name}")
        if name not in inventory or name not in old_names:
            errors.append(f"missing-removed {name}")  # a deleted test's file is absent
        elif name in new_names and name not in targets:
            errors.append(f"unexpected-present {name}")
    sources: dict[str, str] = {}
    for name in sorted(inventory - removed):
        target = rename(name)
        if target in sources:
            errors.append(f"duplicate-target {target}: {sources[target]} and {name}")
        else:
            sources[target] = name
    for name in sorted(added):
        if name in sources or name in inventory:
            errors.append(f"added-collides {name}")
    errors += [f"missing {sources[n]}" for n in sorted(set(sources) - new_names)]
    errors += [f"missing-added {n}" for n in sorted(added - new_names)]
    expected_new = set(sources) | added
    errors += [f"only-new {n}" for n in sorted(new_names - expected_new - removed)]
    if errors:
        for error in errors:
            print(error)
        print(f"errors={len(errors)} (names; no file read)")
        return 1

    # contents
    bind = getattr(expect, "bind", None)
    if bind is not None:
        bind(old, new)
    for name in sorted(removed):
        print("removed", name)
    counts["removed"] = len(removed)
    if added:
        counts["added"] = len(added)
    errors = _empty_files(old, new)
    expected_added = getattr(expect, "expected_added", None)
    for name in sorted(added):
        if expected_added is None:
            continue
        try:
            want = expected_added(name)
        except ValueError as error:
            errors.append(f"unexpected {name}: plan does not apply: {error}")
            continue
        got = lines(new / name)
        if want != got:
            errors.append(f"unexpected {name}: {_first_difference(want, got)}")
    for target, name in sorted(sources.items()):
        got = lines(new / target)
        try:
            want = expect.expected(name, lines(old / name))
        except ValueError as error:
            errors.append(f"unexpected {target}: plan does not apply: {error}")
            continue
        if want == got:
            counts["as-expected"] = counts.get("as-expected", 0) + 1
        else:
            errors.append(f"unexpected {target}: {_first_difference(want, got)}")
    for error in errors:
        print(error)
    counts["errors"] = len(errors)
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if errors else 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) == 2:
        sys.exit(main(argv[0], argv[1]))
    if len(argv) == 6 and argv[2] == "--expect" and argv[4] == "--inventory":
        sys.exit(check(argv[0], argv[1], argv[3], argv[5]))
    sys.exit("usage: render_dump.py OLD NEW [--expect FILE --inventory FILE]")
