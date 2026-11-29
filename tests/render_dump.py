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
first requested it.

`python tests/render_dump.py OLD NEW` compares two dumps, with blank lines
dropped and driver paths in `intj_dlopen("...")` normalized: `same`,
`deletions-only` (NEW is an in-order subsequence of OLD), `changed`, `only-old`
or `only-new`; it exits 1 on `changed` or `only-new`.

`python tests/render_dump.py OLD NEW --expect FILE` checks a planned change
instead. FILE defines `expected(name, old_lines) -> new_lines` (raising
`ValueError` where a planned hunk does not apply as planned), `REMOVED`, the
exact names of the files deleted tests leave behind (established by a capture
run of only those tests, not read from OLD), and `ONLY_OLD`, regexes every
`REMOVED` name must match; it may define `ADDED`, the exact names of planned
new-only files, and `rename(name) -> name`. Every `REMOVED` file must be in OLD
and gone from NEW; every other OLD file must reach its own NEW file with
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


def _owned(load: Any, state: _State) -> Any:
    """Wraps `load` so the render of a just-missed lookup's key is not dumped again.

    Only a load called right after its lookup missed is owned; a test calling
    `load` itself renders directly. Ownership ends when the call does, raising
    or not, so a failed or warm load leaves nothing behind.
    """
    if getattr(load, "_render_dump_owned", False) or not callable(load):
        return load

    @functools.wraps(load)
    def owned(key: Any, *args: Any, **kwargs: Any) -> Any:
        local = state.local
        mine = getattr(local, "pending", None) is key
        local.pending = None
        previous = getattr(local, "loading", None)
        local.loading = key if mine else None
        try:
            return load(key, *args, **kwargs)
        finally:
            local.loading = previous

    owned._render_dump_owned = True  # pyright: ignore[reportAttributeAccessIssue]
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


@_hookimpl(tryfirst=True)
def pytest_runtest_setup(item: Any) -> None:
    if _state is not None:
        _state.test = _sanitize(item.nodeid)


@_hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef: Any, request: Any) -> Any:
    if _state is None or fixturedef.scope == "function":
        yield
        return
    name = f"{request.node.nodeid}::{fixturedef.argname}"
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
_DLOPEN = re.compile(r'intj_dlopen\("[^"]*"\)')


def lines(path: Path) -> list[str]:
    """Returns a dump's lines, blank ones dropped and driver paths normalized."""
    return [
        _DLOPEN.sub('intj_dlopen("<path>")', line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _is_subsequence(new: list[str], old: list[str]) -> bool:
    remaining = iter(old)
    return all(any(line == candidate for candidate in remaining) for line in new)


def verdict(old: Path, new: Path) -> str:
    a, b = lines(old), lines(new)
    if a == b:
        return "same"
    return "deletions-only" if _is_subsequence(b, a) else "changed"


def _dumps(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir() if p.suffix == ".c"}


def _empty(old: Path, new: Path) -> list[str]:
    """Returns the problems that make a comparison meaningless: no dump, empty files."""
    problems = [f"empty-dump {d}" for d in (old, new) if not _dumps(d)]
    problems += [
        f"empty-file {d.name}/{name}"
        for d in (old, new)
        for name in sorted(_dumps(d))
        if not lines(d / name)
    ]
    return problems


def main(old_dir: str, new_dir: str) -> int:
    old, new = Path(old_dir), Path(new_dir)
    problems = _empty(old, new)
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
    spec.loader.exec_module(expect)  # pyright: ignore[reportAttributeAccessIssue]  # 3.8 stubs lack it
    return expect


def _first_difference(want: list[str], got: list[str]) -> str:
    for i, (w, g) in enumerate(zip(want, got)):
        if w != g:
            return f"line {i + 1}: expected {w!r}, got {g!r}"
    return f"expected {len(want)} lines, got {len(got)}"


def check(old_dir: str, new_dir: str, expect_path: str) -> int:
    """Checks NEW against OLD with the planned change in `expect_path` applied."""
    old, new = Path(old_dir), Path(new_dir)
    expect = _load(expect_path)
    only_old = [re.compile(p) for p in expect.ONLY_OLD]
    removed = set(expect.REMOVED)
    added = set(getattr(expect, "ADDED", ()))
    rename = getattr(expect, "rename", lambda name: name)
    old_names, new_names = _dumps(old), _dumps(new)
    errors: list[str] = _empty(old, new)
    counts: dict[str, int] = {}

    def count(result: str) -> None:
        counts[result] = counts.get(result, 0) + 1

    for name in sorted(removed):
        if not any(p.search(name) for p in only_old):
            errors.append(f"ineligible-removal {name}")
        if name not in old_names:
            errors.append(f"missing-removed {name}")  # OLD lacks a deleted test's file
        elif name in new_names:
            errors.append(f"unexpected-present {name}")
        else:
            count("removed")
            print("removed", name)
    sources: dict[str, str] = {}
    for name in sorted(old_names - removed):
        target = rename(name)
        if target in sources:
            errors.append(f"duplicate-target {target}: {sources[target]} and {name}")
            continue
        sources[target] = name
        if target not in new_names:
            errors.append(f"missing {name}")
            continue
        got = lines(new / target)
        try:
            want = expect.expected(name, lines(old / name))
        except ValueError as error:
            errors.append(f"unexpected {target}: plan does not apply: {error}")
            continue
        if want == got:
            count("as-expected")
        else:
            errors.append(f"unexpected {target}: {_first_difference(want, got)}")
    for name in sorted(added):
        if name in old_names or name not in new_names or name in sources:
            errors.append(f"missing-added {name}")
        else:
            count("added")
    for name in sorted(new_names - set(sources) - added - (removed & new_names)):
        errors.append(f"only-new {name}")
    for error in errors:
        print(error)
    counts["errors"] = len(errors)
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if errors else 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) == 4 and argv[2] == "--expect":
        sys.exit(check(argv[0], argv[1], argv[3]))
    sys.exit(main(argv[0], argv[1]))
