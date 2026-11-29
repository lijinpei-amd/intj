# pyright: standard
"""Dumps the C source of every module intj resolves, and compares two dumps.

With `-p render_dump` and `INTJ_RENDER_DUMP=<dir>` (tests/ on PYTHONPATH),
every module lookup, cache hit or miss, writes the key's render to
`<dir>/<test id>__<kernel>__<n>.c`, so the files a test produces do not depend
on which earlier test first built a module.

`python tests/render_dump.py OLD NEW` compares two dumps, with blank lines
dropped and driver paths in `intj_dlopen("...")` normalized.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
from pathlib import Path
from typing import Any

_test = "session"
_counts: dict[str, int] = {}


def pytest_configure(config: Any) -> None:
    out = os.environ.get("INTJ_RENDER_DUMP")
    if not out:
        return
    from intj.render import context, module

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)

    class Dumping(dict):
        def get(self, key: Any, default: Any = None) -> Any:
            stem = f"{_test}__{key.module_name}"
            n = _counts.get(stem, 0)
            _counts[stem] = n + 1
            (root / f"{stem}__{n}.c").write_text(context.render(key))
            return super().get(key, default)

    module._LOADED = Dumping(module._LOADED)


def pytest_runtest_setup(item: Any) -> None:
    global _test
    _test = re.sub(r"[^A-Za-z0-9_.-]+", "_", item.nodeid)


# A module dlopens its driver by absolute path: the launcher base's digest
# directory, or a pytest tmp dir. Neither says anything about the render.
_DLOPEN = re.compile(r'intj_dlopen\("[^"]*"\)')


def _lines(path: Path) -> list[str]:
    return [
        _DLOPEN.sub('intj_dlopen("<path>")', line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _verdict(old: Path, new: Path) -> str:
    a, b = _lines(old), _lines(new)
    if a == b:
        return "same"
    ops = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    if all(tag in ("equal", "delete") for tag, *_ in ops):
        return "deletions-only"
    return "changed"


def main(old_dir: str, new_dir: str) -> int:
    old, new = Path(old_dir), Path(new_dir)
    old_names = {p.name for p in old.iterdir()}
    new_names = {p.name for p in new.iterdir()}
    counts: dict[str, int] = {}
    for name in sorted(old_names | new_names):
        if name not in new_names:
            verdict = "only-old"
        elif name not in old_names:
            verdict = "only-new"
        else:
            verdict = _verdict(old / name, new / name)
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict != "same":
            print(verdict, name)
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if counts.get("changed") or counts.get("only-new") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
