# pyright: standard
"""Starts render capture in a Python subprocess of a test run with `-p render_dump`.

`tests/render_dump.py` puts this directory first on a subprocess's PYTHONPATH
with `INTJ_RENDER_DUMP` and `INTJ_RENDER_DUMP_TEST` set. Nothing is imported
until the subprocess imports `intj.render.module`; then capture starts as in
the parent. The sitecustomize this one shadows (the next on `sys.path`) still
runs, as `sitecustomize`.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "intj.render.module":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        run = loader.exec_module  # pyright: ignore[reportAttributeAccessIssue]  # 3.8 stubs lack it

        def exec_module(module):
            run(module)
            dump_spec = importlib.util.spec_from_file_location(
                "_intj_render_dump", _HERE.parent / "render_dump.py"
            )
            assert dump_spec is not None and dump_spec.loader is not None
            dump = importlib.util.module_from_spec(dump_spec)
            dump_spec.loader.exec_module(dump)  # pyright: ignore[reportAttributeAccessIssue]  # 3.8 stubs lack it
            dump.install(
                Path(os.environ["INTJ_RENDER_DUMP"]),
                os.environ["INTJ_RENDER_DUMP_TEST"],
                child=True,
            )

        loader.exec_module = exec_module  # pyright: ignore[reportAttributeAccessIssue]
        return spec


def _chain():
    """Runs the sitecustomize this one shadows, if any, as `sitecustomize`.

    Found as `import sitecustomize` would find it on `sys.path` without this
    directory: a module or a package (whose relative imports then work).
    """
    path = [entry for entry in sys.path if not entry or Path(entry).resolve() != _HERE]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["sitecustomize"] = module
    spec.loader.exec_module(module)  # pyright: ignore[reportAttributeAccessIssue]  # 3.8 stubs lack it


if os.environ.get("INTJ_RENDER_DUMP") and os.environ.get("INTJ_RENDER_DUMP_TEST"):
    sys.meta_path.insert(0, _Finder())
_chain()
