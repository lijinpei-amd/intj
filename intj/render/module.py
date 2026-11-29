"""Builds a kernel's RenderKey and loads its rendered module.

Owns the process module cache and ABI checks. The launcher supplies its C stub
and keeps Python compile state in its own instance.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import sysconfig
import threading
import types
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import _imports
from .. import backend as backends
from ..compile_options import refuse_unknown_options, resolve
from ..errors import UnsupportedKernel
from ..python_intf import cpython_abi
from ..scalar_types import dtype_index_table, is_pointer, live_dtypes, triton_name
from .build import (
    compiler_identity,
    digest_flags,
    load,
    runtime_headers,
)
from .context import ENTRY_TEMPLATE
from .key import Param, RenderKey

if TYPE_CHECKING:
    from ..plan import BuildPlan


def _build_module(b: BuildPlan, stub: types.ModuleType) -> types.ModuleType:  # pyright: ignore[reportUnusedFunction]  # consumed by launcher
    """Returns the loaded module for this kernel and configuration.

    Selects the backend and its target (`no_gpu`'s is `HOST`, with none), and
    loads, building if needed, the module for its `RenderKey`.
    `stub` supplies the exact C launcher type the module must accept.

    Raises:
        UnsupportedKernel: The target's backend is not registered, a
            compile option name is unknown to it, or a build finds
            torch.utils.cpp_extension cannot give it torch's headers.
    """
    options = dict(b.compile_options)
    knob_values = b.knob_values
    backend, target = backends.select(b.option.no_gpu)
    canonical_options = None
    if target is not None:
        assert knob_values is not None, "GPU builds read knobs at the first call"
        canonical_options = resolve(target, b.jit_func, options, {}, knob_values)
        # the names only: each value is canonicalized on its own miss
        refuse_unknown_options(
            canonical_options,
            [n for n in b.dynamic if not n.startswith("knobs.")]
            + list(b.baked_options),
        )
    layout = b.layout
    params = layout.params
    # the kernel's own name, unless python allows something C does not
    module_name = b.jit_func.__name__
    if not (module_name.isidentifier() and module_name.isascii()):
        module_name = "kernel"
    # The rendered source is a pure function of the template, the runtime header,
    # intj's Python and the fields it reads, so hash those rather than the render
    # itself.
    key = RenderKey(
        module_name=module_name,
        kernel_repr=get_full_name(b.jit_func),
        params=params,
        nwords=layout.nwords,
        device_offset=layout.device_offset,
        verify_annotation=b.option.verify_annotation,
        max_slots=sum(p.annotation.kind == "argument" for p in params),
        # Where the backend specializes on it, the pointer-range bit is always in
        # the key, even when the knob that emits it is off: a key that cannot tell
        # a > 2 GiB buffer apart would launch a tt.pointer_range=32 binary on it
        # after the knob is flipped back on.
        spec_pointer_range=int(backend.pointer_range),
        driver_path=backend.library_path(stub),
        launch_symbol=backend.launch_symbol,
        error_symbol=backend.error_symbol,
        error_style=backend.error_style,
        # `compiler` and `build_flags` are filled in from `digest_flags` below
        torch_version=_torch_version(),
        cxx_abi=_cxx_abi(),
        python_version=cpython_abi.python_version(),
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        cpython_static_compile_header=_verified_cpython_header(),
        pointer_types=_pointer_types(params),
        grid_arg_num=b.grid.dims,
        grid_py_mode=b.grid.mode == "py",
        grid_cpp=b.grid.code.steps if b.grid.code else None,
        grid_extra=b.grid.code.extras if b.grid.code else (),
        return_compiled=b.option.return_compiled,
        ndebug=b.option.ndebug,
        dynamic=layout.dynamic,
        template=ENTRY_TEMPLATE.read_bytes().hex(),
        runtime_header=runtime_headers().hex(),
        cache_key=b.jit_func.cache_key + (":gluon" if b.jit_func.is_gluon() else ""),
        target=(target.backend, target.arch, target.warp_size)
        if target is not None
        else ("host-only",),
        options=canonical_options.hash()
        if canonical_options is not None
        else "host-defaults",
        triton=_triton_identity(),
        compiler=(),
        build_flags=(),
        ext_suffix=sysconfig.get_config_var("EXT_SUFFIX"),
        intj_sources=intj_sources(),
        global_values=b.global_values,
    )

    flags = digest_flags(key)
    key = dataclasses.replace(
        key,
        compiler=compiler_identity(flags["language"]),
        build_flags=tuple(flags["ccflags"]),
    )
    # Without the lock two threads both compile and load, and the loser's
    # module is silently dropped. Publish only after initialization succeeds.
    with _LOAD_LOCK:
        module = _LOADED.get(key)
        if module is None:
            module = load(key, b.jit_func.__module__)
            if module._header_size() != stub._header_size():
                raise ImportError(
                    f"intj: {module.__file__} disagrees with _intj_launcher_base on the launcher "
                    "header; it was built by another intj -- delete it to rebuild"
                )
            module._set_launcher_type(stub.Launcher)
            module._set_torch_abi(dtype_index_table())
            _LOADED[key] = module
        return module


#: intj's own package directory, whose Python sources `intj_sources` hashes
PACKAGE = Path(__file__).parent.parent


@functools.lru_cache(maxsize=1)
def intj_sources() -> str:
    """Returns `sources_digest(PACKAGE)`, computed once per process."""
    return sources_digest(PACKAGE)


def sources_digest(root: Path) -> str:
    """Returns a hash of every Python source under `root`, by path and content.

    The key hashes the template and the headers by content, but the Python that
    turns a key into C -- `render/context.py`, `specialization.py`,
    `scalar_types.py` and what they import -- would otherwise be covered by
    intj's version alone, so a fixed renderer would keep loading the module
    its broken predecessor built.  All of intj, rather than a list of the
    files that render: a list goes stale the day a render helper moves.
    """
    digest = hashlib.sha256()
    # os.walk, not rglob: `Path.relative_to` alone costs ~1 ms over intj's files
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if d != "__pycache__")
        prefix = os.path.relpath(directory, root)
        for name in sorted(f for f in files if f.endswith(".py")):
            with open(os.path.join(directory, name), "rb") as source:
                content = source.read()
            for part in (f"{prefix}/{name}".encode(), content):
                digest.update(len(part).to_bytes(8, "little"))
                digest.update(part)
    return digest.hexdigest()


def _cxx_abi() -> int:
    """Returns torch's `_GLIBCXX_USE_CXX11_ABI`.

    A mismatch here links, then misbehaves at runtime.
    """
    _imports.ensure_torch_imported()
    return int(_imports.torch._C._GLIBCXX_USE_CXX11_ABI)


def _torch_version() -> str:
    _imports.ensure_torch_imported()
    return str(_imports.torch.__version__)


def _pointer_types(params: Sequence[Param]) -> tuple[tuple[str, int], ...]:
    """Resolves explicit pointer names to the live torch dtype codes `dtype_index_table` maps."""
    _imports.ensure_triton_imported()
    wanted = {
        ty[1:]
        for p in params
        for ty in p.annotation.types or ()
        if ty is not None and is_pointer(ty)
    }
    if not wanted:
        return ()
    return tuple(
        sorted(
            ("*" + canonical, code)
            for code, dtype in live_dtypes().items()
            if (canonical := triton_name(dtype)) in wanted
        )
    )


@functools.lru_cache(maxsize=1)
def _triton_identity() -> tuple[Any, ...]:
    _imports.ensure_triton_imported()
    libtriton = Path(_imports.triton.__file__).parent / "_C" / "libtriton.so"
    stat = libtriton.stat()
    return (_imports.triton.__version__, stat.st_size, stat.st_mtime)


def get_full_name(fn: Any) -> str:
    """Returns `fn`'s `<module>.<qualname>`."""
    return f"{fn.__module__}.{fn.__qualname__}"


def _verified_cpython_header() -> str:
    header = cpython_abi.header_for()
    if header is None:
        raise UnsupportedKernel(
            f"intj: no verified CPython layer for python {'%d.%d.%d' % cpython_abi.python_version()} "
            f"(have {', '.join('%d.%d' % v for v in cpython_abi.supported_versions())}); "
            "run `python -m intj.tools.check` on it and add it to intj/python_intf/cpython_abi.py"
        )
    return header


_LOADED: dict[RenderKey, types.ModuleType] = {}
_LOAD_LOCK = threading.Lock()
