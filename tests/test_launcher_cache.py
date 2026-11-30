# pyright: standard
"""Which Triton disk-cache group a compile may use: native identity only for inputs
Triton's key covers, groups published as one generation, and native groups used
only for the binary of the IR intj prepared.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import base64
import json
import pathlib

import pytest
import torch

from intj import make_launcher
from test_launcher import _gpu_controls
from test_launcher_identity import (
    _CONSTEXPR_CALLEE,
    _one_cache_then_cold,
    _same_file_modules,
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


def _interleaved(first, second):
    """Runs `first`; its first `.source` write runs `second` in full.

    A shared group then holds `second`'s frontend IR beside `first`'s binary, as
    two processes writing one Triton cache key can leave it.
    """
    from triton.runtime.cache import FileCacheManager

    real_put = FileCacheManager.put
    armed = [True]

    def put(self, data, filename, binary=True):
        path = real_put(self, data, filename, binary=binary)
        if armed[0] and filename.endswith(".source"):
            armed[0] = False
            second()
        return path

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FileCacheManager, "put", put)
        first()
    assert not armed[0]


def _value(launch_kernel, *args):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch_kernel(*_gpu_controls(), out, *args)
    torch.cuda.synchronize()
    return out.item()


_CAPTURED = """
import types
import triton
import triton.language as tl

def make_helper():
    @triton.jit
    def helper(v):
        return v + 1
    return helper

first = make_helper()
other = first

def make_root(a, b):
    @triton.jit
    def closure_store(out):
        tl.store(out, 7 if a is b else 19)
    return closure_store

closure_same = make_root(first, first)
closure_distinct = make_root(first, make_helper())

cfg = types.ModuleType("cfg")
cfg.A = cfg.B = first

@triton.jit
def global_store(out):
    tl.store(out, 7 if first is other else 19)

@triton.jit
def attribute_store(out):
    tl.store(out, 7 if cfg.A is cfg.B else 19)
"""


def _captured(tmp_path, origin):
    """The same root source twice, comparing one helper with itself (7) or two
    same-source helpers (19), the helpers captured as `origin` holds them."""
    modules = _same_file_modules(tmp_path, _CAPTURED)
    if origin == "closure":
        return [modules[0].closure_same, modules[0].closure_distinct]
    if origin == "global":
        setattr(modules[1], "other", modules[1].make_helper())
        return [modules[0].global_store, modules[1].global_store]
    modules[1].cfg.B = modules[1].make_helper()
    return [modules[0].attribute_store, modules[1].attribute_store]


@pytest.mark.parametrize("origin", ["closure", "global", "attribute"])
def test_jit_data_from_any_origin_leaves_triton_s_identity(
    tmp_path, monkeypatch, origin
):
    """`a is b` on helpers a closure, a global or a module attribute holds: one
    binary each, in either order on one cache, as a cold cache builds."""
    kernels = _captured(tmp_path, origin)
    launches = [
        lambda *a, k=k: make_launcher(k, return_compiled=True)(*a) for k in kernels
    ]
    for first in (0, 1):
        _one_cache_then_cold(
            tmp_path / str(first), monkeypatch, launches, [7, 19], first
        )


@pytest.mark.parametrize("reader", [0, 1])
@pytest.mark.parametrize("origin", ["closure", "global", "attribute"])
def test_two_intj_writers_never_mix_one_group(tmp_path, monkeypatch, origin, reader):
    """Writer A stores its frontend IR; writer B (the other input) compiles in full;
    A finishes. A third compile of `reader`'s input stores its own value."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernels = _captured(tmp_path, origin)
    expected = (7, 19)
    a, b = (1 - reader, reader)
    _interleaved(
        lambda: _value(make_launcher(kernels[a])),
        lambda: _value(make_launcher(kernels[b])),
    )
    assert _value(make_launcher(kernels[reader])) == expected[reader]


_SCALAR = """
import triton
import triton.language as tl

@triton.jit
def scalar_store(out, V: tl.constexpr):
    tl.store(out, 7 if V == 7 else 19)
"""


def test_an_integer_and_its_text_are_two_inputs(tmp_path, monkeypatch):
    """`V = 7` and `V = "7"` print alike in Triton's key: two binaries, either order."""
    (module,) = _same_file_modules(tmp_path, _SCALAR, count=1)
    launches = [
        lambda *a, v=v: make_launcher(module.scalar_store, return_compiled=True)(*a, v)
        for v in (7, "7")
    ]
    for first in (0, 1):
        _one_cache_then_cold(
            tmp_path / str(first), monkeypatch, launches, [7, 19], first
        )


@pytest.mark.parametrize("reader", [0, 1])
def test_intj_writers_of_an_integer_and_its_text_never_mix(
    tmp_path, monkeypatch, reader
):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _SCALAR, count=1)
    values, expected = (7, "7"), (7, 19)
    a, b = (1 - reader, reader)
    _interleaved(
        lambda: _value(make_launcher(module.scalar_store), values[a]),
        lambda: _value(make_launcher(module.scalar_store), values[b]),
    )
    assert (
        _value(make_launcher(module.scalar_store), values[reader]) == expected[reader]
    )


@pytest.mark.parametrize("native", [False, True], ids=["classified", "forced-native"])
def test_a_group_two_native_writers_mixed_is_not_used(tmp_path, monkeypatch, native):
    """Native Triton writes `V = 7` and `V = "7"` under one key, interleaved: the
    group holds the string's frontend IR beside the integer's binary. intj,
    reading for the string, stores 19, even when forced onto Triton's identity
    with a matching source record."""
    from intj import kernel_view

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _SCALAR, count=1)
    kernel = module.scalar_store
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _interleaved(lambda: kernel[(1,)](out, 7), lambda: kernel[(1,)](out, "7"))
    if native:
        monkeypatch.setattr(
            kernel_view, "_classify", lambda src, codegen: (False, [], [])
        )
    assert _value(make_launcher(kernel), "7") == 19
    assert _value(make_launcher(kernel), 7) == 7


def _group(compiled):
    """The native group a compile returned, as Triton's file cache stores it."""
    from triton import knobs

    name = base64.b32encode(bytes.fromhex(compiled.hash)).decode().rstrip("=")
    record = pathlib.Path(knobs.cache.dir) / name / f"__grp__{compiled.name}.json"
    return json.loads(record.read_text())["child_paths"]


def _passed(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _CONSTEXPR_CALLEE, count=1)
    launch = lambda: make_launcher(module.passed_store, return_compiled=True)  # noqa: E731
    return module, launch


def _native_hash(module):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = module.passed_store[(1,)](out, module.inlined)
    torch.cuda.synchronize()
    assert out.item() == 15
    return compiled.hash


def test_intj_publishes_one_generation_with_its_proof(tmp_path, monkeypatch):
    """intj's native group: every file in one private directory, with a proof,
    which native Triton reads as its own."""
    module, launch = _passed(tmp_path, monkeypatch)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = launch()(*_gpu_controls(), out, module.inlined)
    paths = _group(compiled)
    assert len({pathlib.Path(p).parent for p in paths.values()}) == 1
    assert any(name.endswith(".intj") for name in paths)
    assert _native_hash(module) == compiled.hash


@pytest.mark.parametrize("tampered", ["proof", "binary"])
def test_a_proof_that_disagrees_with_its_files_is_not_used(
    tmp_path, monkeypatch, tampered
):
    """A native group whose proof does not match its own files: intj compiles the
    IR it prepared under its own identity."""
    module, launch = _passed(tmp_path, monkeypatch)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = launch()(*_gpu_controls(), out, module.inlined)
    paths = _group(compiled)
    if tampered == "proof":
        path = pathlib.Path(next(p for n, p in paths.items() if n.endswith(".intj")))
        proof = json.loads(path.read_text())
        proof["binary"] = "0" * 64
        path.write_text(json.dumps(proof))
    else:
        from triton.compiler import make_backend

        from intj.backend import current_target

        binary = f".{getattr(make_backend(current_target()), 'binary_ext')}"
        path = pathlib.Path(next(p for n, p in paths.items() if n.endswith(binary)))
        path.write_bytes(path.read_bytes() + b"\0")
    again = launch()(*_gpu_controls(), out, module.inlined)
    torch.cuda.synchronize()
    assert out.item() == 15
    assert again.hash != compiled.hash


def test_an_interrupted_publication_leaves_native_triton_its_own(tmp_path, monkeypatch):
    """The group record never written: native Triton compiles for itself, and intj
    then reuses that binary under Triton's hash once its own compile agrees."""
    from intj import triton_cache

    module, launch = _passed(tmp_path, monkeypatch)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")

    def interrupted(*args, **kwargs):
        raise OSError("interrupted")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton_cache, "_put_group", interrupted)
        first = launch()(*_gpu_controls(), out, module.inlined)
    native = _native_hash(module)
    assert first.hash != native
    assert launch()(*_gpu_controls(), out, module.inlined).hash == native
