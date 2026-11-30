# pyright: standard
"""Which Triton disk-cache group a compile may use: JIT data of any origin leaves
Triton's identity, and ordinary kernels keep native Triton's identity, overrides
and cache reuse.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import base64

import pytest
import torch

from intj import make_launcher
from test_launcher import _gpu_controls
from test_launcher import _module_from_source
from test_launcher_identity import _one_cache_then_cold, _same_file_modules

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


_ORDINARY = """
import triton
import triton.language as tl

@triton.constexpr_function
def width(n):
    return n.bit_length()

@triton.constexpr_function
def literal():
    return (123).bit_length()

@triton.jit
def width_store(out, N: tl.constexpr):
    tl.store(out, width(N))

@triton.jit
def literal_store(out):
    tl.store(out, literal())

@triton.jit
def activation_store(out, ACTIVATION: tl.constexpr):
    tl.store(out, 3 if ACTIVATION == "relu" else 5)

@triton.jit
def int_store(out, V: tl.constexpr):
    tl.store(out, V + 1)

@triton.jit
def store(out):
    tl.store(out, 7)
"""


def _ordinary(tmp_path, monkeypatch, cache="cache", where="k.py"):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / cache))
    path = tmp_path / where
    path.parent.mkdir(parents=True, exist_ok=True)
    return _module_from_source(path, _ORDINARY)


def _native(kernel, *args):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = kernel[(1,)](out, *args)
    torch.cuda.synchronize()
    return out.item(), compiled


def _intj(kernel, *args):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = make_launcher(kernel, return_compiled=True)(*_gpu_controls(), out, *args)
    torch.cuda.synchronize()
    return out.item(), compiled


@pytest.mark.parametrize(
    "store,args,expected",
    [("width_store", (33,), 6), ("literal_store", (), 7)],
    ids=["parameter", "literal"],
)
def test_a_pure_constexpr_method_needs_no_promise(
    tmp_path, monkeypatch, store, args, expected
):
    """`n.bit_length()` and `(123).bit_length()` read no module state: `check()`
    admits them by default, and the compile stores what native Triton stores,
    under its hash."""
    module = _ordinary(tmp_path, monkeypatch)
    kernel = getattr(module, store)
    make_launcher(kernel).__self__.check()
    value, compiled = _intj(kernel, *args)
    native_value, native = _native(kernel, *args)
    assert value == native_value == expected
    assert compiled.hash == native.hash


_REBOUND = """
import triton
import triton.language as tl

@triton.constexpr_function
def select_type():
    reader = getattr
    dtype = reader(tl, "int32")
    reader = min
    return dtype

@triton.jit
def rebound_store(out):
    tl.store(out, tl.full((), 7, select_type()))
"""


def test_a_rebound_lookup_alias_needs_no_promise(tmp_path, monkeypatch):
    """`reader = getattr`, `reader(tl, "int32")`, then `reader = min`: each callee
    `reader` can be is `getattr` on Triton's module or an ordinary builtin, so
    `check()` admits it by default. The compile stores what a cold native Triton
    compile stores, under its hash."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "intj"))
    kernel = _module_from_source(tmp_path / "k.py", _REBOUND).rebound_store
    make_launcher(kernel).__self__.check()
    value, compiled = _intj(kernel)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "native"))
    native_value, native = _native(kernel)
    assert value == native_value == 7
    assert compiled.hash == native.hash


@pytest.mark.parametrize("first", ["intj", "native"])
def test_a_plain_string_constexpr_keeps_triton_s_identity(tmp_path, monkeypatch, first):
    """`ACTIVATION="relu"`: one source hash and one binary with native Triton, in
    either order on one cache."""
    module = _ordinary(tmp_path, monkeypatch)
    runs = [
        lambda: _intj(module.activation_store, "relu"),
        lambda: _native(module.activation_store, "relu"),
    ]
    if first == "native":
        runs.reverse()
    (a, ka), (b, kb) = (run() for run in runs)
    assert a == b == 3
    assert ka.hash == kb.hash
    assert ka.src.hash() == kb.src.hash()


def test_native_triton_s_group_at_another_path_is_reused(tmp_path, monkeypatch):
    """Native Triton compiles a kernel at path A; intj compiles the same source at
    path B into the same cache: Triton's key leaves the path out, the recorded IR
    differs only in its locations, and intj reuses A's binary under its hash."""
    a = _ordinary(tmp_path, monkeypatch, where="a/k.py")
    value, native = _native(a.int_store, 6)
    b = _ordinary(tmp_path, monkeypatch, where="b/k.py")
    ours, compiled = _intj(b.int_store, 6)
    assert value == ours == 7
    assert compiled.hash == native.hash
    assert compiled.kernel == native.kernel


def test_a_native_key_override_reaches_intj_s_compile(tmp_path, monkeypatch):
    """A `TRITON_KERNEL_OVERRIDE` file under the kernel's own source hash replaces
    its TTIR in intj's compile as in Triton's: the store writes 19, not 7."""
    module = _ordinary(tmp_path, monkeypatch, cache="seed")
    value, native = _native(module.store)
    assert value == 7
    name = base64.b32encode(bytes.fromhex(native.src.hash())).decode().rstrip("=")
    override = tmp_path / "override" / name
    override.mkdir(parents=True)
    ttir = native.asm["ttir"]
    assert "arith.constant 7 : i32" in ttir
    (override / "store.ttir").write_text(
        ttir.replace("arith.constant 7 : i32", "arith.constant 19 : i32")
    )
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cold"))
    monkeypatch.setenv("TRITON_KERNEL_OVERRIDE", "1")
    monkeypatch.setenv("TRITON_OVERRIDE_DIR", str(tmp_path / "override"))
    assert _intj(module.store)[0] == 19
