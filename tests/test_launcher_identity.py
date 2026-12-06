# pyright: standard
"""Kernels compiled as Triton compiles them: hints, callees codegen selects and
defaults, through intj's view of the kernel.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import pytest
import torch
import triton

from intj import make_launcher
from test_launcher import (
    _gpu_controls,
    _module_from_source,
    axpy,
    axpy_optional,
    axpy_tensor,
    launch,
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)


#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


_HINTED_STORE = """
import typing
from typing import Optional, Union
import torch
import triton
import triton.language as tl

@triton.jit
def scale(v: tl.tensor | None, n):
    return v * n


@triton.jit
def hinted_store(o: {o}, x: {x}, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(o + i, scale(tl.load(x + i), n))
"""


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_hints_triton_accepts_compile_and_launch_as_written(tmp_path, future):
    """`| None` and a quoted typing form compile and launch, as in Triton.

    The hinted helper `scale` compiles as written.
    """
    source = future + _HINTED_STORE.format(
        o="torch.Tensor | None", x="'typing.Union[None, tl.tensor]'"
    )
    module = _module_from_source(tmp_path / "hinted_store.py", source)
    kernel = module.hinted_store
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch = make_launcher(kernel)
    launch(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)
    assert launch.__self__._compile_state.jit_func is kernel


_IDENTITY_STORE = """
import triton
import triton.language as tl

@triton.jit
def increment(x):
    return x + 1

@triton.constexpr_function
def pick(fn):
    return 1 if fn is increment else 2

@triton.jit
def identity_store(o):
    tl.store(o, pick(increment))
"""


@pytest.mark.parametrize("first", ["triton", "intj"])
def test_a_constexpr_function_sees_the_jit_function_itself(
    tmp_path, monkeypatch, first
):
    """A JIT function passed as a value is the user's object, as in Triton: each
    stores 1, in either order on one cache.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _module_from_source(tmp_path / "identity_store.py", _IDENTITY_STORE)
    kernel = module.identity_store
    theirs = torch.zeros(1, dtype=torch.int32, device="cuda")
    ours = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch = make_launcher(kernel, return_compiled=True)
    compiled = {}

    def native():
        compiled["triton"] = kernel[(1,)](theirs)

    def intj_():
        compiled["intj"] = launch(*_gpu_controls(), ours)

    for run in (native, intj_) if first == "triton" else (intj_, native):
        run()
    torch.cuda.synchronize()
    assert (theirs.item(), ours.item()) == (1, 1)


_QUALIFIED_STORE = """
import types
from typing import Optional
import triton
import triton.language as tl

@triton.jit
def _scale(v: tl.tensor | None, n{default}):
    return v * n

cfg = types.ModuleType("cfg")
cfg.scale = _scale

@triton.jit
def qualified_store(o, x, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(o + i, cfg.scale(tl.load(x + i){n}))
"""


@pytest.mark.parametrize("default", [False, True], ids=["no-default", "default"])
def test_a_module_qualified_helper_compiles_and_launches(tmp_path, default):
    """`cfg.scale(...)`, with and without a default, as in Triton."""
    source = _QUALIFIED_STORE.format(
        default="=3" if default else "", n="" if default else ", n"
    )
    module = _module_from_source(tmp_path / "qualified_store.py", source)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch = make_launcher(module.qualified_store)
    launch(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)
    assert launch.__self__._compile_state.jit_func is module.qualified_store


_GETATTR_DEFAULTS = """
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "7"))

@triton.jit
def literal_default(v, n: tl.constexpr = 7):
    return v + n

@triton.jit
def dot_default(v, n: tl.constexpr = cfg.G):
    return v + n

@triton.jit
def builtin_default(v, n: tl.constexpr = getattr(cfg, "G")):
    return v + n

@triton.jit
def literal_store(out, OVERRIDE: tl.constexpr):
    tl.store(out, literal_default(3, 13) if OVERRIDE else literal_default(3))

@triton.jit
def dot_store(out, OVERRIDE: tl.constexpr):
    tl.store(out, dot_default(3, 13) if OVERRIDE else dot_default(3))

@triton.jit
def builtin_store(out, OVERRIDE: tl.constexpr):
    tl.store(out, builtin_default(3, 13) if OVERRIDE else builtin_default(3))
"""


@pytest.mark.parametrize("override", [False, True], ids=["default", "override"])
@pytest.mark.parametrize("form", ["literal", "dot", "builtin"])
def test_a_default_reads_globals_as_triton_lets_it(
    tmp_path, monkeypatch, form, override
):
    """`n=7`, `n=cfg.G` and `n=getattr(cfg, "G")`: Triton compiles each, and so does intj.

    A default is bound when its `def` runs; Triton lets any global into it.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("INTJ_TEST_G", raising=False)  # cfg.G = 7
    module = _module_from_source(tmp_path / "getattr_defaults.py", _GETATTR_DEFAULTS)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    make_launcher(getattr(module, f"{form}_store"))(*_gpu_controls(), out, override)
    torch.cuda.synchronize()
    assert out.item() == (16 if override else 10)


_LATE_OPTIONAL = """
import types
import typing
import triton
import triton.language as tl

@triton.jit
def helper(v: typing.Optional[tl.tensor]):
    return v + 7

cfg = types.ModuleType("cfg")
cfg.helper = helper

@triton.jit
def late_optional_store(out):
    tl.store(out, getattr(cfg, "helper")(3))
"""


def _causes(error):
    causes = []
    while error is not None:  # Triton's CompilationError chains the cause
        causes.append(str(error))
        error = error.__cause__ or error.__context__
    return causes


def test_a_late_callee_meets_triton_s_own_check(tmp_path, monkeypatch):
    """A helper only codegen selects: check()'s walk never reaches it.

    Its first compile fails as native Triton's does, cold. Triton's failed walk
    leaves a placeholder hash on the helper, which later compiles accept, in
    intj as in Triton.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _module_from_source(tmp_path / "late_optional.py", _LATE_OPTIONAL)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(Exception) as failure:
        make_launcher(module.late_optional_store)(*_gpu_controls(), out)
    causes = _causes(failure.value)
    assert any("Optional" in cause for cause in causes), causes
    torch.cuda.synchronize()
    assert out.item() == 0
    native = _module_from_source(tmp_path / "late_native.py", _LATE_OPTIONAL)
    with pytest.raises(Exception) as cold:  # native Triton, on fresh objects
        native.late_optional_store[(1,)](out)
    assert any("Optional" in cause for cause in _causes(cold.value))


_GLUON_SCALED = """
from typing import Optional
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def gluon_scale(v: torch.Tensor | None, s):
    return v * s

@gluon.jit
def gluon_scaled_copy(x, o, n, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WARP], [4], [0])
    )
    gl.store(o + off, gluon_scale(gl.load(x + off, mask=off < n, other=0), 2.0), mask=off < n)
"""


def test_a_gluon_kernel_compiles_a_hinted_helper(tmp_path):
    """A Gluon helper hinted `torch.Tensor | None` compiles as written."""
    module = _module_from_source(tmp_path / "gluon_scaled.py", _GLUON_SCALED)
    target = triton.runtime.driver.active.get_current_target()
    assert target is not None
    n, block = 257, 256
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch(
        make_launcher(module.gluon_scaled_copy),
        (triton.cdiv(n, block),),
        x,
        o,
        n,
        block,
        target.warp_size,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(o, x * 2.0)


@pytest.mark.parametrize("kernel", [axpy_tensor, axpy_optional])
def test_tensor_hints_are_ignored_at_launch(kernel):
    """A tensor-hinted parameter keys and launches as an unhinted one, ints too."""
    hinted, plain = make_launcher(kernel), make_launcher(axpy)
    x = torch.randn(64, device="cuda")
    y = torch.nn.Parameter(torch.randn(64, device="cuda"))
    o = torch.empty(64, device="cuda")
    hinted(0, 0, 1, x, y, o, 64, 2.0, True, None, 64)
    torch.testing.assert_close(o, 2.0 * x + y.detach())
    device = torch.cuda.current_device()
    for args in (
        (x, y, o, 64, 2.0, True, None, 64),
        (x, 16, o, 64, 2.0, False, None, 64),
    ):
        assert hinted.__self__.spec_key(device, *args) == plain.__self__.spec_key(
            device, *args
        )
