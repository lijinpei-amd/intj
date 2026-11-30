# pyright: standard
"""Differential tests: every launch is compared against triton's own launcher.

This file holds the kernels and helpers the `test_launcher_*.py` files share, and
the tests that define a kernel inside themselves. Kernels stay here, as their
qualified names (`test_launcher.<kernel>`) are in the modules intj renders.

Run with `pytest tests` on a machine with an AMD GPU, torch and triton.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import subprocess
import sys
import sysconfig

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

import intj
import intj.backend
from intj import compiler, make_launcher
from intj import NEVER, RUNTIME, Arg
from intj.annotation import CanonicalAnnotation
from intj.launcher import module_of
from knob_helpers import triton_specialization
from intj.render import module as render_module
from intj.render.key import RenderKey


def _tested_intj_env():
    # A subprocess must import the intj under test: the checkout, or the
    # installed wheel when ci/ runs the suite against one.
    return {**os.environ, "PYTHONPATH": str(pathlib.Path(intj.__file__).parents[1])}


def test_subprocesses_import_the_tested_intj(tmp_path):
    script = tmp_path / "which_intj.py"
    script.write_text("import intj\nprint(intj.__file__)\n")
    run = subprocess.run(
        [sys.executable, str(script)],
        cwd=pathlib.Path(__file__).parents[1],
        env=_tested_intj_env(),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == intj.__file__


@pytest.mark.parametrize("sweep", [False, True])
def test_benchmark_matrix_runs_without_gpu(sweep):
    run = subprocess.run(
        [
            sys.executable,
            "benchmarks/bench_launch.py",
            "--no-gpu",
            *(["--sweep"] if sweep else []),
            "--iters",
            "20",
            "--batches",
            "3",
        ],
        cwd=pathlib.Path(__file__).parents[1],
        env=_tested_intj_env(),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    if sweep:
        assert "mode=sweep; host-only" in run.stdout
        rows = [line.split() for line in run.stdout.splitlines()[2:]]
        assert [(int(count), kind) for count, kind, _ in rows] == [
            (count, kind) for count in (4, 16, 32) for kind in ("int", "tensor")
        ]
        assert all(float(ns) > 0 for _, _, ns in rows)
        return
    for label in ("auto map", "reduced key", "verify off", "verify on", "baked"):
        assert label in run.stdout


def test_readme_benchmark_matrix_runs():
    run = subprocess.run(
        [
            sys.executable,
            "benchmarks/bench_launch.py",
            "--readme",
            "--iters",
            "2",
            "--batches",
            "1",
        ],
        cwd=pathlib.Path(__file__).parents[1],
        env=_tested_intj_env(),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    for label in ("grid=(1,)", "grid=(0,)", "decode ns", "build s"):
        assert label in run.stdout


@triton.jit
def axpy(x, y, o, n, a, flag, bias, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    v = tl.load(x + off, mask=mask) * a
    if flag:
        v += tl.load(y + off, mask=mask)
    if bias is not None:
        v += bias
    tl.store(o + off, v, mask=mask)


@triton.jit
def axpy_tensor(
    x: torch.Tensor,
    y: tl.tensor,  # pyright: ignore[reportInvalidTypeForm]  # triton's tensor class
    o: torch.Tensor,
    n,
    a,
    flag,
    bias,
    BLOCK: tl.constexpr,
):
    """`axpy` with its pointers annotated as tensors, which Triton ignores."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    v = tl.load(x + off, mask=mask) * a
    if flag:
        v += tl.load(y + off, mask=mask)
    if bias is not None:
        v += bias
    tl.store(o + off, v, mask=mask)


@triton.jit
def axpy_optional(
    x: torch.Tensor,
    y: torch.Tensor | None,
    o: tl.tensor | None,  # pyright: ignore[reportInvalidTypeForm]  # triton's tensor class
    n,
    a,
    flag,
    bias,
    BLOCK: tl.constexpr,
):
    """`axpy` with `y` and `o` optional tensors, which Triton ignores too."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    v = tl.load(x + off, mask=mask) * a
    if y is not None:
        if flag:
            v += tl.load(y + off, mask=mask)
    if bias is not None:
        v += bias
    if o is not None:
        tl.store(o + off, v, mask=mask)


@triton.jit
def scale(x, o, n, s, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * s, mask=mask)


@gluon.jit
def gluon_copy(x, o, n, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.program_id(0) * BLOCK + gl.arange(
        0,
        BLOCK,
        layout=gl.BlockedLayout([1], [WARP], [4], [0]),  # pyright: ignore[reportArgumentType]  # JIT constexpr is an int
    )
    gl.store(o + off, gl.load(x + off, mask=off < n, other=0), mask=off < n)


def _module_from_source(path, source):
    import importlib.util

    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kernel_from_source(tmp_path, name, signature):
    """Returns an empty `@triton.jit` kernel written to and imported from a file."""
    source = f"import triton\n\n@triton.jit\ndef {name}({signature}):\n    pass\n"
    return getattr(_module_from_source(tmp_path / f"{name}.py", source), name)


@dataclasses.dataclass(frozen=True)
class _OnConstexpr:
    """A table row's `Arg` for a kernel whose `x` is declared `tl.constexpr`.

    The kind now comes only from the signature: a row that annotated a runtime
    `x` with the old `Constexpr` takes its kernel through `_with_constexpr`.
    """

    arg: Arg


def _with_constexpr(jit_func, tmp_path, name="x"):
    """Returns `jit_func` with parameter `name` declared `tl.constexpr`.

    Written to a module named like the kernel's own, under the same function
    name, so its render, and its render-dump file, pair with what the old
    `Constexpr` annotation made of the original.
    """
    import importlib.util
    import inspect

    fn = jit_func.fn
    source, count = re.subn(
        rf"(def {fn.__name__}\([^)]*?\b){name}\b(?!:)",
        rf"\1{name}: tl.constexpr",
        inspect.getsource(fn),
        count=1,
    )
    assert count == 1, f"no plain parameter {name!r} in {fn.__name__}"
    directory = tmp_path / "constexpr"
    directory.mkdir(exist_ok=True)
    path = directory / f"{fn.__module__}.py"
    path.write_text("import triton\nimport triton.language as tl\n\n" + source)
    spec = importlib.util.spec_from_file_location(fn.__module__, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, fn.__name__)


def _unwrap(kernel, annotation, tmp_path):
    """Returns the kernel and `Arg` a table row means."""
    if isinstance(annotation, _OnConstexpr):
        return _with_constexpr(kernel, tmp_path), annotation.arg
    return kernel, annotation


def _launcher_module(launcher):
    return module_of(launcher)


@pytest.fixture
def scalar_kernel(tmp_path):
    return _kernel_from_source(tmp_path, "scalar_kernel", "x")


@pytest.fixture
def power_kernel(tmp_path):
    return _kernel_from_source(tmp_path, "power_kernel", "N: triton.language.constexpr")


@pytest.fixture
def bound_kernel(tmp_path):
    return _kernel_from_source(tmp_path, "bound_kernel", "x, p, n")


@pytest.fixture
def device_kernel(tmp_path):
    return _kernel_from_source(tmp_path, "device_kernel", "x")


@pytest.fixture
def pointer_kernel(tmp_path):
    return _kernel_from_source(tmp_path, "pointer_kernel", "x")


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["x"])
def scale_nospec(x, o, n, s, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * s, mask=mask)


def launch(launcher, grid, *args):
    out = launcher(
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        grid,
        *args,
    )
    assert out is None
    torch.cuda.synchronize()


def triton_ast_source(jit_func, args):
    # what Triton's own jit_func[grid](*args) compiles
    _, _, _, backend, binder = jit_func.device_caches[torch.cuda.current_device()]
    bound, specialization, options = binder(*args)
    _, signature, constexprs, attrs = jit_func._pack_args(
        backend, {}, bound, specialization, options
    )
    return jit_func.ASTSource(jit_func, signature, constexprs, attrs)


def check_same_ast_source(jit_func, source, args):
    ours, theirs = source.ast_source(jit_func), triton_ast_source(jit_func, args)
    # str(attrs) is what the hash reads: order and empty entries count
    assert str(ours.attrs) == str(theirs.attrs), args
    assert ours.hash() == theirs.hash(), args


def check_matches_triton(jit_func, launcher, grid, args, out_index):
    """Run the kernel through triton and through intj, compare the outputs."""
    reference = args[out_index]
    reference.zero_()
    jit_func[grid](*args)
    torch.cuda.synchronize()
    expected = reference.clone()

    reference.zero_()
    launch(launcher, grid, *args)
    torch.testing.assert_close(reference, expected)


def test_bare_decorator_matches_the_call_form():
    """A bare `@make_launcher` (no parens) behaves like `make_launcher(kernel)`."""

    @make_launcher
    @triton.jit
    def deco_scale(x, o, n, s, BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        tl.store(o + off, tl.load(x + off, mask=mask) * s, mask=mask)

    x = torch.arange(8, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    deco_scale(
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        (1,),
        x,
        o,
        8,
        2.0,
        8,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(o, x * 2.0)


@triton.jit
def write_program_ids(o, sy, sz, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.program_id(2) * sz + tl.program_id(1) * sy + off
    tl.store(o + idx, tl.program_id(1) * 10 + tl.program_id(2))


@triton.jit
def matmul(a, b, c, M, N, K, BLOCK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    offs_k = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k in range(0, K, BLOCK):
        va = tl.load(a + offs_m[:, None] * K + (k + offs_k)[None, :])
        vb = tl.load(b + (k + offs_k)[:, None] * N + offs_n[None, :])
        acc += tl.dot(va, vb)
    tl.store(c + offs_m[:, None] * N + offs_n[None, :], acc)


@pytest.mark.parametrize(
    "jit_debug,runtime_debug,explicit_debug,expected",
    [
        (True, False, False, False),
        (False, False, True, True),
        (False, True, False, True),
    ],
)
def test_triton_specialization_preserves_explicit_debug(
    scalar_kernel, monkeypatch, jit_debug, runtime_debug, explicit_debug, expected
):
    from triton import knobs

    monkeypatch.setattr(scalar_kernel, "debug", jit_debug)
    monkeypatch.setattr(knobs.runtime, "debug", runtime_debug)
    device = torch.cuda.current_device()
    cache = scalar_kernel.device_caches[device]
    binder = cache[4]
    captured = {}

    def capture(*args, **kwargs):
        result = binder(*args, **kwargs)
        captured.update(result[2])
        return result

    monkeypatch.setitem(scalar_kernel.device_caches, device, (*cache[:4], capture))
    options = {"debug": explicit_debug}
    assert triton_specialization(scalar_kernel, (7,), options) == [("i32", "")]
    assert captured["debug"] is expected
    assert options == {"debug": explicit_debug}


@pytest.mark.parametrize(
    "jit_debug,runtime_debug,instrumentation,options,expected_debug",
    [
        (True, False, "", {}, True),
        (False, True, "", {}, True),
        (False, False, "fpsan", {}, False),
        (True, False, "", {"debug": False}, False),
        (False, True, "", {"debug": False}, True),
        (False, False, "", {"debug": True}, True),
        (True, False, "", {"debug": None}, False),
        (False, False, "", {"instrumentation_mode": "fpsan"}, False),
    ],
)
def test_annotated_effective_compile_options_and_identity(
    scalar_kernel,
    tmp_path,
    monkeypatch,
    jit_debug,
    runtime_debug,
    instrumentation,
    options,
    expected_debug,
):
    import intj.launcher as launcher
    import triton.compiler
    from triton import knobs

    # a cold cache: the compile miss below reaches Triton's compile
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(scalar_kernel, "debug", False)
    monkeypatch.setattr(knobs.runtime, "debug", False)
    monkeypatch.setattr(knobs.compilation, "instrumentation_mode", "")
    baseline = module_of(make_launcher(scalar_kernel))
    baseline_key = next(
        key for key, module in render_module._LOADED.items() if module is baseline
    )
    monkeypatch.setattr(scalar_kernel, "debug", jit_debug)
    monkeypatch.setattr(knobs.runtime, "debug", runtime_debug)
    monkeypatch.setattr(knobs.compilation, "instrumentation_mode", instrumentation)
    captured = {}

    class CompilationCaptured(Exception):
        pass

    class Captured(Exception):
        pass

    def capture_compile(source, *, target, options):
        captured.update(options)
        raise CompilationCaptured

    def capture_module(key, kernel_module):
        expected_values = {
            "debug": expected_debug,
            "instrumentation_mode": instrumentation,
        }
        fpsan_casts = getattr(knobs.compilation, "fpsan_homomorphic_casts", None)
        if fpsan_casts is not None:
            expected_values["fpsan_homomorphic_casts"] = fpsan_casts
        expected_options = triton.compiler.make_backend(
            intj.backend.current_target()
        ).parse_options(expected_values)
        assert key.options == getattr(expected_options, "hash")()
        assert (key.options != baseline_key.options) == (
            expected_debug or bool(instrumentation)
        )
        return original_load(key, kernel_module)

    original_state = launcher.Launcher._new_compile_state
    original_load = render_module.load
    monkeypatch.setattr(render_module, "_LOADED", {})

    def capture_state(self, b):
        state = original_state(self, b)
        assert isinstance(state, compiler.KernelCompiler)
        with pytest.raises(CompilationCaptured):
            state.compile_miss(b"\x00" * 8, 1, torch.cuda.current_device(), 7)
        assert captured["debug"] is expected_debug
        assert captured["instrumentation_mode"] == instrumentation
        raise Captured

    monkeypatch.setattr(triton.compiler, "compile", capture_compile)
    monkeypatch.setattr(render_module, "load", capture_module)
    monkeypatch.setattr(launcher.Launcher, "_new_compile_state", capture_state)
    with pytest.raises(Captured):
        module_of(
            make_launcher(
                scalar_kernel,
                options=options,
            )
        )


@triton.jit
def python_annotated(
    o,
    n: int,
    w: tl.int64,  # pyright: ignore[reportInvalidTypeForm]  # a triton dtype
    f: float,
    b: bool,
    m,
):
    tl.store(o, (n + w + m).to(tl.float32) + f + b.to(tl.float32))  # pyright: ignore[reportAttributeAccessIssue]


@triton.jit
def parity_untyped(o, x, s, f, B: tl.constexpr):
    tl.store(o + s, tl.load(x) * f + B)


@triton.jit
def parity_typed(
    o,
    x,
    s: tl.int32,  # pyright: ignore[reportInvalidTypeForm]  # a triton dtype
    f: float,
    B: tl.constexpr,
):
    tl.store(o + s, tl.load(x) * f + B)


@triton.jit(do_not_specialize=["x", "s"])
def parity_dns(o, x, s, f, B: tl.constexpr):
    tl.store(o + s, tl.load(x) * f + B)


@triton.jit(do_not_specialize_on_alignment=["x", "s"])
def parity_dnsa(o, x, s, f, B: tl.constexpr):
    tl.store(o + s, tl.load(x) * f + B)


@gluon.jit
def parity_gluon(o, x, s, f, B: gl.constexpr):
    gl.store(o + s, gl.load(x) * f + B)


@triton.jit
def parity_i64(
    o,
    x,
    s: tl.int64,  # pyright: ignore[reportInvalidTypeForm]  # a triton dtype
    f: float,
    B: tl.constexpr,
):
    tl.store(o + s, tl.load(x) * f + B)


@triton.jit
def parity_u8(
    o,
    x,
    s: tl.uint8,  # pyright: ignore[reportInvalidTypeForm]  # a triton dtype
    f: float,
    B: tl.constexpr,
):
    tl.store(o + s, tl.load(x) * f + B)


@triton.jit
def store_one(p):
    tl.store(p, 1)


@triton.jit
def typed_f32(o, x: float):
    tl.store(o, x.to(tl.float64))  # pyright: ignore[reportAttributeAccessIssue]


@triton.jit
def typed_f64(o, x: tl.float64):  # pyright: ignore[reportInvalidTypeForm]
    tl.store(o, x)


@triton.jit
def typed_i32(o, x: int):
    tl.store(o, x.to(tl.float64))  # pyright: ignore[reportAttributeAccessIssue]


@triton.jit
def typed_u64(o, x: tl.uint64):  # pyright: ignore[reportInvalidTypeForm]
    tl.store(o, x.to(tl.float64))


@triton.jit
def typed_i1(o, x: tl.int1):  # pyright: ignore[reportInvalidTypeForm]
    tl.store(o, tl.where(x, 1.0, 2.0).to(tl.float64))


@triton.jit
def untyped_store(o, x):
    tl.store(o, x.to(tl.float64))


@triton.jit
def act_store(o, x, ACT: tl.constexpr):
    if ACT == "neg":
        tl.store(o, -x)
    else:
        tl.store(o, x)


@triton.jit
def cast_store(o, x, DT: tl.constexpr):
    tl.store(o, x.to(DT).to(tl.float32))


@triton.jit
def _twice(v):
    return v * 2


@triton.jit
def _thrice(v):
    return v * 3


@triton.jit
def apply_store(o, x, FN: tl.constexpr):
    tl.store(o, FN(x))


def _gpu_controls():
    return torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, 1


@triton.jit
def act_apply_store(o, x, ACT: tl.constexpr, FN: tl.constexpr):
    v = FN(x)
    if ACT == "neg":
        v = -v
    tl.store(o, v)


@triton.jit
def annotated_store(o, x):
    tl.store(o, x)


@triton.jit
def annotated_null(o, x):
    tl.store(o, x.to(tl.uint64) == 0)


@triton.jit
def annotated_baked(x, BLOCK: tl.constexpr, o, bias):
    tl.store(o, x + BLOCK + bias)


def _make_render_key(**overrides):
    """Returns a valid two-parameter `RenderKey` with `overrides` applied."""
    from intj.annotation import ResolvedParam
    from intj.specialization import call_layout, key_layout

    ordinary = CanonicalAnnotation(
        kind="argument",
        types=None,
        equal_to_one=RUNTIME,
        aligned_16=RUNTIME,
        pointer_range_32=RUNTIME,
        facts=(),
        power_of_two_or_zero=False,
        baked_value=(),
    )
    # what resolve_annotations gives a constexpr: no fact applies
    constexpr = dataclasses.replace(
        ordinary,
        kind="constexpr",
        equal_to_one=NEVER,
        aligned_16=NEVER,
        pointer_range_32=NEVER,
    )
    layout = key_layout(
        call_layout(
            (ResolvedParam("x", 0, ordinary), ResolvedParam("BLOCK", 1, constexpr))
        )
    )
    params, device_offset, nwords = layout.params, layout.device_offset, layout.nwords
    fields = dict(
        module_name="m",
        kernel_repr="a.b",
        params=params,
        nwords=nwords,
        device_offset=device_offset,
        verify_annotation=False,
        max_slots=1,
        spec_pointer_range=1,
        driver_path="/driver.so",
        launch_symbol="launch",
        error_symbol="error",
        error_style="return",
        torch_version="2.14.0+rocm7.2",
        cxx_abi=1,
        python_version=sys.version_info[:3],
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        pointer_types=(),
        template="aa",
        runtime_header="bb",
        cache_key="c",
        target=("hip", "gfx942", 64),
        options="o",
        triton=("3.8.0", 1, 2.0),
        compiler=("gcc", "13"),
        build_flags=(),
        ext_suffix=".so",
        intj_sources="s",
        global_values=(),
    )
    return RenderKey(**{**fields, **overrides})


def test_artifact_layout_and_nested_kernels():
    """The symbol is the kernel's name; the path says which kernel and which build."""

    def make():
        @triton.jit
        def inner(x, o, n, BLOCK: tl.constexpr):
            off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = off < n
            tl.store(o + off, tl.load(x + off, mask=mask) * 2, mask=mask)

        return inner

    nested = make()  # qualname carries `<locals>`, which a C symbol cannot
    launcher = make_launcher(nested)
    module = module_of(launcher)
    path = pathlib.Path(str(module.__file__))
    assert path.name.startswith("inner.")
    assert path.parent.name == nested.__module__
    assert len(path.parent.parent.name) == 64  # the RenderKey digest

    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    launch(launcher, (8,), x, o, 1024, 128)
    torch.testing.assert_close(o, x * 2.0)


@triton.jit
def keyed_store(x, K: tl.constexpr):
    tl.store(x, K)


CONSTEXPR_GLOBAL = tl.constexpr(3)


@triton.jit
def reads_constexpr_global(x, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * CONSTEXPR_GLOBAL, mask=mask)


_BlockedLayout = gl.BlockedLayout  # a class global, like Triton's layout imports


@gluon.jit
def gluon_class_global(o, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.arange(
        0,
        BLOCK,
        layout=_BlockedLayout([1], [WARP], [4], [0]),  # pyright: ignore[reportArgumentType]  # JIT constexpr is an int
    )
    gl.store(o + off, off)


@triton.jit(launch_metadata=lambda *_args: {})
def uses_launch_metadata(x):
    pass


GLOBAL_SCALE = 2.0


@triton.jit
def uses_global(x, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * GLOBAL_SCALE, mask=mask)


@triton.jit
def dyn_axpy(
    o, x, n, ACT: tl.constexpr, DT: tl.constexpr, FN: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    v = FN(tl.load(x + offs, mask=offs < n)).to(DT)
    if ACT == "neg":
        v = -v
    tl.store(o + offs, v, mask=offs < n)


@triton.jit
def warps_store(o, num_warps: tl.constexpr, SCALE: tl.constexpr):
    tl.store(o + tl.arange(0, 64), tl.full([64], num_warps * SCALE, tl.int32))


@triton.jit
def option_axpy(
    o, x, n, num_warps: tl.constexpr, num_stages: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    tl.store(o + offs, tl.load(x + offs, mask=offs < n) * num_stages, mask=offs < n)
