# pyright: standard
"""Differential tests: every launch is compared against triton's own launcher.

Run with `pytest tests` on a machine with an AMD GPU, torch and triton.
"""

from __future__ import annotations

import ctypes
import dataclasses
import dis
import functools
import gc
import importlib.util
import inspect
import itertools
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import sysconfig
import types
import warnings
import weakref

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pyright: ignore[reportMissingImports]  # dependency on Python <3.11

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

import intj
import intj.backend
from intj import compile_options, compiler, launcher, make_launcher
from intj import backend as backends
from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg
from intj.annotation import CanonicalAnnotation
from intj.launcher import (
    UnsupportedKernel,
    module_of,
    override_compile,
)
from knob_helpers import (
    ON_HIP,
    POINTER_RANGE,
    live_knob_values,
    needs_hip,
    needs_pointer_range,
    triton_specialization,
)
from intj import specialization
from intj.render import module as render_module
from intj.render.build import build, compiler_identity
from intj.render.key import DynamicSlot, Operand, RenderKey, Step
from intj.scalar_types import NDTYPES, dtype_code, dtype_index_table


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


def test_repeated_key_uses_last_lookup_before_hash(tmp_path):
    # the same kernel name as the fixture, with `x` a tl.constexpr
    device_kernel = _kernel_from_source(
        tmp_path, "device_kernel", "x: triton.language.constexpr"
    )
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        annotations={"x": Arg(type=tl.int32)},
    )
    module = module_of(launch)
    compiled = []

    def compile_key(key, nparams, device, value):
        compiled.append(value)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for value in (7, 7, 9, 9, 7):
        launch(0, 0, 1, value)
    assert compiled == [7, 9]

    source = (
        pathlib.Path(str(module.__file__)).with_name("device_kernel.cpp").read_text()
    )
    call = source[
        source.index("static PyObject *intj_call") : source.index(
            "static PyObject *intj_bound_entry"
        )
    ]
    walk_body = source[
        source.index(
            "static INTJ_ALWAYS_INLINE intj_final *intj_lookup"
        ) : source.index("static int intj_fill")
    ]
    assert "intj_lookup(" in call
    assert "intj_cache_lookup(INTJ_BOUND_CACHE_OF(bound), key)" in walk_body
    assert "intj_hash(key)" not in call and "intj_hash(key)" not in walk_body


def test_retry_and_reentrant_miss(tmp_path):
    device_kernel = _kernel_from_source(
        tmp_path, "device_kernel", "x: triton.language.constexpr"
    )
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        annotations={"x": Arg(type=tl.int32)},
    )
    calls = []

    def compile_reentrant(key, nparams, device, value):
        calls.append(value)
        if len(calls) == 1:
            raise ValueError("compile failed")
        if len(calls) == 2:
            launch(0, 0, 1, value)
        return 0, 1, 0, nparams

    override_compile(launch, compile_reentrant)
    assert launch(0, 0, 0, 7) is None
    assert calls == []
    with pytest.raises(ValueError, match="compile failed"):
        launch(0, 0, 1, 7)
    assert launch(0, 0, 1, 7) is None
    assert launch(0, 0, 1, 7) is None
    assert calls == [7, 7, 7]
    with pytest.raises(TypeError, match="stream"):
        launch(0, -1, 1, 7)


@pytest.mark.parametrize(
    "backend_name,return_compiled",
    [("hip", False), ("hip", True), ("cuda", False), ("cuda", True), ("host", False)],
)
def test_template_backend_branches_compile(
    tmp_path, device_kernel, backend_name, return_compiled
):
    from intj.annotation import resolve_annotations
    from intj.backend import BACKENDS, HOST
    from intj.specialization import call_layout, key_layout

    backend = BACKENDS.get(backend_name, HOST)
    layout = key_layout(
        call_layout(
            resolve_annotations(
                device_kernel,
                {"x": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER})},
            )
        )
    )
    key = _make_render_key(
        params=layout.params,
        nwords=layout.nwords,
        device_offset=layout.device_offset,
        driver_path="/intj-test-no-driver.so",
        launch_symbol=backend.launch_symbol,
        error_symbol=backend.error_symbol,
        error_style=backend.error_style,
        return_compiled=return_compiled,
    )
    binary = tmp_path / "m.so"
    build(binary, key)  # Build both real-driver branches, but load neither driver.
    assert binary.is_file()
    source = binary.with_suffix(".cpp").read_text()
    assert f'intj_dlsym(gpu, "{backend.launch_symbol}")' in source


def test_first_compile_refuses_a_device_that_is_not_current(device_kernel, monkeypatch):
    current = torch.cuda.current_device()
    launch = make_launcher(device_kernel)
    monkeypatch.setattr("intj.backend.current_device", lambda: current + 1)
    with pytest.raises(
        UnsupportedKernel,
        match="make the target device current before the first launch",
    ):
        launch(current, 0, 1, 7)


def test_launchers_are_fastcall_builtins(scalar_kernel):
    launch = make_launcher(scalar_kernel, no_gpu=True)
    assert isinstance(launch, types.BuiltinFunctionType)
    flags = ctypes.pythonapi.PyCFunction_GetFlags
    flags.argtypes = [ctypes.py_object]
    flags.restype = ctypes.c_int
    assert flags(launch) == 0x80  # METH_FASTCALL without METH_KEYWORDS.

    def call():
        return launch(0, 0, 1, 7)

    for _ in range(100):
        assert call() is None
    if sys.version_info[:2] == (3, 12):
        assert "CALL_NO_KW_BUILTIN_FAST" in {
            instruction.opname
            for instruction in dis.get_instructions(call, adaptive=True)  # pyright: ignore[reportCallIssue]  # adaptive= is 3.11+
        }


@pytest.mark.parametrize(
    "public_names,control_names",
    [
        (("self",), ("device", "stream", "grid")),
        (("device",), ("device_", "stream", "grid")),
        (("stream",), ("device", "stream_", "grid")),
        (("grid",), ("device", "stream", "grid_")),
        (("grid", "device", "stream"), ("device_", "stream_", "grid_")),
        (
            ("device", "device_", "stream", "stream_", "grid", "grid_"),
            ("device__", "stream__", "grid__"),
        ),
    ],
)
def test_signature_control_names_avoid_kernel_names(
    tmp_path, public_names, control_names
):
    kernel = _kernel_from_source(tmp_path, "control_names", ", ".join(public_names))
    launch = make_launcher(kernel, no_gpu=True)
    launch.__self__.build()  # the build sets the signature
    signature = inspect.signature(launch)
    assert tuple(signature.parameters) == (*control_names, *public_names)
    assert all(
        p.kind is inspect.Parameter.POSITIONAL_ONLY
        for p in signature.parameters.values()
    )
    assert launch(0, 0, 1, *range(4, 4 + len(public_names))) is None


@pytest.mark.parametrize(
    "signature,annotation,bad,error,constraint",
    [
        (
            "x",
            Arg(type=tl.int8, spec={ONE: NEVER, DIV16: NEVER}),
            True,
            TypeError,
            "type",
        ),
        (
            "x",
            Arg(type=tl.int8, spec={ONE: NEVER, DIV16: NEVER}),
            128,
            OverflowError,
            "range",
        ),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME}), 2, ValueError, "equal_to_one"),
        ("x", Arg(type=tl.int32, spec={DIV16: ASSUME}), 17, ValueError, "aligned_16"),
        (
            "x: triton.language.constexpr",
            Arg(type=tl.int8, power_of_two_or_zero=True),
            3,
            ValueError,
            "power_of_two_or_zero",
        ),
    ],
)
def test_checked_failures_precede_cold_and_hot_lookup(
    tmp_path, monkeypatch, signature, annotation, bad, error, constraint
):
    monkeypatch.setattr("intj.render.module._LOADED", {})
    kernel = _kernel_from_source(tmp_path, "scalar_kernel", signature)
    launch = make_launcher(
        kernel, annotations={"x": annotation}, no_gpu=True, verify_annotation=True
    )
    calls = []

    def record(key, slots, device, value):
        calls.append(key)
        return 0, 1, 0, slots

    override_compile(launch, record)
    good = 16 if constraint == "aligned_16" else 1
    for warm in (False, True):
        if warm:
            launch(0, 0, 1, good)
        with pytest.raises(error, match=f"x.*{constraint}"):
            launch(0, 0, 1, bad)
        assert len(calls) == int(warm)


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize(
    "signature,annotation,constraint",
    [
        (
            "x",
            Arg(type=tl.int8, value=128, spec={ONE: NEVER, DIV16: NEVER}),
            "fit type",
        ),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME}, value=2), "equal_to_one"),
        ("x", Arg(type=tl.int32, spec={DIV16: ASSUME}, value=17), "aligned_16"),
        (
            "x: triton.language.constexpr",
            Arg(type=tl.int8, value=3, power_of_two_or_zero=True),
            "power of two",
        ),
    ],
)
def test_baked_constraints_fail_before_materialization(
    tmp_path, monkeypatch, verify, signature, annotation, constraint
):
    scalar_kernel = _kernel_from_source(tmp_path, "scalar_kernel", signature)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid baked value reached module materialization")

    monkeypatch.setattr(render_module, "_build_module", forbidden)
    with pytest.raises(ValueError, match=f"x.*{constraint}"):
        make_launcher(
            scalar_kernel,
            annotations={"x": annotation},
            no_gpu=True,
            verify_annotation=verify,
        ).__self__.check()


def test_hot_fastcall_creates_no_python_frame(pointer_kernel):
    launch = make_launcher(
        pointer_kernel,
        annotations={
            "x": Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}
            )
        },
        no_gpu=True,
    )
    launch(0, 0, 1, 4096)
    calls = []

    def profile(frame, event, arg):
        if event == "call":
            calls.append(frame.f_code.co_name)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        launch(0, 0, 1, 4096)
    finally:
        sys.setprofile(previous)
    assert calls == []


@pytest.mark.parametrize(
    "value,encoded",
    [
        (0, 0x00),
        (1, 0x01),
        (2, 0x02),
        (2**63, 0x40),
        (-1, 0x81),
        (-2, 0x82),
        (-(2**63), 0xC0),
    ],
)
def test_power_of_two_or_zero_encoding(power_kernel, value, encoded):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=(tl.int64, tl.uint64), power_of_two_or_zero=True)},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    key, slots = launch.__self__.spec_key(0, value)
    assert key == bytes((encoded,)) + bytes(7)
    assert slots == 0


@pytest.mark.parametrize(
    "annotation",
    [
        Arg(power_of_two_or_zero=True),
        Arg(type=(tl.int64, tl.uint64), power_of_two_or_zero=True),
    ],
)
def test_power_of_two_full_signed_domain(power_kernel, annotation):
    launch = make_launcher(
        power_kernel,
        annotations={"N": annotation},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    values = [0] + [sign * 2**exponent for sign in (1, -1) for exponent in range(64)]
    assert len({launch.__self__.spec_key(0, value) for value in values}) == 129
    for bad in (3, -3, True, 1.0, None):
        with pytest.raises(ValueError, match="N"):
            launch.__self__.spec_key(0, bad)


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_typed_constexpr_integer_widths(power_kernel, signed, width):
    dtype = getattr(tl, f"{'int' if signed else 'uint'}{width}")
    low = -(1 << (width - 1)) if signed else 0
    high = (1 << (width - int(signed))) - 1
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=dtype)},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    for value in (low, high):
        key, slots = launch.__self__.spec_key(0, value)
        payload = value.to_bytes(width // 8, "little", signed=signed)
        assert key == payload + bytes(len(key) - len(payload))
        assert slots == 0
        assert launch(0, 0, 1, value) is None
    for value in (low - 1, high + 1, True, 1.0, None):
        with pytest.raises((TypeError, OverflowError), match="N"):
            launch.__self__.spec_key(0, value)
        with pytest.raises((TypeError, OverflowError), match="N"):
            launch(0, 0, 1, value)


@pytest.mark.parametrize("annotation", [None, Arg()])
def test_bare_constexpr_preserves_descriptor_and_binary64(power_kernel, annotation):
    launch = make_launcher(
        power_kernel,
        annotations=None if annotation is None else {"N": annotation},
        no_gpu=True,
    )
    module = module_of(launch)
    values = [
        (None, 138, bytes(8)),
        (False, 139, bytes(8)),
        (True, 139, (1).to_bytes(8, "little")),
        (-(2**63), 140, (-(2**63)).to_bytes(8, "little", signed=True)),
        (2**64 - 1, 141, (2**64 - 1).to_bytes(8, "little")),
        (-0.0, 142, struct.pack("<d", -0.0)),
        (0.0, 142, struct.pack("<d", 0.0)),
        (1.0 + 2**-52, 142, struct.pack("<d", 1.0 + 2**-52)),
    ]
    for value, descriptor, payload in values:
        assert launch.__self__.spec_key(0, value) == (
            payload + bytes((descriptor,)) + bytes(7),
            0,
        )
    assert len(
        {launch.__self__.spec_key(0, value)[0] for value, _, _ in values}
    ) == len(values)


@pytest.mark.parametrize(
    "choices",
    [
        (tl.uint64, tl.int16, tl.uint8, tl.int8),
        (tl.int8, tl.uint8, tl.int16, tl.uint64),
    ],
)
def test_constexpr_type_list_selects_smallest_then_name(power_kernel, choices):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=choices)},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    # i8 wins the equal-width tie; u8 wins over i16 where i8 no longer fits.
    for value, code in [(-1, 144), (127, 144), (128, 146), (256, 148), (2**63, 132)]:
        payload = (value % 2**64).to_bytes(8, "little")
        assert launch.__self__.spec_key(0, value) == (
            payload + bytes((code,)) + bytes(7),
            0,
        )
    for bad in (True, 1.0, None, -32769):
        with pytest.raises(TypeError, match="N.*type"):
            launch.__self__.spec_key(0, bad)


def test_constexpr_type_list_distinguishes_python_kinds(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=(None, tl.int1, tl.int8, tl.float64))},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    for value, code, payload in [
        (None, 136, bytes(8)),
        (False, 135, bytes(8)),
        (0, 144, bytes(8)),
        (0.0, 143, bytes(8)),
    ]:
        assert launch.__self__.spec_key(0, value) == (
            payload + bytes((code,)) + bytes(7),
            0,
        )


def test_constexpr_byte_list_uses_placed_descriptor_and_payload(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=(None, tl.int1, tl.int8, tl.uint8))},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    for value, code, payload in [
        (None, 136, 0),
        (False, 135, 0),
        (-1, 144, 255),
        (128, 146, 128),
    ]:
        assert launch.__self__.spec_key(0, value) == (
            bytes((code, payload)) + bytes(6),
            0,
        )


def test_constexpr_exact_none_stays_public(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=None)},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    assert launch.__self__.spec_key(0, None) == (bytes(8), 0)
    assert launch(0, 0, 1, None) is None
    with pytest.raises(TypeError, match="arguments"):
        launch(0, 0, 1)
    for bad in (0, False):
        with pytest.raises(TypeError, match="N.*type"):
            launch(0, 0, 1, bad)


@pytest.mark.parametrize("value", [None, True, 17, 2**64 - 1, -0.0])
def test_baked_constexpr_removes_public_value_and_key(tmp_path, value):
    bound_kernel = _kernel_from_source(
        tmp_path, "bound_kernel", "x, p: triton.language.constexpr, n"
    )
    launch = make_launcher(
        bound_kernel,
        annotations={"p": Arg(value=value)},
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch(0, 0, 1, 7, 17) is None
    assert launch.__self__.spec_key(0, 7, 17) == (
        bytes((128, 128)) + bytes(6),
        2,
    )
    with pytest.raises(TypeError, match="arguments"):
        launch(0, 0, 1, 7, value, 17)


@pytest.mark.parametrize(
    "annotation,values",
    [
        (Arg(type=tl.int1), (False, True)),
        (Arg(type=tl.float64), (-0.0, 0.0, 1.0, 1.0 + 2**-52)),
    ],
)
def test_typed_constexpr_bool_and_float_bits(power_kernel, annotation, values):
    launch = make_launcher(
        power_kernel,
        annotations={"N": annotation},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    keys = []
    for value in values:
        key, slots = launch.__self__.spec_key(0, value)
        payload = (
            bytes((int(value),)) if type(value) is bool else struct.pack("<d", value)
        )
        assert key == payload + bytes(len(key) - len(payload))
        assert slots == 0
        keys.append(key)
    assert len(set(keys)) == len(keys)
    with pytest.raises(TypeError, match="N.*type"):
        launch.__self__.spec_key(0, 1)


def test_constexpr_binary64_preserves_nonfinite_bits(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=tl.float64)},
        verify_annotation=True,
        no_gpu=True,
    )
    module = module_of(launch)
    for bits in (
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8000000000000,
        0x7FF8000000000001,
    ):
        payload = bits.to_bytes(8, "little")
        (value,) = struct.unpack("<d", payload)
        assert launch.__self__.spec_key(0, value) == (payload + bytes(8), 0)


@pytest.mark.parametrize("name", [name for name in tl.dtype.FP_TYPES if name != "fp64"])
def test_constexpr_rejects_lower_precision_float_types(power_kernel, name):
    with pytest.raises(ValueError, match="unsupported constexpr type"):
        make_launcher(
            power_kernel,
            annotations={"N": Arg(type=tl.dtype(name))},
            no_gpu=True,
        ).__self__.check()


@pytest.mark.parametrize(
    "dtype,bad",
    [
        (tl.int8, (3, -3, 128, -256, True, 1.0, None)),
        (tl.uint8, (3, -1, 256, True, 1.0, None)),
        (tl.int64, (3, 2**63, True)),
        (tl.uint64, (3, -(2**63), True)),
    ],
)
def test_power_of_two_checked_before_cache_lookup(power_kernel, dtype, bad):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=dtype, power_of_two_or_zero=True)},
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch(0, 0, 1, 1) is None  # 3 and True would alias this cached key.
    for value in bad:
        with pytest.raises(ValueError, match="N"):
            launch(0, 0, 1, value)
        with pytest.raises(ValueError, match="N"):
            launch.__self__.spec_key(0, value)


def test_power_of_two_unchecked_can_alias_but_keeps_structural_checks(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=tl.int8, power_of_two_or_zero=True)},
        no_gpu=True,
    )
    module = module_of(launch)
    assert launch.__self__.spec_key(0, 1) == launch.__self__.spec_key(0, 3)
    for value in (3, -3, 128, True, 1.0, None):
        assert launch(0, 0, 1, value) is None
    for bad in (object(), torch.empty(1), 2**64, -(2**63) - 1):
        with pytest.raises((TypeError, OverflowError), match="N"):
            launch.__self__.spec_key(0, bad)


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize(
    "annotation",
    [
        Arg(value=2**64),
        Arg(value=-(2**63) - 1),
        Arg(type=tl.int8, value=128),
        Arg(type=tl.uint8, value=-1),
        Arg(type=tl.int8, value=3, power_of_two_or_zero=True),
        Arg(value=True, power_of_two_or_zero=True),
        Arg(value=2**64, power_of_two_or_zero=True),
    ],
)
def test_baked_constexpr_invalid_at_creation(power_kernel, annotation, verify):
    with pytest.raises((ValueError, OverflowError), match="range|fit|power of two"):
        make_launcher(
            power_kernel,
            annotations={"N": annotation},
            verify_annotation=verify,
            no_gpu=True,
        ).__self__.check()


def test_constexpr_checked_source_has_one_predicted_branch(power_kernel):
    for verify in (True, False):
        module = module_of(
            make_launcher(
                power_kernel,
                annotations={
                    "N": Arg(type=(tl.int8, tl.uint64), power_of_two_or_zero=True)
                },
                verify_annotation=verify,
                no_gpu=True,
            )
        )
        source = (
            pathlib.Path(str(module.__file__)).with_name("power_kernel.cpp").read_text()
        )
        assert source.count("INTJ_UNLIKELY(!valid_0)") == int(verify)
        assert source.count("INTJ_ASSUME(valid_0)") == int(verify)
        assert source.count("intj_decode_constexpr(") == 1


def test_constexpr_callback_receives_original_objects(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Arg(type=(tl.int8, tl.int64, tl.float64))},
        no_gpu=True,
    )
    seen = []

    def capture(key, slots, device, value):
        seen.append(value)
        return 0, 1, 0, slots

    override_compile(launch, capture)
    for value in (int("10000000000"), float("1.0000000000000002"), -0.0):
        assert launch(0, 0, 1, value) is None
        assert seen[-1] is value


@pytest.mark.parametrize(
    "annotation,good,bad",
    [
        (Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}), 7, 2**31),
        (Arg(type=tl.int1), True, 1),
        (Arg(type=tl.float64), 1.25, 1),
        (Arg(type=None), None, 0),
        (Arg(type=(tl.int32, tl.float32), spec={ONE: NEVER, DIV16: NEVER}), 7, None),
    ],
)
def test_checked_ordinary_types(annotation, good, bad, scalar_kernel):
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": annotation},
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch(0, 0, 1, good) is None
    with pytest.raises((TypeError, ValueError, OverflowError), match="x"):
        launch(0, 0, 1, bad)


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_checked_ordinary_integer_widths(scalar_kernel, signed, width):
    dtype = getattr(tl, f"{'int' if signed else 'uint'}{width}")
    low = -(1 << (width - 1)) if signed else 0
    high = (1 << (width - int(signed))) - 1
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(type=dtype, spec={ONE: NEVER, DIV16: NEVER})},
        verify_annotation=True,
        no_gpu=True,
    )
    for value in (low, high):
        assert launch(0, 0, 1, value) is None
        assert launch.__self__.spec_key(0, value)[1] == 1
    for value in (low - 1, high + 1, True, 1.0, None):
        with pytest.raises((TypeError, ValueError, OverflowError), match="x"):
            launch(0, 0, 1, value)


def test_checked_ordinary_reports_type_and_range_separately(scalar_kernel):
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(type=tl.int8, spec={ONE: NEVER, DIV16: NEVER})},
        verify_annotation=True,
        no_gpu=True,
    )
    with pytest.raises(TypeError, match="x.*type"):
        launch(0, 0, 1, True)
    with pytest.raises(OverflowError, match="x.*range"):
        launch(0, 0, 1, 128)


def test_checked_ordinary_allowlist_is_not_coercion(scalar_kernel):
    launch = make_launcher(
        scalar_kernel,
        annotations={
            "x": Arg(
                type=(tl.int8, tl.int64, tl.float64), spec={ONE: NEVER, DIV16: NEVER}
            )
        },
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch(0, 0, 1, 2**31) is None
    for value in (7, 1.25):
        with pytest.raises(TypeError, match="x.*allowlist"):
            launch(0, 0, 1, value)


def test_unchecked_ordinary_keeps_only_structural_checks(scalar_kernel):
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(type=tl.int8, spec={DIV16: ASSUME})},
        no_gpu=True,
    )
    for value in (129, 17, None, True):
        assert launch(0, 0, 1, value) is None
    for value in (object(), 2**64):
        with pytest.raises((TypeError, OverflowError), match="x"):
            launch(0, 0, 1, value)


def test_checked_ordinary_pointer_null_and_dtype(pointer_kernel):
    launch = make_launcher(
        pointer_kernel,
        annotations={
            "x": Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}
            )
        },
        verify_annotation=True,
        no_gpu=True,
    )
    for value in (None, 0, torch.empty(4)):
        assert launch(0, 0, 1, value) is None
        assert launch.__self__.spec_key(0, value)[1] == 1
    for value in (True, 1, -1, 0.0, torch.empty(4, dtype=torch.int32)):
        # -1 is no address at all: OverflowError, as Triton's launcher raises
        with pytest.raises((TypeError, ValueError, OverflowError), match="x"):
            launch(0, 0, 1, value)


def test_checked_ordinary_pointer_allowlist_rejects_missing_torch_dtype(pointer_kernel):
    # Triton has fp8e4b15, but torch has no corresponding dtype. It must not
    # accidentally match the first compact dtype index (uint8).
    launch = make_launcher(
        pointer_kernel,
        annotations={
            "x": Arg(
                type=(tl.pointer_type(tl.float8e4b15), tl.int32),
                spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER},
            )
        },
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch(0, 0, 1, 7) is None
    with pytest.raises(TypeError, match="x.*allowlist"):
        launch(0, 0, 1, torch.empty(1, dtype=torch.uint8))


def test_ordinary_unannotated_none_and_never(scalar_kernel):
    launch = make_launcher(scalar_kernel, no_gpu=True)
    auto = module_of(launch)
    never_launch = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER})},
        no_gpu=True,
    )
    never = module_of(never_launch)
    assert launch.__self__.spec_key(0, None)[1] == 0
    assert launch.__self__.spec_key(0, 0)[1] == 1
    assert len({launch.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 3
    assert len({never_launch.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 1
    tensor = torch.empty(8)
    assert never_launch.__self__.spec_key(0, tensor) == never_launch.__self__.spec_key(
        0, tensor[1:]
    )


def test_ordinary_never_omits_pointer_range(pointer_kernel, monkeypatch):
    # CPU storage is virtual: exercise both sides of the threshold without
    # touching the bytes or requiring a GPU/backend initialization.
    small = torch.empty(2**31 - 1, dtype=torch.uint8)
    large = torch.empty(2**31, dtype=torch.uint8)
    for spec in ({}, {ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}):
        launch = make_launcher(
            pointer_kernel,
            annotations={"x": Arg(spec=spec)},
            no_gpu=True,
        )
        assert launch.__self__.spec_key(0, small) == launch.__self__.spec_key(0, large)
        with monkeypatch.context() as ranged_backend:
            ranged_backend.setattr(backends.HOST, "pointer_range", True)
            ranged_launch = make_launcher(
                pointer_kernel,
                annotations={"x": Arg(spec=spec)},
                no_gpu=True,
            )
            small_key = ranged_launch.__self__.spec_key(0, small)
            large_key = ranged_launch.__self__.spec_key(0, large)
        if not spec:
            assert small_key != large_key
            assert large_key == launch.__self__.spec_key(0, large)
        else:
            assert small_key == large_key == launch.__self__.spec_key(0, small)


def test_ptr_range_annotation_keys_ptr_range_as_triton(pointer_kernel, monkeypatch):
    """`Arg(ptr_range=True)`: a tensor's `ptr_range()` decides its range bit."""
    monkeypatch.setattr(backends.HOST, "pointer_range", True)
    # CPU storage is virtual: neither tensor's bytes are touched
    small = torch.empty(16, dtype=torch.uint8)
    large = torch.empty(2**31, dtype=torch.uint8)

    def key(launch, tensor, ptr_range=None):
        view = tensor[:]  # a fresh object, so the attribute stays on it
        if ptr_range is not None:
            view.ptr_range = ptr_range
        return launch.__self__.spec_key(0, view)

    plain, ranged = (
        make_launcher(
            pointer_kernel,
            annotations={"x": Arg(ptr_range=on)},
            no_gpu=True,
        )
        for on in (False, True)
    )
    for launch in (plain, ranged):
        assert key(launch, small) != key(launch, large)
    # off: the storage size decides, ptr_range() or not
    assert key(plain, large, lambda: 0) == key(plain, large)
    assert key(plain, small, lambda: 2**31) == key(plain, small)
    # on: ptr_range() decides, compared as Python compares
    assert key(ranged, large, lambda: 0) == key(ranged, small)
    assert key(ranged, large, lambda: -1) == key(ranged, small)
    assert key(ranged, small, lambda: 2**31) == key(ranged, large)
    assert key(ranged, small, lambda: 2**100) == key(ranged, large)
    # and its errors are Triton's, raised as they are
    with pytest.raises(ZeroDivisionError):
        key(ranged, small, lambda: 1 // 0)
    with pytest.raises(TypeError, match="not callable"):
        key(ranged, small, 0)
    with pytest.raises(TypeError, match="<="):
        key(ranged, small, lambda: "0")


def test_checked_ordinary_assumed_facts(scalar_kernel, pointer_kernel):
    with pytest.raises(ValueError, match="impossible"):
        make_launcher(
            scalar_kernel,
            annotations={"x": Arg(spec={ONE: ASSUME, DIV16: ASSUME})},
            no_gpu=True,
        ).__self__.check()
    equal = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(type=tl.int32, spec={ONE: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    assert equal.__self__.spec_key(0, 1)[1] == 0
    with pytest.raises(ValueError, match="x.*equal_to_one"):
        equal(0, 0, 1, 2)
    pointer = make_launcher(
        pointer_kernel,
        annotations={
            "x": Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: ASSUME, RANGE32: ASSUME}
            )
        },
        verify_annotation=True,
        no_gpu=True,
    )
    assert pointer.__self__.spec_key(0, torch.empty(8)) == (bytes(8), 1)
    with pytest.raises(ValueError, match="x.*aligned_16"):
        pointer(0, 0, 1, torch.empty(8)[1:])
    # CPU empty storage is virtual; the test never touches these bytes.
    with pytest.raises(ValueError, match="x.*pointer_range_32"):
        pointer(0, 0, 1, torch.empty(2**29, dtype=torch.float32))


@pytest.mark.parametrize("value,slots", [(7, 3), (None, 2), (True, 3), (-0.0, 3)])
def test_baked_argument_removes_public_value_and_key(bound_kernel, value, slots):
    launch = make_launcher(
        bound_kernel,
        # NEVER for each fact the baked value's type holds: an int's two
        annotations={
            "p": Arg(
                value=value,
                spec={ONE: NEVER, DIV16: NEVER} if type(value) is int else {},
            )
        },
        no_gpu=True,
    )
    assert launch(0, 0, 1, 7, 17) is None
    blob, count = launch.__self__.spec_key(0, 7, 17)
    assert count == slots
    assert len(blob) == 8
    assert blob[2:] == bytes(6)
    with pytest.raises(TypeError, match="arguments"):
        launch(0, 0, 1, 7, value, 17)


@pytest.mark.parametrize(
    "value,bits", [(-0.0, "8000000000000000"), (1.25, "3ff4000000000000")]
)
def test_baked_argument_preserves_float_bits(scalar_kernel, value, bits):
    launch = make_launcher(
        scalar_kernel,
        annotations={"x": Arg(type=tl.float64, value=value)},
        no_gpu=True,
    )
    assert launch(0, 0, 1) is None
    assert launch.__self__.spec_key(0) == (bytes(8), 1)
    path = pathlib.Path(str(module_of(launch).__file__))
    assert f"UINT64_C(0x{bits})" in path.with_name("scalar_kernel.cpp").read_text()


def test_annotation_module_identity(scalar_kernel):
    annotations = [
        Arg(type=(tl.int32, tl.float32), spec={ONE: NEVER, DIV16: NEVER}),
        Arg(type=(tl.float32, tl.int32, tl.int32), spec={ONE: NEVER, DIV16: NEVER}),
        Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
    ]
    paths = [
        module_of(
            make_launcher(scalar_kernel, annotations={"x": a}, no_gpu=True)
        ).__file__
        for a in annotations
    ]
    assert paths[0] == paths[1]
    assert paths[0] != paths[2]
    checked = make_launcher(
        scalar_kernel,
        annotations={"x": annotations[0]},
        verify_annotation=True,
        no_gpu=True,
    )
    assert module_of(checked).__file__ != paths[0]


def test_ndebug_reaches_the_whole_module_and_its_identity(scalar_kernel):
    """`ndebug` decides NDEBUG ahead of every include, in a module of its own.

    The default compiles out every `assert()`; `ndebug=False` keeps CPython's
    live, which the binary shows as a reference to glibc's `__assert_fail`.
    """
    host = functools.partial(
        make_launcher,
        scalar_kernel,
        no_gpu=True,
    )
    release, debug = host(), host(ndebug=False)
    paths = {
        ndebug: pathlib.Path(str(module_of(launch).__file__))
        for ndebug, launch in ((True, release), (False, debug))
    }
    assert paths[True].parent.parent.name != paths[False].parent.parent.name
    for ndebug, path in paths.items():
        head = path.with_name("scalar_kernel.cpp").read_text().split("#include", 1)[0]
        assert ("#define NDEBUG" in head) == ndebug
        assert ("#undef NDEBUG" in head) == (not ndebug)
        assert (b"__assert_fail" in path.read_bytes()) == (not ndebug)
    for launch in (release, debug):
        assert launch(0, 0, 1, 7) is None
        assert launch.__self__.spec_key(0, 7) == release.__self__.spec_key(0, 7)


def test_ndebug_false_launches_on_the_gpu():
    """A GPU module with CPython's assertions live still decodes and launches."""
    debug = make_launcher(scale, ndebug=False)
    assert pathlib.Path(str(module_of(debug).__file__)) != pathlib.Path(
        str(module_of(make_launcher(scale)).__file__)
    )
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    launch(debug, (8,), x, o, 1024, 3.0, 128)
    torch.testing.assert_close(o, x * 3.0)


def test_checked_source_has_one_predicted_branch_per_argument(scalar_kernel):
    sources = []
    for verify in (True, False):
        launch = make_launcher(
            scalar_kernel,
            annotations={"x": Arg(type=tl.int32, spec={DIV16: ASSUME})},
            verify_annotation=verify,
            no_gpu=True,
        )
        path = pathlib.Path(str(module_of(launch).__file__))
        sources.append(path.with_name("scalar_kernel.cpp").read_text())
    checked, unchecked = sources
    assert checked.count("INTJ_UNLIKELY(!valid_0)") == 1
    assert checked.count("INTJ_ASSUME(valid_0)") == 1
    assert "valid_0" not in unchecked
    assert "aligned_16" not in unchecked
    assert checked.count("intj_decode_argument(") == 1
    assert unchecked.count("intj_decode_argument(") == 1


def test_no_gpu_skips_target_driver_compile_and_launch(monkeypatch):
    import intj.launcher as launcher

    launcher._imports.ensure_triton_imported()  # Initialize before patching on-demand imports.

    def forbidden(*args, **kwargs):
        raise AssertionError("GPU path was reached")

    monkeypatch.setattr("intj.backend.current_target", forbidden)
    monkeypatch.setattr("intj.backend.current_device", forbidden)
    monkeypatch.setattr("intj.compile_options.canonical_options", forbidden)
    monkeypatch.setattr(launcher._imports, "make_backend", forbidden)
    host = make_launcher(scale, no_gpu=True)
    x = torch.ones(8)
    out = torch.zeros(8)
    assert host(0, 0, (1,), x, out, 8, 2.0, 8) is None
    assert host(0, 0, (1,), x, out, 8, 2.0, 8) is None
    assert torch.count_nonzero(out) == 0
    # launched like any backend, through the fake driver _intj_launcher_base exports
    module = module_of(host)
    key = next(key for key, loaded in render_module._LOADED.items() if loaded is module)
    assert key.driver_path == launcher._stub().__file__
    assert key.launch_symbol == "intj_host_launch"


def test_no_gpu_rejects_real_backend_options():
    with pytest.raises(UnsupportedKernel, match="no_gpu.*options"):
        make_launcher(scale, no_gpu=True, options={"num_warps": 8}).__self__.check()


def test_no_gpu_does_not_read_gpu_compilation_knobs(scalar_kernel, monkeypatch):
    from triton import knobs

    def forbidden(*args, **kwargs):
        pytest.fail("host mode read a GPU compilation knob")

    monkeypatch.setattr(type(knobs.runtime), "debug", property(forbidden))
    monkeypatch.setattr(
        type(knobs.compilation), "instrumentation_mode", property(forbidden)
    )
    monkeypatch.setattr("intj.compile_options.canonical_options", forbidden)
    host = make_launcher(scalar_kernel, no_gpu=True)
    host(0, 0, (1,), 7)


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


def test_none_kernel_is_rejected_not_a_decorator_factory():
    """An optional kernel whose import failed must not become the factory form."""
    with pytest.raises(TypeError, match="None instead of a kernel"):
        make_launcher(None).__self__.check()
    with pytest.raises(TypeError, match="None instead of a kernel"):
        make_launcher(None, options={"num_warps": 4}).__self__.check()
    assert callable(make_launcher(options={"num_warps": 4}))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"no_gpu": 1}, "no_gpu must be a bool"),
        ({"assume_constant_globals": None}, "assume_constant_globals must be a bool"),
        ({"ndebug": 0}, "ndebug must be a bool"),
        ({"options": [("num_warps", 4)]}, "options must be None or a mapping"),
        ({"annotations": {0: int}}, "annotations must be None or a mapping"),
        ({"dynamic_options": ("num_warps", 4)}, "names must be str"),
        ({"dynamic_options": 4}, "dynamic_options must be a sequence"),
    ],
)
def test_malformed_keyword_arguments_are_rejected_when_applied(kwargs, match):
    decorate = make_launcher(**kwargs)
    with pytest.raises(TypeError, match=match):
        decorate(scale).__self__.check()
    with pytest.raises(TypeError, match=match):
        make_launcher(scale, **kwargs).__self__.check()


def test_positional_arguments_beyond_the_kernel_are_rejected():
    with pytest.raises(TypeError, match="positional argument"):
        make_launcher(scale, False).__self__.check()  # pyright: ignore[reportCallIssue]


@pytest.fixture(scope="module")
def axpy_launcher():
    return make_launcher(axpy)


@pytest.fixture(scope="module")
def scale_launcher():
    return make_launcher(scale)


@pytest.mark.parametrize("n", [1, 17, 4096])
@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("bias", [None, 0.5])
def test_matches_triton(axpy_launcher, n, flag, bias):
    x = torch.randn(4096, device="cuda")
    y = torch.randn(4096, device="cuda")
    o = torch.empty(4096, device="cuda")
    grid = (triton.cdiv(4096, 128),)
    check_matches_triton(
        axpy, axpy_launcher, grid, (x, y, o, n, 1.5, flag, bias, 128), 2
    )


def test_gluon_launch_matches_triton():
    n = 257
    block = 256
    target = triton.runtime.driver.active.get_current_target()
    assert target is not None
    warp = target.warp_size
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    check_matches_triton(
        gluon_copy,
        make_launcher(gluon_copy),
        (triton.cdiv(n, block),),
        (x, o, n, block, warp),
        1,
    )


def test_gluon_and_triton_share_no_compiled_module():
    plain = triton.jit(
        gluon_copy.fn  # pyright: ignore[reportFunctionMemberAccess]  # Gluon wraps the function at runtime
    )
    gluon_module = module_of(make_launcher(gluon_copy, no_gpu=True))
    triton_module = module_of(make_launcher(plain, no_gpu=True))
    assert gluon_module.__file__ != triton_module.__file__


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32]
)
def test_dtypes(scale_launcher, dtype):
    x = torch.ones(1024, device="cuda", dtype=dtype)
    o = torch.empty(1024, device="cuda", dtype=dtype)
    s = 3 if dtype is torch.int32 else 3.0
    check_matches_triton(scale, scale_launcher, (8,), (x, o, 1024, s, 128), 1)


def test_unaligned_pointer(scale_launcher):
    """An unaligned view must not reuse the tt.divisibility=16 kernel."""
    base = torch.randn(1025, device="cuda")
    o = torch.empty(1024, device="cuda")
    check_matches_triton(scale, scale_launcher, (8,), (base[1:], o, 1024, 2.0, 128), 1)
    check_matches_triton(
        scale, scale_launcher, (8,), (base[:1024], o, 1024, 2.0, 128), 1
    )


@pytest.mark.parametrize("block", [64, 128, 256])
def test_constexpr_variants(scale_launcher, block):
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    check_matches_triton(
        scale, scale_launcher, (triton.cdiv(1024, block),), (x, o, 1024, 2.0, block), 1
    )


@pytest.mark.parametrize("value", [1, 16, 17, 2**31, 2**63, 2**64 - 16])
def test_int_specialization(scale_launcher, value):
    """Every int bucket (fold-to-1, divisible, i32/i64/u64) reaches the right kernel."""
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    n = min(value, 1024)
    check_matches_triton(scale, scale_launcher, (8,), (x, o, value, 2.0, 128), 1)
    assert n <= 1024


def test_do_not_specialize():
    launcher = make_launcher(scale_nospec)
    base = torch.randn(1025, device="cuda")
    o = torch.empty(1024, device="cuda")
    for x in (base[:1024], base[1:]):
        for n in (1, 1024):
            check_matches_triton(scale_nospec, launcher, (8,), (x, o, n, 2.0, 128), 1)


def test_grid_spellings(scale_launcher):
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    for grid in (8, (8,), (8, 1), [8, 1, 1]):
        o.zero_()
        launch(scale_launcher, grid, x, o, 1024, 2.0, 128)
        torch.testing.assert_close(o, x * 2.0)


@pytest.mark.parametrize("sequence", [tuple, list])
def test_nonzero_grid_product_overflow_does_not_skip_decoding(scalar_kernel, sequence):
    host = make_launcher(scalar_kernel, no_gpu=True)
    # The product is 2**64; every dimension is valid and nonzero.
    with pytest.raises(TypeError, match="argument 'x'"):
        host(0, 0, sequence((1 << 22, 1 << 21, 1 << 21)), object())


@pytest.mark.parametrize("sequence", [tuple, list])
def test_grid_sequence_validation_and_zero_dimensions(scalar_kernel, sequence):
    host = make_launcher(scalar_kernel, no_gpu=True)
    for size in (1, 2, 3):
        assert host(0, 0, sequence([2**32 - 1] * size), 7) is None
        for dim in range(size):
            grid = [1] * size
            grid[dim] = 0
            assert host(0, 0, sequence(grid), object()) is None
            for bad in (-1, 2**32, 2**64, True, 1.0, None):
                invalid = [bad if i == dim else 0 for i in range(size)]
                with pytest.raises(ValueError, match="grid dimensions"):
                    host(0, 0, sequence(invalid), 7)
    for grid in ((), (1, 1, 1, 1)):
        with pytest.raises(ValueError, match="between 1 and 3 dimensions"):
            host(0, 0, sequence(grid), 7)
    for grid in (True, 1.0, None, range(1)):
        with pytest.raises(TypeError, match="grid must be"):
            host(0, 0, grid, 7)


@triton.jit
def write_program_ids(o, sy, sz, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.program_id(2) * sz + tl.program_id(1) * sy + off
    tl.store(o + idx, tl.program_id(1) * 10 + tl.program_id(2))


def test_grid_y_and_z_dimensions():
    """gy and gz must reach the kernel in the right order."""
    launcher = make_launcher(write_program_ids)
    o = torch.zeros(2 * 3 * 64, device="cuda", dtype=torch.int32)
    check_matches_triton(write_program_ids, launcher, (1, 3, 2), (o, 64, 3 * 64, 64), 0)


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


def test_dynamic_shared_memory():
    """A kernel with non-zero LDS: `shared` must be plumbed into the launch."""
    launcher = make_launcher(matmul)
    m = n = k = 256
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    c = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    assert matmul.warmup(a, b, c, m, n, k, 64, grid=None).metadata.shared > 0
    check_matches_triton(
        matmul, launcher, (m // 64, n // 64), (a, b, c, m, n, k, 64), 2
    )


def test_zero_volume_grid_does_not_launch(scale_launcher):
    x = torch.randn(1024, device="cuda")
    o = torch.zeros(1024, device="cuda")
    launch(scale_launcher, (0,), x, o, 1024, 2.0, 128)
    torch.testing.assert_close(o, torch.zeros_like(o))


@pytest.fixture
def compiled_kernels(monkeypatch):
    """Returns the list every kernel `triton_load` compiles is appended to."""
    load = compiler.triton_load
    kernels = []

    def capture(*args):
        kernel = load(*args)
        kernels.append(kernel)
        return kernel

    monkeypatch.setattr(compiler, "triton_load", capture)
    return kernels


def test_options_are_baked_in(compiled_kernels):
    launcher = make_launcher(
        scale, options={"num_warps": 8}
    )  # freshly loaded: see below
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    launch(launcher, (8,), x, o, 1024, 2.0, 128)
    torch.testing.assert_close(o, x * 2.0)
    assert {k.metadata.num_warps for k in compiled_kernels} == {8}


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


def test_newer_triton_fpsan_knob_is_baked_into_compile_options(
    scalar_kernel, monkeypatch
):
    from triton import knobs

    seen = {}

    class Captured(Exception):
        pass

    def capture(b, stub):
        seen.update(
            compile_options.knob_options(
                b.jit_func, dict(b.compile_options), b.knob_values
            )
        )
        raise Captured

    monkeypatch.setattr(
        knobs.compilation, "fpsan_homomorphic_casts", True, raising=False
    )
    monkeypatch.setattr(render_module, "_build_module", capture)
    with pytest.raises(Captured):
        module_of(make_launcher(scalar_kernel))
    assert seen["fpsan_homomorphic_casts"] is True


def test_launchers_of_one_kernel_stay_independent(compiled_kernels):
    """Two launchers of one kernel never share a module.

    They share a C symbol and a module name, so they must not share a module.
    The symbol is the kernel's name, for legible `perf` output; the digest in
    the artifact path is what keeps the two builds apart.
    """
    # num_warps values no other test uses, so both modules are loaded here and
    # their kernel caches are cold; a warm one would not compile anything.
    narrow_launch = make_launcher(scale, options={"num_warps": 2})
    wide_launch = make_launcher(scale, options={"num_warps": 16})
    narrow, wide = module_of(narrow_launch), module_of(wide_launch)
    assert narrow.__name__ == wide.__name__ == "scale"  # one name ...
    assert narrow is not wide  # ... two modules, told apart by their file
    assert narrow.__file__ != wide.__file__

    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    for launcher, num_warps in ((narrow_launch, 2), (wide_launch, 16)):
        compiled_kernels.clear()
        launch(launcher, (8,), x, o, 1024, 2.0, 128)
        torch.testing.assert_close(o, x * 2.0)
        assert {k.metadata.num_warps for k in compiled_kernels} == {num_warps}


def test_one_module_per_key():
    """A repeat `make_launcher` reuses C code with private Python compile state."""
    first = make_launcher(scale, options={"num_stages": 3})
    second = make_launcher(scale, options={"num_stages": 3})
    assert module_of(first) is module_of(second)
    first_state = first.__self__._compile_state
    second_state = second.__self__._compile_state
    assert isinstance(first_state, compiler.KernelCompiler)
    assert isinstance(second_state, compiler.KernelCompiler)
    assert first_state is not second_state
    assert first is not second  # each launcher owns its cache


def test_compile_override_is_private_and_restores_built_launcher(power_kernel):
    first = make_launcher(power_kernel, no_gpu=True, annotations={"N": Arg()})
    second = make_launcher(power_kernel, no_gpu=True, annotations={"N": Arg()})
    module = module_of(first)
    assert module_of(second) is module
    calls = []

    def record(key, nparams, device, value):
        calls.append(value)
        return 0, 1, 0, nparams

    restore = override_compile(first, record)
    first(0, 0, 1, 2)
    second(0, 0, 1, 3)
    assert calls == [2]
    restore()
    first(0, 0, 1, 4)
    second(0, 0, 1, 5)
    assert calls == [2]


@pytest.mark.parametrize("hook", compile_options.COMPILE_HOOKS)
def test_a_compile_hook_set_after_the_build_refuses_the_next_compile(monkeypatch, hook):
    from triton import knobs

    launch = make_launcher(scale, grid_arg_num=1)
    out = torch.zeros(4, device="cuda", dtype=torch.float32)
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    launch(device, stream, 1, out, out, 4, 1.0, 4)
    monkeypatch.setattr(knobs.runtime, hook, lambda *args, **kwargs: None)
    launch(device, stream, 1, out, out, 4, 1.0, 4)  # a hit compiles nothing
    with pytest.raises(UnsupportedKernel, match=f"knobs.runtime.{hook}"):
        launch(device, stream, 1, out, out, 4, 1.0, 8)
    torch.cuda.synchronize()


def test_cached_build_is_reused_without_rendering(monkeypatch):
    """A dict miss with the .so already on disk must not render or compile again."""
    import intj.render.build as render_build

    module_of(make_launcher(scale, options={"num_stages": 5}))
    render_module._LOADED.clear()

    def fail(*args, **kwargs):
        raise AssertionError("rebuilt a module that was already on disk")

    monkeypatch.setattr(render_build, "build", fail)
    module_of(make_launcher(scale, options={"num_stages": 5}))


def test_modules_stay_out_of_the_import_system():
    """intj's dict owns the module: nothing in sys.modules, nothing interpreter-cached.

    Loading through `import_module`, or a single-phase `m_size = -1` template,
    would break both halves and make two launchers share one module's state.
    """
    import gc
    import sys
    import weakref

    before = set(sys.modules)
    first = module_of(make_launcher(scale, options={"num_stages": 6}))
    assert first.__spec__ is not None and first.__spec__.name not in sys.modules
    assert "_intj_launcher_base" not in sys.modules  # the stub every launcher starts as

    render_module._LOADED.clear()
    second = module_of(make_launcher(scale, options={"num_stages": 6}))
    assert second.__file__ == first.__file__  # same .so ...
    assert second is not first  # ... but a module of its own

    reference = weakref.ref(second)
    del second
    render_module._LOADED.clear()
    gc.collect()
    assert reference() is None


def test_source_and_binary_are_cached_on_disk():
    launcher = make_launcher(scale, options={"num_stages": 4})
    so_path = pathlib.Path(str(module_of(launcher).__file__))
    source = so_path.with_name("scale.cpp")
    assert so_path.exists() and source.exists()
    assert "PyInit_scale" in source.read_text()
    assert so_path.parent.parent.parent.name == "intj"
    # no half-written artifacts left behind by the atomic install
    assert not [p for p in so_path.parent.iterdir() if p.name.startswith(".")]


def test_wrong_argument_count(scale_launcher):
    x = torch.randn(1024, device="cuda")
    with pytest.raises(TypeError, match="takes exactly"):
        launch(scale_launcher, (8,), x, 1024, 2.0, 128)


def test_unsupported_argument_type(scale_launcher):
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    with pytest.raises(TypeError, match="unsupported argument 'n'"):
        launch(scale_launcher, (8,), x, o, "1024", 2.0, 128)


def test_int_boundaries_match_triton(axpy_launcher):
    """One decode now serves both widths, so every bucket boundary is a risk.

    Covers what the fold-to-1, i32/i64/u64 and too-large branches disagree about:
    two values share an intj key only where triton specializes them alike, and
    intj refuses exactly the values triton refuses.
    """
    module = module_of(axpy_launcher)
    base = torch.randn(64, device="cuda")
    values = [
        0,
        1,
        16,
        17,
        -16,
        -17,
        2**31 - 1,
        2**31,
        2**63 - 1,
        2**63,
        2**64 - 16,
        2**64 - 1,
        -(2**63),
        -(2**63) - 1,
        2**64,
        2**100,
    ]

    seen = {}
    for value in values:
        args = (base, base, base, value, 1.5, True, None, 128)
        try:
            spec = repr(triton_specialization(axpy, args)[3])
        except OverflowError:
            with pytest.raises(OverflowError):
                axpy_launcher.__self__.spec_key(0, *args)
            continue

        key, _ = axpy_launcher.__self__.spec_key(0, *args)
        previous = seen.setdefault(key, (spec, value))
        assert previous[0] == spec, (
            f"{previous[1]} and {value} share a key, {previous[0]} != {spec}"
        )


@pytest.mark.parametrize(
    "kernel",
    [
        "plain",
        "plain_generic",
        "tensor_annotated",
        "tensor_generic",
        "optional_annotated",
        "optional_generic",
    ],
)
def test_spec_key_is_never_coarser_than_triton(kernel):
    """The load-bearing invariant: same intj key => same triton specialization.

    A coarser key is the failure mode that does not crash -- it launches, say, a
    tt.divisibility=16 binary on an unaligned pointer. `tensor_annotated` is
    `axpy` with `torch.Tensor` / `tl.tensor` pointers (hints Triton and intj
    ignore); `*_generic` adds an explicit `n` type to force the generic path.
    `optional_*` annotate `y` and `o` `... | None` and also pass None there.
    All must compile exactly what the unannotated `axpy` does, as in Triton.
    """
    jit = {"plain": axpy, "tensor": axpy_tensor, "optional": axpy_optional}[
        kernel.split("_")[0]
    ]
    extra = (
        {"n": Arg(type=(tl.int32, tl.int64, tl.uint64))}
        if kernel.endswith("_generic")
        else None
    )
    # its own launcher, plain too: a hinted case renders as its plain twin
    launch = make_launcher(jit, annotations=extra)
    module = module_of(launch)
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input
    from triton.compiler import make_backend

    params = call_layout(resolve_annotations(jit, extra))
    plain_params = call_layout(resolve_annotations(axpy, extra))
    backend = make_backend(current_target())
    base = torch.randn(4096, device="cuda")
    tensors = [
        base,  # 16B aligned
        base[1:],  # unaligned
        torch.randn(4096, device="cuda", dtype=torch.float16),
        torch.randn(4096, device="cuda", dtype=torch.bfloat16),
        torch.zeros(4096, device="cuda", dtype=torch.int32),
    ]
    try:
        # > 2 GiB of storage: no tt.pointer_range = 32, i.e. no buffer ops
        tensors.append(torch.empty(2**29 + 8, device="cuda", dtype=torch.float32))
    except torch.OutOfMemoryError:  # pragma: no cover - small GPU
        pass
    ints = [0, 1, 16, 17, 2**31, 2**31 - 1, 2**63, 2**64 - 16]
    cases = []
    for x in tensors:
        cases.append((x, base, base, 4096, 1.5, True, None, 128))
    for n in ints:
        cases.append((base, base, base, n, 1.5, True, None, 128))
    for a in (0.0, 1.5, -2.5):
        for flag in (True, False):
            for bias in (None, 0.0, 1.0):
                for block in (64, 128):
                    cases.append((base, base, base, 4096, a, flag, bias, block))
    if jit is axpy_optional:
        for y, o in ((None, base), (base, None), (None, None), (base[1:], None)):
            cases.append((base, y, o, 4096, 1.5, True, None, 128))

    seen = {}
    for args in cases:
        key, nparams = launch.__self__.spec_key(0, *args)
        source = compiler_input(jit, params, args, backend)
        assert seen.setdefault(key, source) == source, (
            "intj key collides for annotated ASTSource inputs"
        )
        assert nparams == sum(ty != "constexpr" for _, ty in source.signature)
        # Triton treats tensor annotations as absent: same compiler input
        assert source == compiler_input(axpy, plain_params, args, backend)
        # and the source hashes as Triton's, so the two share its cache entry
        check_same_ast_source(jit, source, args)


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


def test_python_annotated_params_compile_like_triton():
    """Type-annotated parameters get triton's `(annotation,) + specialize[1:]`.

    An `int` or `tl.int64` parameter equal to 1 stays a runtime integer (only
    divisibility survives), `float`/`bool` are never specialized, and the
    unannotated `m` still folds 1 -- intj must hand the compiler exactly that.
    """
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input
    from triton.compiler import make_backend

    launch = make_launcher(python_annotated)
    module = module_of(launch)
    params = call_layout(resolve_annotations(python_annotated, None))
    backend = make_backend(current_target())
    o = torch.zeros(1, device="cuda")
    seen = {}
    for n, w, f, b, m in itertools.product(
        (1, 16, 17, 0, True, False),
        (1, 32, 3),
        (1.0, 2.5, 3),
        (True, False),
        (1, 16, 7),
    ):
        args = (o, n, w, f, b, m)
        spec = triton_specialization(python_annotated, args)
        expected_attrs = tuple(
            ((i,), tuple(tuple(attr) for attr in backend.parse_attr(desc)))
            for i, (_, desc) in enumerate(spec)
            if isinstance(desc, str) and backend.parse_attr(desc)
        )
        source = compiler_input(python_annotated, params, args, backend)
        assert [ty for _, ty in source.signature] == [ty for ty, _ in spec], args
        assert source.attrs == expected_attrs, args
        assert dict(source.values) == {
            (i,): args[i] for i, (ty, _) in enumerate(spec) if ty == "constexpr"
        }, args
        # `n` lists no attrs for 1 or a bool, and an empty one for 17
        check_same_ast_source(python_annotated, source, args)
        # ... under one key: an empty entry changes the hash, not the binary
        key, _ = launch.__self__.spec_key(0, *args)
        assert seen.setdefault(key, source) == source, args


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


PARITY_KERNELS = {
    "untyped": parity_untyped,
    "typed": parity_typed,
    "dns": parity_dns,
    "dnsa": parity_dnsa,
    "gluon": parity_gluon,
}


def _parity_calls():
    o = torch.zeros(64, device="cuda")
    x = torch.ones(64, device="cuda")
    for s, x_view in itertools.product((0, 1, 3, 16), (x, x[1:])):
        yield (o, x_view, s, 1.5, 4)


def _triton_facts(jit_func, args):
    spec = triton_specialization(jit_func, args)
    facts = {}
    for name in ("x", "s"):
        ty, desc = spec[jit_func.arg_names.index(name)]
        if ty == "constexpr":
            facts[name] = (ONE,)  # an integer 1, folded
        elif isinstance(desc, str):
            facts[name] = tuple({"D": DIV16, "S": RANGE32}[char] for char in desc)
        else:
            facts[name] = ()
    return facts


def _exactly(jit_func, name, held, **fields):
    """`Arg` assuming `held` and NEVER for every other fact the parameter's type holds."""
    from intj.scalar_types import fact_applies, inferred_type

    param = jit_func.params[jit_func.arg_names.index(name)]
    ty = param.annotation_type or (
        inferred_type(fields["value"]) if "value" in fields else None
    )
    holds = [
        f for f in (ONE, DIV16, RANGE32) if ty is None or fact_applies(ty, f.value)
    ]
    return Arg(spec={f: ASSUME if f in held else NEVER for f in holds}, **fields)


def _parity_annotations(jit_func, facts):
    # RUNTIME, then the facts Triton gives x and s: assumed, assumed with every
    # other fact NEVER, or NEVER where it gives none
    yield None
    yield {name: Arg(spec=dict.fromkeys(held, ASSUME)) for name, held in facts.items()}
    yield {
        "f": _exactly(jit_func, "f", ()),
        **{name: _exactly(jit_func, name, held) for name, held in facts.items()},
    }
    unspecialized = [name for name, held in facts.items() if not held]
    if unspecialized:
        yield {
            "f": _exactly(jit_func, "f", ()),
            **{name: _exactly(jit_func, name, ()) for name in unspecialized},
        }


@pytest.mark.parametrize("kernel", PARITY_KERNELS)
def test_ast_source_hashes_as_triton_launch(kernel):
    """intj's ASTSource hashes as `kernel[grid](...)`'s for every annotation that
    states Triton's facts.

    Triton lists every constexpr and every specialized parameter in its attrs,
    an empty entry included, and the hash reads `str(attrs)`.
    """
    from triton.compiler import make_backend

    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input

    jit = PARITY_KERNELS[kernel]
    backend = make_backend(current_target())
    for args in _parity_calls():
        for extra in _parity_annotations(jit, _triton_facts(jit, args)):
            params = call_layout(resolve_annotations(jit, extra))
            source = compiler_input(jit, params, args, backend)
            check_same_ast_source(jit, source, args)


@pytest.mark.parametrize("kernel", PARITY_KERNELS)
def test_compiled_kernel_hash_matches_triton_launch(kernel):
    """A launcher compiles the kernel Triton's launch does, under its cache key.

    So a process using both compiles each kernel once. A Triton-typed `s` of
    1 and of 3 share an intj key (only an empty attrs entry tells them
    apart), so the call that misses decides which of Triton's hashes it gets.
    """
    jit = PARITY_KERNELS[kernel]
    plain = make_launcher(jit, return_compiled=True)
    first = {}
    for args in _parity_calls():
        expected = jit[(1,)](*args)
        compiled = plain(*_gpu_controls(), *args)
        key, _ = plain.__self__.spec_key(torch.cuda.current_device(), *args)
        if key in first:
            assert compiled is first[key], args[2:]
        else:
            first[key] = compiled
            assert compiled.hash == expected.hash, args[2:]
    # one annotated launcher per kernel: an aligned x and s = 16, assumed
    args = next(a for a in _parity_calls() if a[2] == 16)
    facts = _triton_facts(jit, args)
    annotated = make_launcher(
        jit,
        annotations={n: Arg(spec=dict.fromkeys(f, ASSUME)) for n, f in facts.items()},
        return_compiled=True,
    )
    assert annotated(*_gpu_controls(), *args).hash == jit[(1,)](*args).hash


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


# Values a baked `s` may take: each fits the kernel's type for `s`.
BAKED_VALUES = {
    "untyped": (0, 1, 3, 16, 32, -16, -1, 2**31, 2**32 + 16, 2**63, 2**64 - 1, True),
    "typed": (0, 1, 3, 16, 32, -16, -1, 2**31 - 16),
    "dns": (0, 1, 3, 16, 2**31),
    "dnsa": (0, 1, 3, 16, 2**31),
    "gluon": (0, 1, 3, 16),
    "i64": (0, 1, 3, 16, 2**40, -(2**63)),
    "u8": (0, 1, 3, 16, 255),
}


def _baked_annotations(jit_func, args):
    # bake s = args[2]: RUNTIME, then the facts Triton gives it, assumed alone
    # or with every other fact NEVER
    value, facts = args[2], _triton_facts(jit_func, args)["s"]
    yield Arg(value=value)
    yield Arg(value=value, spec=dict.fromkeys(facts, ASSUME))
    yield _exactly(jit_func, "s", facts, value=value)


@pytest.mark.parametrize("kernel", BAKED_VALUES)
def test_baked_int_specializes_like_triton(kernel):
    """A baked `s` compiles what Triton's launch passing it compiles.

    Its RUNTIME facts resolve from the value at `check()`: 1 folds into a
    constexpr unless typed or `do_not_specialize`, and a multiple of 16 is
    divisible unless `do_not_specialize*` -- the hash matches too.
    """
    from triton.compiler import make_backend

    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input

    jit = {**PARITY_KERNELS, "i64": parity_i64, "u8": parity_u8}[kernel]
    backend = make_backend(current_target())
    o, x = torch.zeros(64, device="cuda"), torch.ones(64, device="cuda")
    for value in BAKED_VALUES[kernel]:
        args = (o, x, value, 1.5, 4)
        for annotation in _baked_annotations(jit, args):
            params = call_layout(resolve_annotations(jit, {"s": annotation}))
            source = compiler_input(
                jit, params, (o, x, 1.5, 4), backend, baked_values={2: value}
            )
            check_same_ast_source(jit, source, args)


@pytest.mark.parametrize("kernel", ["untyped", "typed", "dns", "dnsa"])
def test_baked_int_launches_like_triton(kernel):
    """A baked RUNTIME `s` launches Triton's binary for its value, hash and result."""
    jit = PARITY_KERNELS[kernel]
    x = torch.ones(64, device="cuda")
    for value in (0, 1, 3):
        expected = torch.zeros(64, device="cuda")
        actual = torch.zeros_like(expected)
        reference = jit[(1,)](expected, x, value, 1.5, 4)
        launch = make_launcher(
            jit, annotations={"s": Arg(value=value)}, return_compiled=True
        )
        compiled = launch(*_gpu_controls(), actual, x, 1.5, 4)
        torch.cuda.synchronize()
        assert compiled.hash == reference.hash, value
        torch.testing.assert_close(actual, expected)
        assert actual[value] == 5.5


@triton.jit
def store_one(p):
    tl.store(p, 1)


@needs_pointer_range
def test_exactly_compiles_only_its_facts():
    """Every fact fixed states what a hand-written ASTSource attrs entry does.

    `{RANGE32: ASSUME}` alone still measures divisibility and finds it on an
    aligned tensor; `{DIV16: NEVER, RANGE32: ASSUME}` compiles pointer_range
    alone, for any tensor, under the hand-written source's hash.
    """
    from triton.compiler import ASTSource

    x = torch.zeros(4, dtype=torch.int32, device="cuda")
    extra = {"p": Arg(type=tl.pointer_type(tl.int32))}

    def compiled(spec, tensor):
        annotation = {"p": dataclasses.replace(extra["p"], spec=spec)}
        launch = make_launcher(store_one, annotations=annotation, return_compiled=True)
        return launch(*_gpu_controls(), tensor)

    exact = ASTSource(store_one, {"p": "*i32"}, {}, {(0,): [["tt.pointer_range", 32]]})
    for tensor in (x, x[1:]):
        kernel = compiled({DIV16: NEVER, RANGE32: ASSUME}, tensor)
        assert kernel.src.attrs == exact.attrs
        assert kernel.src.hash() == exact.hash()
    assert compiled({RANGE32: ASSUME}, x).src.attrs == {
        (0,): [["tt.divisibility", 16], ["tt.pointer_range", 32]]
    }


@needs_pointer_range
def test_ptr_range_annotation_compiles_ptr_range():
    """`Arg(ptr_range=True)` compiles the range `ptr_range()` reports.

    Off, the storage size decides, ptr_range() or not.
    """
    from triton import knobs

    if not knobs.amd.use_buffer_ops:
        pytest.skip("Triton puts no tt.pointer_range on any tensor")
    x = torch.zeros(4, dtype=torch.int32, device="cuda")
    wide = x[:]  # a fresh object, so the attribute stays on it
    wide.ptr_range = lambda: 2**31  # pyright: ignore[reportAttributeAccessIssue]  # an instance attribute, as Triton reads it

    def ranged(on, tensor):
        launch = make_launcher(
            store_one,
            annotations={"p": Arg(ptr_range=on)},
            return_compiled=True,
        )
        attrs = launch(*_gpu_controls(), tensor).src.attrs
        return "tt.pointer_range" in str(attrs)

    assert ranged(False, x) and ranged(False, wide) and ranged(True, x)
    assert not ranged(True, wide)
    assert x.tolist() == [1, 0, 0, 0]


@needs_pointer_range
def test_ptr_range_miss_compiles_the_range_its_key_measured():
    """A miss compiles the `ptr_range()` answer its key read, calling it once.

    Asked again, a callback may answer differently: Triton asks once and keys
    and compiles that answer, so a wide key must never hold a 32-bit kernel.
    """
    from triton import knobs

    if not knobs.amd.use_buffer_ops:
        pytest.skip("Triton puts no tt.pointer_range on any tensor")
    x = torch.zeros(4, dtype=torch.int32, device="cuda")
    answers = [2**31, 0]

    def ptr_range():
        return answers.pop(0) if answers else 0

    x.ptr_range = ptr_range  # pyright: ignore[reportAttributeAccessIssue]  # an instance attribute, as Triton reads it
    launch = make_launcher(
        store_one,
        annotations={"p": Arg(ptr_range=True)},
        return_compiled=True,
    )
    missed = launch(*_gpu_controls(), x)
    assert answers == [0], "the miss must reuse its key's measurement"
    assert "tt.pointer_range" not in str(missed.src.attrs)
    x.ptr_range = lambda: 2**31  # pyright: ignore[reportAttributeAccessIssue]  # an instance attribute, as Triton reads it
    assert launch(*_gpu_controls(), x) is missed  # the wide key's hit
    x.ptr_range = lambda: 0  # pyright: ignore[reportAttributeAccessIssue]  # an instance attribute, as Triton reads it
    narrow = launch(*_gpu_controls(), x)
    assert narrow is not missed and "tt.pointer_range" in str(narrow.src.attrs)
    assert x.tolist() == [1, 0, 0, 0]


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


@pytest.mark.parametrize(
    "kernel",
    [typed_f32, typed_f64, typed_i32, typed_u64, typed_i1, untyped_store],
    ids=lambda k: k.__name__,
)
def test_annotated_scalar_values_convert_like_triton(kernel):
    """A Triton-annotated scalar takes Triton's launcher conversion.

    `3` into a `float` is 3.0, `2.5` into an `int` is a TypeError, out-of-range
    ints raise OverflowError -- never a reinterpretation of the Python value's
    bits.
    """
    launcher = make_launcher(kernel)
    values = [3, True, False, 2.5, 2.0, -1, 2**31, 2**40, 2**63, 2**64 - 1, 2**70]
    values += [1e300, float("nan"), None]

    def result(call, value):
        o = torch.full((1,), -777.0, device="cuda", dtype=torch.float64)
        try:
            call(o, value)
        except (TypeError, OverflowError) as e:
            return type(e).__name__
        return o.item()

    for value in values:
        if kernel is untyped_store and value is None:
            continue  # `None.to` does not compile, in either
        expected = result(lambda o, v: kernel[(1,)](o, v), value)
        actual = result(lambda o, v: launch(launcher, (1,), o, v), value)
        assert repr(actual) == repr(expected), (kernel.__name__, value)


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


def test_object_constexpr_key_is_never_coarser_than_triton():
    """Interned object constexprs get equal ids only for equal canonical values.

    This is the invariant for interned values, whichever object carries them. A
    JIT function is interned by object: two with one source can still compile
    differently (a default bound when each `def` ran), so they never share.
    """
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input
    from triton.compiler import make_backend

    launch = make_launcher(act_store)
    module = module_of(launch)
    params = call_layout(resolve_annotations(act_store, None))
    backend = make_backend(current_target())
    o = torch.zeros(1, device="cuda")
    values = [
        "neg",
        "".join(["n", "e", "g"]),
        "pos",
        "",
        0,
        1,
        None,
        True,
        1.0,
        "int32",  # a str spelling a dtype name is still a str
        tl.int32,
        tl.float32,
        tl.dtype("int32"),
        _twice,
        _thrice,
        triton.jit(_twice.fn),
    ]
    seen, keys = {}, set()
    for value in values:
        key, _ = launch.__self__.spec_key(0, o, 2.0, value)
        source = compiler_input(act_store, params, (o, 2.0, value), backend)
        assert seen.setdefault(key, source) == source, value
        keys.add(key)
    assert len(keys) == len(values) - 2  # "neg" and tl.int32 each twice


def test_str_constexpr_keys_by_value():
    launch = make_launcher(act_store, return_compiled=True)
    o = torch.zeros(1, device="cuda")
    neg = launch(*_gpu_controls(), o, 2.0, "neg")
    torch.cuda.synchronize()
    assert o.item() == -2.0
    other = "".join(["n", "e", "g"])  # equal value, another object
    assert launch(*_gpu_controls(), o, 2.0, other) is neg
    pos = launch(*_gpu_controls(), o, 2.0, "pos")
    torch.cuda.synchronize()
    assert o.item() == 2.0 and pos is not neg


def test_dtype_and_jit_constexprs():
    o = torch.zeros(1, device="cuda")
    cast = make_launcher(cast_store, return_compiled=True)
    as_int = cast(*_gpu_controls(), o, 2.7, tl.int32)
    torch.cuda.synchronize()
    assert o.item() == 2.0
    assert cast(*_gpu_controls(), o, 2.7, tl.float32) is not as_int
    torch.cuda.synchronize()
    assert abs(o.item() - 2.7) < 1e-6
    apply = make_launcher(apply_store, return_compiled=True)
    twice = apply(*_gpu_controls(), o, 3.0, _twice)
    torch.cuda.synchronize()
    assert o.item() == 6.0
    again = triton.jit(_twice.fn)  # another JITFunction, same cache_key
    # keyed by object, so another specialization; it still computes the same
    assert again is not _twice and apply(*_gpu_controls(), o, 3.0, again) is not twice
    torch.cuda.synchronize()
    assert o.item() == 6.0
    apply(*_gpu_controls(), o, 3.0, _thrice)
    torch.cuda.synchronize()
    assert o.item() == 9.0


@triton.jit
def act_apply_store(o, x, ACT: tl.constexpr, FN: tl.constexpr):
    v = FN(x)
    if ACT == "neg":
        v = -v
    tl.store(o, v)


def test_grid_py_dynamic_options_with_str_and_jit_constexprs(monkeypatch):
    """grid_py with dynamic options and str/JIT constexprs keeps records apart.

    Final review minor 1: grid_py plus two dynamic_options (a compile option
    and a knob) plus str/JIT constexprs -- correct outputs, a separate record
    per variant, and clean GC after.
    """
    from triton import knobs

    launch = make_launcher(
        act_apply_store,
        grid_py=lambda meta: (1,),
        dynamic_options=("num_warps", "knobs.compilation.disable_line_info"),
        return_compiled=True,
    )
    module = module_of(launch)
    o = torch.zeros(1, device="cuda")
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    monkeypatch.setattr(knobs.compilation, "disable_line_info", False)

    neg = launch(device, stream, 2, False, o, 2.0, "neg", _twice)
    torch.cuda.synchronize()
    assert o.item() == -4.0 and neg.metadata.num_warps == 2

    same_neg = launch(
        device, stream, 2, False, o, 2.0, "".join(["n", "e", "g"]), _twice
    )
    torch.cuda.synchronize()
    assert same_neg is neg and o.item() == -4.0  # a hit: equal value, another object

    pos = launch(device, stream, 4, False, o, 2.0, "pos", _thrice)
    torch.cuda.synchronize()
    assert o.item() == 6.0
    assert pos is not neg and pos.metadata.num_warps == 4

    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    neg_lines = launch(device, stream, 2, True, o, 2.0, "neg", _twice)
    torch.cuda.synchronize()
    assert o.item() == -4.0 and neg_lines is not neg  # separate record per knob value

    # `_LOADED` is the module's only owner (AGENTS.md); dropping it there is
    # what makes the rest -- launcher, records, interned constexprs -- collectible.
    from intj.render.module import _LOADED

    key = next(key for key, loaded in _LOADED.items() if loaded is module)
    _LOADED.pop(key)
    module_ref, launch_ref = weakref.ref(module), weakref.ref(launch)
    del launch, module, neg, same_neg, pos, neg_lines
    gc.collect()
    assert module_ref() is None and launch_ref() is None


def test_sibling_launchers_intern_independently(monkeypatch):
    """Sibling launchers of one module intern object constexprs independently.

    Id 0 is "neg" in one launcher and "pos" in the other; each launches right,
    and each launcher's compiler cache compiles each variant once.
    """
    monkeypatch.setattr(render_module, "_LOADED", {})
    real, compiles = compiler.triton_load, []

    def counted(*args, **kwargs):
        compiles.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "triton_load", counted)
    first, second = make_launcher(act_store), make_launcher(act_store)
    o = torch.zeros(1, device="cuda")
    second(*_gpu_controls(), o, 2.0, "neg")  # id 0 = "neg" in second
    first(*_gpu_controls(), o, 2.0, "pos")  # id 0 = "pos" in first
    for launch, act, want in (
        (first, "neg", -2.0),
        (second, "pos", 2.0),
        (first, "pos", 2.0),
        (second, "neg", -2.0),
    ):
        launch(*_gpu_controls(), o, 2.0, act)
        torch.cuda.synchronize()
        assert o.item() == want, (act, want)
    assert (
        module_of(first) is module_of(second) and len(compiles) == 4
    )  # One per variant in each launcher.


def test_unsupported_object_constexpr_names_the_parameter():
    launch = make_launcher(act_store)
    o = torch.zeros(1, device="cuda")

    class Name(str):
        pass

    with pytest.raises(TypeError, match="unsupported argument 'ACT' of type list"):
        launch(*_gpu_controls(), o, 2.0, ["neg"])
    with pytest.raises(TypeError, match="'ACT' of type Name"):
        launch(*_gpu_controls(), o, 2.0, Name("neg"))
    launch(*_gpu_controls(), o, 2.0, "neg")  # still usable
    torch.cuda.synchronize()
    assert o.item() == -2.0


def _count_interner(monkeypatch):
    """Count calls into the Python interner, still answering them."""
    calls = []
    real = launcher._Interner.__call__

    def counted(self, value):
        calls.append(value)
        return real(self, value)

    monkeypatch.setattr(launcher._Interner, "__call__", counted)
    return calls


def test_alternating_objects_skip_the_interner(monkeypatch):
    """A slot switching between known objects is answered by the C object table.

    After warmup there is no interner call, and each value keeps its key.
    """
    calls = _count_interner(monkeypatch)
    act, cast = make_launcher(act_store), make_launcher(cast_store)
    act_module, cast_module = module_of(act), module_of(cast)
    o = torch.zeros(1, device="cuda")
    neg, pos = (act.__self__.spec_key(0, o, 2.0, v)[0] for v in ("neg", "pos"))
    i32, f32 = (cast.__self__.spec_key(0, o, 2.0, v)[0] for v in (tl.int32, tl.float32))
    assert neg != pos and i32 != f32 and len(calls) == 4
    del calls[:]
    for _ in range(5):
        assert act.__self__.spec_key(0, o, 2.0, "neg")[0] == neg
        assert act.__self__.spec_key(0, o, 2.0, "pos")[0] == pos
        assert cast.__self__.spec_key(0, o, 2.0, tl.int32)[0] == i32
        assert cast.__self__.spec_key(0, o, 2.0, tl.float32)[0] == f32
    assert calls == []
    for act_value, want in (("neg", -2.0), ("pos", 2.0), ("neg", -2.0)):
        act(*_gpu_controls(), o, 2.0, act_value)
        torch.cuda.synchronize()
        assert o.item() == want


def test_equal_strs_share_an_id_in_c(monkeypatch):
    """Another str object with equal content hits the object table by content.

    One of equal length and kind but different bytes does not.
    """
    calls = _count_interner(monkeypatch)
    launch = make_launcher(act_store)
    module = module_of(launch)
    o = torch.zeros(1, device="cuda")
    wide = "\u043d\u0435\u0433"  # a 2-byte-kind str
    wider = "\U0001f600x"  # a 4-byte-kind str
    known = ("neg", "pos", wide, wider)
    keys = {v: launch.__self__.spec_key(0, o, 2.0, v)[0] for v in known}
    del calls[:]
    for value in known:
        again = "".join(list(value))  # equal content, another object
        assert again is not value
        assert launch.__self__.spec_key(0, o, 2.0, again)[0] == keys[value]
    assert calls == []
    for other in ("gen", "\u0433\u0435\u043d"):  # same length and kind as a known str
        key = launch.__self__.spec_key(0, o, 2.0, other)[0]
        assert key not in keys.values()
    assert len(calls) == 2


def test_equal_hash_different_content_is_another_str(monkeypatch):
    """Content, not the cached hash, decides a str hit in the object table.

    A str whose cached hash is forged to equal "neg"'s is still another value.
    """
    calls = _count_interner(monkeypatch)
    launch = make_launcher(act_store)
    module = module_of(launch)
    o = torch.zeros(1, device="cuda")
    neg = launch.__self__.spec_key(0, o, 2.0, "neg")[0]
    forged = "".join(["g", "e", "n"])
    hash(forged)  # fill the cache, then overwrite it
    # PyASCIIObject: PyObject_HEAD, Py_ssize_t length, Py_hash_t hash (3.10-3.14,
    # free-threaded too: object.__basicsize__ covers the larger head)
    ctypes.c_ssize_t.from_address(id(forged) + object.__basicsize__ + 8).value = hash(
        "neg"
    )
    assert hash(forged) == hash("neg")
    del calls[:]
    assert launch.__self__.spec_key(0, o, 2.0, forged)[0] != neg
    assert calls == ["gen"]


def test_fresh_dtype_objects_hit_by_name(monkeypatch):
    """A tl.dtype built per call hits the object-table entry for its name.

    There is no interner call, and the table keeps none of those objects.  A
    str spelling the same name is another value.
    """
    calls = _count_interner(monkeypatch)
    launch = make_launcher(act_store)
    module = module_of(launch)
    o = torch.zeros(1, device="cuda")
    fp16 = launch.__self__.spec_key(0, o, 2.0, tl.float16)[0]
    fp32 = launch.__self__.spec_key(0, o, 2.0, tl.float32)[0]
    del calls[:]
    refs = []
    for _ in range(5):
        for name, key in (("fp16", fp16), ("fp32", fp32)):
            fresh = tl.dtype(name)
            assert fresh is not tl.float16 and fresh is not tl.float32
            assert launch.__self__.spec_key(0, o, 2.0, fresh)[0] == key
            refs.append(weakref.ref(fresh))
            del fresh
    assert calls == []
    gc.collect()
    assert sum(r() is not None for r in refs) == 1  # the memo's, nothing else
    assert launch.__self__.spec_key(0, o, 2.0, "fp16")[0] not in (fp16, fp32)
    assert calls == ["fp16"]


def test_object_table_references_die_with_the_launcher(monkeypatch):
    """An object the table holds is released when the launcher is collected.

    The memo no longer holds it.  The object is a fresh tl.dtype, not a JIT
    function: triton keeps every JITFunction in a registry of its own.
    """
    monkeypatch.setattr(render_module, "_LOADED", {})
    launch = make_launcher(cast_store)
    module = module_of(launch)
    o = torch.zeros(1, device="cuda")
    dt = tl.dtype("int32")
    assert dt is not tl.int32
    key = launch.__self__.spec_key(0, o, 2.0, dt)[0]
    launch.__self__.spec_key(0, o, 2.0, tl.float32)  # the memo moves on
    dt_ref, launch_ref = weakref.ref(dt), weakref.ref(launch)
    del dt
    gc.collect()
    assert dt_ref() is not None  # the table holds it
    assert launch.__self__.spec_key(0, o, 2.0, tl.int32)[0] == key
    render_module._LOADED.clear()
    del launch, module
    gc.collect()
    assert launch_ref() is None and dt_ref() is None


@triton.jit
def annotated_store(o, x):
    tl.store(o, x)


@triton.jit
def annotated_null(o, x):
    tl.store(o, x.to(tl.uint64) == 0)


@triton.jit
def annotated_baked(x, BLOCK: tl.constexpr, o, bias):
    tl.store(o, x + BLOCK + bias)


def test_annotated_cuda_compile_only():
    from intj.annotation import resolve_annotations
    from intj.specialization import call_layout, compiler_input
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile as triton_compile, make_backend

    target = GPUTarget("cuda", 80, 32)
    resolved = resolve_annotations(
        annotated_baked,
        {
            "x": Arg(type=tl.float64, value=2.5),
            "BLOCK": Arg(type=tl.int16, value=128),
            "o": Arg(type=tl.pointer_type(tl.float64), spec={DIV16: ASSUME}),
            "bias": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
        },
    )
    params = call_layout(resolved)
    source = compiler_input(
        annotated_baked,
        params,
        (None, 7),
        make_backend(target),
        baked_values={p.index: p.baked for p in resolved if p.annotation.baked_value},
    )
    compiled = triton_compile(source.ast_source(annotated_baked), target=target)
    assert compiled.asm["ptx"]


@pytest.mark.parametrize(
    "annotation,values,signature,output_dtype",
    [
        (
            Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
            (1, 17, -31),
            "i32",
            torch.int64,
        ),
        (Arg(type=tl.float64), (1.0 + 2**-40, -0.5), "fp64", torch.float64),
        (
            Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            (1, 17),
            "i32",
            torch.int64,
        ),
        (Arg(), (1,), "constexpr", torch.int64),
        (
            Arg(type=tl.int32, spec={ONE: ASSUME}),
            (1,),
            "constexpr",
            torch.int64,
        ),
        (
            Arg(type=tl.int32, spec={DIV16: ASSUME}),
            (16, 32),
            "i32",
            torch.int64,
        ),
        (_OnConstexpr(Arg(type=tl.int8)), (-128, 127), "constexpr", torch.int64),
        (_OnConstexpr(Arg(type=tl.uint16)), (0, 2**16 - 1), "constexpr", torch.int64),
        (
            _OnConstexpr(Arg(type=tl.int32)),
            (-(2**31), 2**31 - 1),
            "constexpr",
            torch.int64,
        ),
        (
            _OnConstexpr(Arg(type=tl.int64)),
            (-(2**63), 2**63 - 1),
            "constexpr",
            torch.int64,
        ),
        (
            _OnConstexpr(Arg(type=tl.float64)),
            (1.0 + 2**-40, -1.5),
            "constexpr",
            torch.float64,
        ),
        (
            _OnConstexpr(Arg(type=tl.int64, power_of_two_or_zero=True)),
            (0, 1, -1, 2**32, -(2**32), -(2**63)),
            "constexpr",
            torch.int64,
        ),
    ],
)
def test_annotated_scalar_matches_triton(
    tmp_path, annotation, values, signature, output_dtype
):
    from triton.compiler import ASTSource, compile as triton_compile

    kernel, annotation = _unwrap(annotated_store, annotation, tmp_path)
    reference = torch.empty(1, device="cuda", dtype=output_dtype)
    actual = torch.empty_like(reference)
    pointer = "*fp64" if output_dtype == torch.float64 else "*i64"
    launcher = make_launcher(
        kernel,
        annotations={"x": annotation},
        verify_annotation=True,
    )
    for value in values:
        expected = triton_compile(
            ASTSource(
                kernel,
                {"o": pointer, "x": signature},
                {(1,): value} if signature == "constexpr" else {},
            )
        )
        expected[(1, 1, 1)](reference, value)
        launch(launcher, (1,), actual, value)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("null", [None, 0])
def test_annotated_null_pointer_matches_triton(null):
    from triton.compiler import ASTSource, compile as triton_compile

    reference = torch.empty(1, device="cuda", dtype=torch.int32)
    actual = torch.empty_like(reference)
    expected = triton_compile(ASTSource(annotated_null, {"o": "*i32", "x": "*fp32"}))
    expected[(1, 1, 1)](reference, None)
    launcher = make_launcher(
        annotated_null,
        annotations={
            "x": Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}
            ),
        },
        verify_annotation=True,
    )
    launch(launcher, (1,), actual, null)
    torch.testing.assert_close(actual, reference)
    assert actual.item() == 1


@pytest.mark.parametrize(
    "specialize",
    [{}, {DIV16: NEVER, RANGE32: NEVER}, {DIV16: ASSUME, RANGE32: ASSUME}],
)
def test_annotated_tensor_matches_triton(specialize):
    x = torch.randn(128, device="cuda", dtype=torch.float64)
    out = torch.empty_like(x)
    launcher = make_launcher(
        scale,
        annotations={
            "x": Arg(type=tl.pointer_type(tl.float64), spec=specialize),
            "o": Arg(type=tl.pointer_type(tl.float64), spec=specialize),
            "s": Arg(type=tl.float64),
        },
        verify_annotation=True,
    )
    check_matches_triton(scale, launcher, (1,), (x, out, 128, 2.0, 128), 1)


def test_annotated_baked_arguments_compile_without_jit_state(monkeypatch):
    from triton.compiler import ASTSource, compile as triton_compile

    expected_out = torch.empty(1, device="cuda", dtype=torch.float64)
    actual = torch.empty_like(expected_out)
    expected = triton_compile(
        ASTSource(
            annotated_baked,
            {"x": "fp64", "BLOCK": "constexpr", "o": "*fp64", "bias": "i32"},
            {(1,): 128},
        )
    )
    expected[(1, 1, 1)](2.5, 128, expected_out, 7)

    def forbidden(*args, **kwargs):
        pytest.fail("intj entered mutable JITFunction compilation")

    monkeypatch.setattr(annotated_baked, "warmup", forbidden)
    monkeypatch.setattr(annotated_baked, "_do_compile", forbidden)
    caches = dict(annotated_baked.device_caches)
    launcher = make_launcher(
        annotated_baked,
        annotations={
            "x": Arg(type=tl.float64, value=2.5),
            "BLOCK": Arg(type=tl.int16, value=128),
            "bias": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
        },
        verify_annotation=True,
    )
    launch(launcher, (1,), actual, 7)
    torch.testing.assert_close(actual, expected_out)
    assert dict(annotated_baked.device_caches) == caches


@pytest.mark.parametrize(
    "annotation,values",
    [
        (Arg(), (None, False, True, 0, 1, 16, 17, 2**31, 2**63, 1.0)),
        (
            Arg(type=(tl.int32, tl.int64, tl.uint64), spec={ONE: NEVER, DIV16: NEVER}),
            (1, 2**31, 2**63),
        ),
        (Arg(type=tl.int32), (1, 16, 17)),
        (Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}), (1, 16, 17)),
        (Arg(type=tl.int32, spec={DIV16: ASSUME}), (16, 32)),
        (Arg(type=tl.int32, spec={ONE: ASSUME}), (1,)),
        (Arg(type=tl.int32, spec={ONE: NEVER, DIV16: ASSUME}), (16, 32)),
        (Arg(spec={ONE: ASSUME, DIV16: NEVER, RANGE32: NEVER}), (1, 1.0, None)),
        (
            Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            (None, False, True, 0, 1, 16, 17, 2**63),
        ),
        (_OnConstexpr(Arg()), (None, False, True, 0, 1, 0.0, -0.0, 1.0, 2**31, 2**63)),
        (_OnConstexpr(Arg(type=(tl.int8, tl.int64))), (-128, 127, 128, 2**32)),
        (_OnConstexpr(Arg(type=(tl.int8, tl.uint8))), (-128, 0, 127, 128, 255)),
        (
            _OnConstexpr(Arg(type=(tl.int1, tl.int32, tl.float64))),
            (False, 0, 0.0, True, 1, 1.0),
        ),
        (
            _OnConstexpr(Arg(type=tl.int64, power_of_two_or_zero=True)),
            (0, 1, -1, 2, -2, 2**32, -(2**32)),
        ),
    ],
)
def test_annotated_spec_key_is_never_coarser_than_triton(
    tmp_path, scalar_kernel, annotation, values
):
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input
    from triton.compiler import make_backend

    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    extra = {"x": annotation}
    params = call_layout(resolve_annotations(scalar_kernel, extra))
    backend = make_backend(current_target())
    launch = make_launcher(
        scalar_kernel,
        annotations=extra,
        verify_annotation=True,
    )
    module = module_of(launch)
    seen = {}
    for value in values:
        key, nparams = launch.__self__.spec_key(0, value)
        source = compiler_input(scalar_kernel, params, (value,), backend)
        assert seen.setdefault(key, source) == source, (
            "intj key collides for annotated ASTSource inputs"
        )
        assert nparams == sum(ty != "constexpr" for _, ty in source.signature)


@pytest.mark.parametrize(
    "specialize",
    [
        {},
        {DIV16: NEVER, RANGE32: NEVER},
        {DIV16: ASSUME, RANGE32: ASSUME},
        {RANGE32: ASSUME},
        {DIV16: NEVER, RANGE32: ASSUME},
        {DIV16: ASSUME, RANGE32: NEVER},
    ],
)
def test_annotated_pointer_spec_key_is_never_coarser_than_triton(
    pointer_kernel, specialize
):
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.specialization import call_layout, compiler_input
    from triton.compiler import make_backend

    base = torch.empty(16, device="cuda")
    large = torch.empty(2**29 + 8, device="cuda")
    extra = {"x": Arg(type=tl.pointer_type(tl.float32), spec=specialize)}
    params = call_layout(resolve_annotations(pointer_kernel, extra))
    backend = make_backend(current_target())
    launch = make_launcher(
        pointer_kernel,
        annotations=extra,
    )
    module = module_of(launch)
    seen = {}
    for value in (None, 0, base, base[1:], large, large[1:]):
        key, nparams = launch.__self__.spec_key(0, value)
        source = compiler_input(pointer_kernel, params, (value,), backend)
        assert seen.setdefault(key, source) == source, (
            "intj key collides for annotated ASTSource inputs"
        )
        assert nparams == 1


@pytest.mark.parametrize("key", [b"", b"\x00" * 8])
def test_annotated_cold_invariant_checks_final_compiler_input(power_kernel, key):
    from intj.annotation import resolve_annotations
    from intj.compiler import KernelCompiler
    from intj.specialization import call_layout

    def fake_load(jit_func, source, target, canonical_options):
        # stands in for Triton: this test checks identities, not binaries
        md = types.SimpleNamespace(
            num_ctas=1,
            launch_cooperative_grid=False,
            profile_scratch_size=0,
            warp_size=64,
            num_warps=4,
            shared=0,
        )
        src = types.SimpleNamespace(signature=dict(source.signature))
        return types.SimpleNamespace(metadata=md, src=src, function=0)

    params = call_layout(resolve_annotations(power_kernel, {"N": Arg()}))
    state = KernelCompiler(
        power_kernel, {}, compile_options.live_knobs(), params=params, load=fake_load
    )
    device = torch.cuda.current_device()
    state.compile_miss(key, 0, device, 1)
    state.compile_miss(key, 0, device, 1)
    with pytest.raises(RuntimeError, match="two annotated ASTSource inputs"):
        state.compile_miss(key, 0, device, True)
    state.seen.clear()
    state.compile_miss(key, 0, device, True)
    state.seen.clear()
    state.compile_miss(key, 0, device, "a")  # Object values enter the identity too.
    state.compile_miss(key, 0, device, "a")
    with pytest.raises(RuntimeError, match="two annotated ASTSource inputs"):
        state.compile_miss(key, 0, device, "b")


def _recording_input_launcher(kernel, annotation, *, no_gpu, monkeypatch):
    """Builds a launcher of `kernel` whose cache misses record the compiler input.

    `annotation` annotates parameter `x`.  Each miss appends `(key, source)` to
    the returned list, `source` being the ASTSource Triton would compile; with
    `no_gpu` nothing is compiled.

    Returns:
        A `(launcher, compiler_input, calls)` tuple: the launcher, a function
        mapping public arguments to their ASTSource, and the list of recorded
        misses.
    """
    from intj.backend import current_target
    from intj.compiler import KernelCompiler
    from intj.specialization import compiler_input
    from triton.backends.compiler import GPUTarget
    from triton.compiler import make_backend

    monkeypatch.setattr("intj.render.module._LOADED", {})
    native = make_launcher(
        kernel,
        annotations={"x": annotation},
        no_gpu=no_gpu,
        verify_annotation=True,
    )
    module = _launcher_module(native)
    # Use the placed, resolved annotations.
    from intj.render.module import _LOADED

    params = next(key.params for key, value in _LOADED.items() if value is module)
    backend = make_backend(
        GPUTarget("hip", "gfx942", 64) if no_gpu else current_target()
    )
    state = native.__self__._compile_state
    assert isinstance(state, KernelCompiler)
    real_compile = state.compile_miss
    calls = []

    def input_of(*args):
        return compiler_input(kernel, params, args, backend)

    def record(key, slots, device, *args):
        source = input_of(*args)
        result = real_compile(key, slots, device, *args)
        calls.append((key, source))
        return result

    override_compile(native, record)
    return native, input_of, calls


@pytest.mark.parametrize("no_gpu", [True, False], ids=["host", "gpu"])
@pytest.mark.parametrize(
    "annotation,groups,field",
    [
        pytest.param(
            Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            ((2, 3), (2**31, 2**31 + 1), (2**63, 2**63 + 1)),
            "signature",
            id="ordinary-descriptor",
        ),
        pytest.param(Arg(type=tl.int32), ((1, 1), (2, 3)), "signature", id="equal-one"),
        pytest.param(
            Arg(type=tl.int32),
            ((16, 32), (17, 33)),
            "attrs",
            id="scalar-alignment",
        ),
        pytest.param(
            _OnConstexpr(Arg()),
            ((False, False), (0, 0), (0.0, 0.0)),
            "constants",
            id="constexpr-descriptor",
        ),
        pytest.param(
            _OnConstexpr(Arg(type=tl.float64)),
            ((0.0, 0.0), (-0.0, -0.0)),
            "constants",
            id="float64-sign",
        ),
        *[
            pytest.param(
                _OnConstexpr(Arg(type=getattr(tl, f"int{width}"))),
                ((1, 1), (2, 2)),
                "constants",
                id=f"payload-{width}",
            )
            for width in (8, 16, 32, 64)
        ],
        pytest.param(
            _OnConstexpr(Arg(type=tl.int64, power_of_two_or_zero=True)),
            ((0, 0), (1, 1), (-1, -1), (2, 2)),
            "constants",
            id="power-payload",
        ),
    ],
)
def test_runtime_compiler_input_invariant(
    tmp_path,
    scalar_kernel,
    monkeypatch,
    no_gpu,
    annotation,
    groups,
    field,
):
    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, monkeypatch=monkeypatch
    )
    controls = (0, 0, 1)
    saved = {}
    for group_index, group in enumerate(groups):
        for value in group:
            source = compiler_input(value)
            blob, slots = native.__self__.spec_key(0, value)
            assert slots == sum(ty != "constexpr" for _, ty in source.signature)
            assert native(*controls, value) is None
            assert saved.setdefault(blob, source) == source, (
                "cached key has different CompilerInput"
            )
            assert len(calls) == group_index + 1, (
                "distinct CompilerInput must cause a miss"
            )
            assert calls[-1] == (blob, source), (
                "cache hit must retain its CompilerInput"
            )
    assert len({getattr(source, field) for _, source in calls}) == len(groups)
    # Revisit the first entry after all distinct inputs have been installed.
    assert native(*controls, groups[0][0]) is None
    assert len(calls) == len(groups)


@pytest.mark.parametrize(
    "fact",
    [
        "dtype",
        "alignment",
        # only a backend with pointer_range splits on the 2 GiB storage bound
        pytest.param("range", marks=needs_pointer_range),
    ],
)
def test_runtime_pointer_compiler_input_invariant(
    tmp_path, pointer_kernel, monkeypatch, fact
):
    from triton import knobs

    # Keep the range expectation independent of the caller's environment.
    monkeypatch.setattr(knobs.amd, "use_buffer_ops", True)
    base = torch.empty(16, device="cuda")
    if fact == "dtype":
        groups = ((base, base[4:]), (base.to(torch.int32), base.to(torch.int32)))
        field = "signature"
    elif fact == "alignment":
        groups = ((base, base[4:]), (base[1:], base[2:]))
        field = "attrs"
    else:
        large = torch.empty(2**29, device="cuda")
        groups = ((base, base[4:]), (large[:4], large[4:8]))
        field = "attrs"
    test_runtime_compiler_input_invariant(
        tmp_path, pointer_kernel, monkeypatch, False, Arg(), groups, field
    )


def _attrs_for_backend(attrs, no_gpu):
    """Drops `tt.pointer_range` where the launcher's backend does not specialize on it.

    An assumed `RANGE32` is parsed by the triton backend itself, and
    one without `pointer_range` (NVIDIA) does not know the `S` descriptor: the
    annotation is accepted and contributes no attribute. A path left with no
    attributes is omitted, as `compiler_input` omits it.

    `no_gpu` launchers are keyed against the gfx942 target
    `_recording_input_launcher` pins, so they always carry it.
    """
    if no_gpu or POINTER_RANGE:
        return attrs
    kept = (
        (path, tuple(a for a in parsed if a[0] != "tt.pointer_range"))
        for path, parsed in attrs
    )
    return tuple((path, parsed) for path, parsed in kept if parsed)


@pytest.mark.parametrize("no_gpu", [True, False], ids=["host", "gpu"])
@pytest.mark.parametrize(
    "annotation,values,signature,constants,attrs",
    [
        (Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}), (7, 9), "i32", (), ()),
        (Arg(type=tl.float64), (1.25, 2.5), "fp64", (), ()),
        (
            Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: ASSUME, RANGE32: ASSUME}
            ),
            (None, 0),
            "*fp32",
            (),
            (((0,), (("tt.divisibility", 16), ("tt.pointer_range", 32))),),
        ),
        (
            _OnConstexpr(Arg(type=None)),
            (None, None),
            "constexpr",
            (((0,), ("none",)),),
            (),
        ),
    ],
)
def test_device_only_key_compiler_input_invariant(
    tmp_path,
    scalar_kernel,
    monkeypatch,
    no_gpu,
    annotation,
    values,
    signature,
    constants,
    attrs,
):
    """A key holding only the device byte compiles once, with the declared input."""
    from intj.specialization import CompilerInput

    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, monkeypatch=monkeypatch
    )
    expected = CompilerInput(
        (("x", signature),), constants, _attrs_for_backend(attrs, no_gpu), ()
    )
    for value in values:
        assert native(0, 0, 1, value) is None
        # every accepted call, the hit included
        assert compiler_input(value) == calls[0][1] == expected
        assert calls == [(bytes(8), expected)]
    if no_gpu:  # any ordinal is a host device: each keys apart, 256 is refused
        for device in (1, 255):
            assert native(device, 0, 1, values[0]) is None
        assert [key for key, _ in calls] == [
            bytes(8),
            b"\x01" + bytes(7),
            b"\xff" + bytes(7),
        ]
        with pytest.raises(TypeError, match="device"):
            native(256, 0, 1, values[0])


@pytest.mark.parametrize(
    "nparams,nconstexpr", [(1, 0), (1, 1), (6, 0), (7, 0), (8, 0), (7, 2), (8, 3)]
)
def test_spec_key_layout_and_call_indexes(tmp_path, nparams, nconstexpr):
    """The 7/8 parameter cases straddle the device byte's word boundary."""
    import importlib.util

    from intj.annotation import resolve_annotations
    from intj.specialization import call_layout, key_layout

    names = [f"p{i}" for i in range(nparams)]
    cxnames = [f"C{i}" for i in range(nconstexpr)]
    sig = ", ".join(names + [f"{c}: tl.constexpr" for c in cxnames])
    # on disk, not exec'd: @triton.jit calls inspect.getsourcelines on it
    path = tmp_path / f"k_{nparams}_{nconstexpr}.py"
    path.write_text(
        f"import triton\nimport triton.language as tl\n\n\n@triton.jit\ndef k({sig}):\n    pass\n"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    layout = key_layout(call_layout(resolve_annotations(module.k, None)))
    params, device_offset, nwords = layout.params, layout.device_offset, layout.nwords

    assert [p.name for p in params] == names + cxnames
    assert [p.index for p in params] == list(range(nparams + nconstexpr))
    assert [p.call_index for p in params] == list(range(nparams + nconstexpr))
    assert [p.annotation.key_fields[0].offset for p in params[:nparams]] == [
        8 * nconstexpr + i for i in range(nparams)
    ]
    assert [p.annotation.key_fields[0].offset for p in params[nparams:]] == [
        8 * i for i in range(nconstexpr)
    ]
    assert device_offset == 8 * nconstexpr + nparams + nconstexpr
    assert nwords == (device_offset + 8) // 8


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


def test_package_version_has_one_source():
    data = tomllib.loads(pathlib.Path("pyproject.toml").read_text())
    assert "version" not in data["project"]
    assert data["project"]["dynamic"] == ["version"]
    assert data["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "intj._version.__version__"
    }
    assert intj.__version__ == "0.1.0"


def test_render_key_tracks_the_cxx_compiler(scalar_kernel, monkeypatch):
    keys = []

    class Captured(Exception):
        pass

    def capture(key, *rest):
        keys.append(key)
        raise Captured

    monkeypatch.setattr(render_module, "_LOADED", {})
    monkeypatch.setattr(render_module, "load", capture)
    with pytest.raises(Captured):
        module_of(make_launcher(scalar_kernel, no_gpu=True))
    assert len(keys) == 1
    assert keys[0].compiler == compiler_identity("c++")
    assert keys[0].intj_sources == render_module.intj_sources()
    assert "-fvisibility=hidden" in keys[0].build_flags
    # the block layout the launch path's measurements rely on is keyed too
    assert "-freorder-blocks-algorithm=simple" in keys[0].build_flags


_GRID_CPP = (
    Step("declare", Operand("temp", 0), a=Operand("int", 1)),
    Step("grid_output", a=Operand("temp", 0)),
)


@pytest.mark.parametrize(
    "differing",
    [
        {"nwords": 5},
        {"dynamic": (DynamicSlot("num_warps", 8, 16, 0),)},
        {"cache_key": "d"},
        {"grid_cpp": (Step("grid_output", a=Operand("int", 2)),)},
    ],
)
def test_value_types_compare_hash_and_serialize(differing):
    """A `RenderKey` carries only immutable fields, so it behaves as a value.

    A list field anywhere in it would compare fine and raise on hash().
    """
    build = functools.partial(_make_render_key, grid_cpp=_GRID_CPP)
    one, same, other = build(), build(), build(**differing)
    assert one == same and one != other
    assert hash(one) == hash(same) and hash(one) != hash(other)
    assert len({one: 1, same: 2, other: 3}) == 2
    dump = lambda v: json.dumps(dataclasses.asdict(v), sort_keys=True)  # noqa: E731
    assert dump(one) == dump(same) and dump(one) != dump(other)


def test_render_key_digest_tracks_every_field():
    key = _make_render_key()
    for field in dataclasses.fields(key):
        value = getattr(key, field.name)
        if isinstance(value, bool):
            changed = not value
        elif isinstance(value, str):
            changed = "zz"
        elif isinstance(value, int):
            changed = value + 1
        elif isinstance(value, tuple):
            changed = value + ("zz",)
        else:
            changed = (1, 2)
        assert (
            dataclasses.replace(key, **{field.name: changed}).digest() != key.digest()
        ), field.name


def test_free_threaded_build_changes_module_digest():
    key = _make_render_key()
    assert dataclasses.replace(key, free_threaded=True).digest() != key.digest()


def test_render_rejects_mismatched_free_threaded_headers(tmp_path, capfd):
    key = _make_render_key(
        python_version=sys.version_info[:3],
        free_threaded=not bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    )
    with pytest.raises(subprocess.CalledProcessError):
        build(tmp_path / "m.so", key)
    assert (
        "intj: compiling against headers of the wrong GIL build"
        in capfd.readouterr().err
    )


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


def test_block_dim_zero_is_refused():
    """block_dim 0 marks an empty slot in intj's map; storing one would hide it."""
    launch = make_launcher(keyed_store, no_gpu=True)
    override_compile(launch, lambda key, nparams, *_: (0, 0, 0, nparams))
    with pytest.raises(ValueError, match="block_dim 0"):
        launch(0, 0, 1, 0, 1)


def test_records_survive_rehash():
    """Records live in the slots, so every growth moves them."""
    launch = make_launcher(keyed_store, no_gpu=True)
    compiled = []

    def compile_key(key, nparams, device, x, k):
        compiled.append(k)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for _ in range(2):
        for k in range(100):
            launch(0, 0, 1, 0, k)
    assert compiled == list(range(100))


def test_one_word_map_survives_rehash():
    """INTJ_NWORDS 1 is its own map instantiation; grow it past its 8 slots."""
    launch = make_launcher(
        keyed_store,
        no_gpu=True,
        annotations={"K": Arg(type=tl.int8)},
    )
    so = pathlib.Path(str(module_of(launch).__file__))
    stem = so.name.split(".")[0]
    (source,) = [
        so.with_name(stem + ext)
        for ext in (".c", ".cpp")
        if so.with_name(stem + ext).exists()
    ]
    assert "#define INTJ_NWORDS 1\n" in source.read_text()
    compiled = []

    def compile_key(key, nparams, device, x, k):
        compiled.append(k)
        return 0, 1, 0, nparams

    override_compile(launch, compile_key)
    for _ in range(2):
        for k in range(20):
            launch(0, 0, 1, 0, k)
    assert compiled == list(range(20))


def test_refuses_non_jit_function():
    with pytest.raises(UnsupportedKernel):
        make_launcher(lambda: None).__self__.check()


def test_importing_intj_imports_neither_triton_nor_torch():
    """Every module reaches them through `intj._imports`, on first use."""
    code = (
        "import sys, intj, intj.grid, intj.tools.cpp_detect; "
        "print(sorted({'triton', 'torch'} & set(sys.modules)))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).parents[1])},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "[]"


@pytest.mark.parametrize("version", [None, "3.6.0"])
def test_launcher_requires_triton_extra(monkeypatch, version):
    installed = types.ModuleType("triton")
    setattr(installed, "__version__", version)
    monkeypatch.setitem(sys.modules, "triton", installed if version else None)
    monkeypatch.setattr("intj._imports.triton", None)  # forget the cached import
    find = intj._imports._find_triton  # and the cached lookup, for this test only
    monkeypatch.setattr(
        intj._imports,
        "_find_triton",
        functools.lru_cache(maxsize=None)(find.__wrapped__),
    )

    found = "" if version is None else f" (found {version})"
    with pytest.raises(UnsupportedKernel) as excinfo:
        make_launcher(object()).__self__.check()
    assert str(excinfo.value) == (
        f"intj: Triton >=3.7 is required; install `intj[launcher]`{found}"
    )
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError) == (version is None)


def test_refuses_kernel_reading_globals():
    with pytest.raises(UnsupportedKernel, match="global variable"):
        make_launcher(uses_global).__self__.check()


_HINTED_STORE = """
import typing
from typing import Optional, Union
import torch
import triton
import triton.language as tl

@triton.jit
def scale(v: Optional[tl.tensor], n):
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
def test_optional_and_union_hints_compile_and_launch(tmp_path, future):
    """Triton's own walk refuses these hints; intj compiles and launches past them.

    The hinted helper `scale` compiles from its own hint-free view too.
    """
    source = future + _HINTED_STORE.format(
        o="Optional[torch.Tensor]", x="typing.Union[None, tl.tensor]"
    )
    module = _module_from_source(tmp_path / "hinted_store.py", source)
    kernel = module.hinted_store
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch = make_launcher(kernel)
    launch(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)
    # intj walked and compiled its own views
    assert kernel.hash is None and module.scale.hash is None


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
    """A JIT function passed as a value is the user's object, as in Triton.

    Both compile to one Triton hash, so in a cold cache whichever compiles first
    decides the binary for both: each must store 1, in either order.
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
    assert compiled["intj"].hash == compiled["triton"].hash


_QUALIFIED_STORE = """
import types
from typing import Optional
import triton
import triton.language as tl

@triton.jit
def _scale(v: Optional[tl.tensor], n{default}):
    return v * n

cfg = types.ModuleType("cfg")
cfg.scale = _scale

@triton.jit
def qualified_store(o, x, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(o + i, cfg.scale(tl.load(x + i){n}))
"""


@pytest.mark.parametrize("default", [False, True], ids=["no-default", "default"])
def test_a_module_qualified_hinted_helper_compiles_from_its_view(tmp_path, default):
    """`cfg.scale(...)` compiles from the intj view the check walked.

    The user's helper is neither walked nor compiled: no hash, no globals.
    """
    source = _QUALIFIED_STORE.format(
        default="=3" if default else "", n="" if default else ", n"
    )
    module = _module_from_source(tmp_path / "qualified_store.py", source)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch = make_launcher(module.qualified_store)
    launch(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)
    assert module.qualified_store.hash is None
    assert module._scale.hash is None and module._scale.used_global_vals == {}


_LATE_STORE = """
import types
from typing import Optional
import triton
import triton.language as tl

@triton.jit
def _scale(v{hint}):
    return v * {factor}

cfg = types.ModuleType("cfg")
cfg.scale = _scale

@triton.jit
def late_store(o, x, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(o + i, getattr(cfg, "scale")(tl.load(x + i)))
"""


def test_a_callee_the_check_never_walked_compiles_as_triton_compiles_it(
    tmp_path, monkeypatch
):
    """Only a function the check walked compiles through its intj view.

    `getattr(cfg, "scale")` hides the helper from both walks, so it compiles
    as native Triton compiles it. Hinted, that fails and caches nothing for the
    same source with another helper. Unhinted, it compiles under an intj
    identity that names the helper, which Triton's own identity does not.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    hinted = _module_from_source(
        tmp_path / "hinted" / "late_store.py",
        _LATE_STORE.format(hint=": Optional[tl.tensor]", factor=2),
    )
    with pytest.raises(Exception) as failure:
        make_launcher(hinted.late_store)(*_gpu_controls(), torch.empty_like(x), x, 16)
    causes, error = [], failure.value
    while error is not None:  # Triton's CompilationError chains the NameError
        causes.append(str(error))
        error = error.__cause__ or error.__context__
    assert any("Optional" in cause for cause in causes), causes
    assert hinted._scale.hash is None
    plain = _module_from_source(
        tmp_path / "plain" / "late_store.py", _LATE_STORE.format(hint="", factor=5)
    )
    ours, theirs = torch.empty_like(x), torch.empty_like(x)
    launch = make_launcher(plain.late_store, return_compiled=True)
    compiled = launch(*_gpu_controls(), ours, x, 16)
    native = plain.late_store[(1,)](theirs, x, 16)
    torch.cuda.synchronize()
    torch.testing.assert_close(ours, x * 5)
    torch.testing.assert_close(theirs, x * 5)
    assert compiled.hash != native.hash


_LATE_RETURN = """
import types
import typing
import triton
import triton.language as tl

BAD_GLOBAL = tl.constexpr(7)

@triton.jit
def hidden(v) -> typing.Optional[tl.tensor]:
    return v + BAD_GLOBAL

@triton.jit
def plain(v):
    return v * 5

config = types.ModuleType("config")
config.helper = {helper}

@triton.jit
def late_return_store(out):
    tl.store(out, getattr(config, "helper")(3))
"""


@pytest.mark.parametrize("first", ["native", "intj"])
def test_a_callee_selected_by_codegen_is_validated_before_the_cache_lookup(
    tmp_path, monkeypatch, first
):
    """`getattr(config, "helper")` is chosen by codegen, after the check's walk.

    intj runs the frontend before Triton looks up its disk cache. The hidden
    helper (an Optional return hint, a global) is refused, as native Triton
    refuses it cold, whatever binary the cache holds for the same source. The
    plain helper compiles under an identity that names it.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "h").mkdir()
    (tmp_path / "p").mkdir()
    hidden = _module_from_source(
        tmp_path / "h" / "late_return_store.py", _LATE_RETURN.format(helper="hidden")
    )
    plain = _module_from_source(
        tmp_path / "p" / "late_return_store.py", _LATE_RETURN.format(helper="plain")
    )
    ours = torch.zeros(1, dtype=torch.int32, device="cuda")
    theirs = torch.zeros(1, dtype=torch.int32, device="cuda")

    def refused():
        launch = make_launcher(hidden.late_return_store)
        for _ in range(2):  # fresh and repeated
            with pytest.raises(Exception):
                launch(*_gpu_controls(), ours)
        torch.cuda.synchronize()
        assert ours.item() == 0

    if first == "native":
        native = plain.late_return_store[(1,)](theirs)
        refused()
    else:
        refused()
        native = plain.late_return_store[(1,)](theirs)
    compiled = make_launcher(plain.late_return_store, return_compiled=True)(
        *_gpu_controls(), ours
    )
    torch.cuda.synchronize()
    assert (theirs.item(), ours.item()) == (15, 15)
    assert compiled.hash != native.hash  # intj's identity names the helper


_ATTRIBUTE_STORE = """
import types
from typing import Optional
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = tl.constexpr({value})

@triton.jit
def helper(v: Optional[tl.tensor]):
    return v + cfg.G

@triton.jit
def attribute_store(out):
    tl.store(out, helper(3))
"""


def test_a_module_attribute_a_walked_helper_reads_is_in_its_identity(
    tmp_path, monkeypatch
):
    """`cfg.G` is a global of `cfg`: refused by default, and part of the identity.

    The two values share every other byte of source, so in one cache each must
    still get its own binary.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    for value, expected in ((7, 10), (29, 32)):
        (tmp_path / str(value)).mkdir()
        module = _module_from_source(
            tmp_path / str(value) / "attribute_store.py",
            _ATTRIBUTE_STORE.format(value=value),
        )
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            make_launcher(module.attribute_store).__self__.check()
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        launch = make_launcher(module.attribute_store, assume_constant_globals=True)
        launch(*_gpu_controls(), out)
        torch.cuda.synchronize()
        assert out.item() == expected


_SELECTED = """
import types
import typing
import triton
import triton.language as tl

@triton.jit
def _scale(v){ret}:
    return v * 5

cfg = types.ModuleType("cfg")
cfg.scale = _scale

@triton.jit
def aliased_store(out):
    local_cfg: tl.constexpr = cfg
    tl.store(out, local_cfg.scale(3))

@triton.jit
def passed_store(out, FN: tl.constexpr):
    tl.store(out, FN(3))
"""


@pytest.mark.parametrize("form", ["local-alias", "constexpr-argument"])
def test_callees_selected_by_codegen_are_checked_as_triton_checks_them(tmp_path, form):
    """A local alias and a constexpr argument: a hinted helper is refused, a plain one runs."""
    (tmp_path / "h").mkdir()
    (tmp_path / "p").mkdir()
    hinted = _module_from_source(
        tmp_path / "h" / "selected.py",
        _SELECTED.format(ret=" -> typing.Optional[tl.tensor]"),
    )
    plain = _module_from_source(
        tmp_path / "p" / "selected.py", _SELECTED.format(ret="")
    )
    for module, refused in ((hinted, True), (plain, False)):
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        if form == "local-alias":
            call = lambda: make_launcher(module.aliased_store)(*_gpu_controls(), out)
        else:
            call = lambda: make_launcher(module.passed_store)(
                *_gpu_controls(), out, module._scale
            )
        if refused:
            with pytest.raises(Exception):
                call()
        else:
            call()
            torch.cuda.synchronize()
            assert out.item() == 15


def _same_file_modules(tmp_path, source, count=2):
    """Imports `source` `count` times from one file: one source and location, separate objects."""
    return [
        _module_from_source(tmp_path / "same_source.py", source) for _ in range(count)
    ]


def _stored(launch_kernel, cache, monkeypatch, *args):
    """Launches through a fresh launcher with `cache` as Triton's cache: (value, hash)."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = launch_kernel(*_gpu_controls(), out, *args)
    torch.cuda.synchronize()
    return out.item(), compiled.hash


def _one_cache_then_cold(tmp_path, monkeypatch, launches, expected, first):
    """Runs each launch in one shared cache, `first` first, then each in a cold cache.

    Each must store its expected value and build the binary a cold cache builds,
    and no two may share a binary.
    """
    order = (first, *(i for i in range(len(launches)) if i != first))
    warm = {i: _stored(launches[i], tmp_path / "shared", monkeypatch) for i in order}
    for i, launch_kernel in enumerate(launches):
        assert warm[i][0] == expected[i], (i, warm)
        assert _stored(launch_kernel, tmp_path / f"cold{i}", monkeypatch) == warm[i]
    assert len({digest for _, digest in warm.values()}) == len(launches)


_BINDINGS = """
import types
import triton
import triton.language as tl

@triton.jit
def add1(v):
    return v + 1

@triton.jit
def mul5(v):
    return v * 5

def make(noinline):
    @triton.jit(noinline=noinline)
    def helper(v):
        return v * 5
    return helper

cfg = types.ModuleType("cfg")

@triton.jit
def bound_store(out):
    tl.store(out, getattr(cfg, "FIRST")(getattr(cfg, "SECOND")(3)))

@triton.jit
def late_store(out):
    tl.store(out, getattr(cfg, "helper")(3))
"""


@pytest.mark.parametrize("first", [0, 1])
def test_each_callee_codegen_binds_is_in_the_identity(tmp_path, monkeypatch, first):
    """`FIRST(SECOND(3))` through `getattr`, bound both ways in two imports of one file.

    The source, its location and the set of callees agree; only which call
    selects which callee differs. In one cache, in either order, each binding
    gets the binary a cold cache builds for it.
    """
    modules = _same_file_modules(tmp_path, _BINDINGS)
    for module, (one, two) in zip(modules, (("add1", "mul5"), ("mul5", "add1"))):
        module.cfg.FIRST, module.cfg.SECOND = getattr(module, one), getattr(module, two)
    launches = [
        lambda *a, m=m: make_launcher(m.bound_store, return_compiled=True)(*a)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [16, 20], first)


@pytest.mark.parametrize("first", [0, 1])
def test_a_late_callee_s_noinline_is_in_the_identity(tmp_path, monkeypatch, first):
    """The same helper source, inlined or `noinline`: one binary each."""
    modules = _same_file_modules(tmp_path, _BINDINGS)
    for module, noinline in zip(modules, (False, True)):
        module.cfg.helper = module.make(noinline)
    launches = [
        lambda *a, m=m: make_launcher(m.late_store, return_compiled=True)(*a)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [15, 15], first)


_GLOBAL_READS = """
import os
import types
from typing import Optional
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))

@triton.jit
def hinted_helper(v: Optional[tl.tensor]):
    return v + cfg.G

@triton.jit
def walked_store(out):
    tl.store(out, hinted_helper(3))

@triton.jit
def getattr_store(out):
    tl.store(out, 3 + getattr(cfg, "G"))

@triton.jit
def alias_store(out):
    local_cfg: tl.constexpr = cfg
    tl.store(out, 3 + local_cfg.G)

@triton.jit
def defaulted(v, n: tl.constexpr = cfg.G):
    return v + n

@triton.jit
def default_store(out):
    tl.store(out, defaulted(3))
"""

_TUPLE_READ = """
from typing import Optional
import triton
import triton.language as tl

TABLE = (0,)

@triton.constexpr_function
def pick(i):
    return TABLE[i]

@triton.jit
def tuple_helper(v: Optional[tl.tensor]):
    return v + pick(0)

@triton.jit
def tuple_store(out):
    tl.store(out, tuple_helper(3))
"""


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize(
    "store,promise",
    [
        ("walked_store", True),
        ("getattr_store", True),
        ("alias_store", True),
        ("default_store", False),
        ("tuple_store", True),
    ],
)
def test_each_global_value_codegen_reads_is_in_the_identity(
    tmp_path, monkeypatch, store, promise, first
):
    """Two imports of one file differ only in a global's value (7 or 29).

    A plain `cfg.G` a walked hinted helper reads, `getattr(cfg, "G")`, a local
    module alias, a callee's default (`n=cfg.G`, bound when the `def` ran) and
    a tuple a constexpr function reads: each value is baked into the IR, so
    each gets its own binary.
    """
    if store == "tuple_store":
        if not hasattr(triton, "constexpr_function"):
            pytest.skip("this Triton has no constexpr_function")
        modules = _same_file_modules(tmp_path, _TUPLE_READ)
        for module, value in zip(modules, (1, 3)):
            setattr(module, "TABLE", (value,))
        expected = [4, 6]
    else:
        modules = []
        for value in (7, 29):  # a default is bound when its `def` runs
            monkeypatch.setenv("INTJ_TEST_G", str(value))
            modules += _same_file_modules(tmp_path, _GLOBAL_READS, count=1)
            modules[-1].cfg.G = value
        expected = [10, 32]
    launches = [
        lambda *a, m=m: make_launcher(
            getattr(m, store), assume_constant_globals=promise, return_compiled=True
        )(*a)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, expected, first)


@pytest.mark.parametrize("store", ["getattr_store", "alias_store"])
def test_a_module_read_the_check_cannot_see_is_refused_when_codegen_makes_it(
    tmp_path, store
):
    """`getattr(cfg, "G")` and an alias of `cfg` hide the read from the walk.

    Codegen makes it, and meets the global policy there: refused, every time.
    """
    (module,) = _same_file_modules(tmp_path, _GLOBAL_READS, count=1)
    module.cfg.G = 7
    launch = make_launcher(getattr(module, store))
    launch.__self__.check()  # the GPU-free walk cannot see it
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"cfg\.G"):
            launch(*_gpu_controls(), out)
    torch.cuda.synchronize()
    assert out.item() == 0


_DEFAULTS = """
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.DT = tl.int32

@triton.jit
def cast_triton(v, dt: tl.constexpr = tl.int32):
    return v.to(dt)

@triton.jit
def cast_user(v, dt: tl.constexpr = cfg.DT):
    return v.to(dt)

@triton.jit
def triton_default_store(out):
    tl.store(out, cast_triton(tl.full((), 3, tl.float32)))

@triton.jit
def user_default_store(out):
    tl.store(out, cast_user(tl.full((), 3, tl.float32)))
"""


def test_only_a_default_triton_s_key_misses_gets_intj_s_identity(tmp_path):
    """`dt=tl.int32` is keyed by Triton's version: Triton's identity and binary.

    `dt=cfg.DT` was bound from another module when the `def` ran, which
    Triton's key, reading the text, misses: intj's own identity.
    """
    (module,) = _same_file_modules(tmp_path, _DEFAULTS, count=1)
    for store, shared in (
        ("triton_default_store", True),
        ("user_default_store", False),
    ):
        ours = torch.zeros(1, dtype=torch.int32, device="cuda")
        theirs = torch.zeros(1, dtype=torch.int32, device="cuda")
        compiled = make_launcher(getattr(module, store), return_compiled=True)(
            *_gpu_controls(), ours
        )
        native = getattr(module, store)[(1,)](theirs)
        torch.cuda.synchronize()
        assert (ours.item(), theirs.item()) == (3, 3)
        assert (compiled.hash == native.hash) == shared, store


_READ_FORMS = """
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))
twin = types.ModuleType("cfg")  # another module with the same __name__
twin.G = 0

@triton.jit
def hasattr_store(out):
    tl.store(out, 1 if hasattr(cfg, "FLAG") else 2)

@triton.jit
def selected_callable_store(out):
    tl.store(out, getattr(cfg, "FN")(3))

@triton.jit
def builtin_selector_store(out):
    tl.store(out, cfg.OP(tl.full((), 2.0, tl.float32)))

@triton.jit
def two_owners_store(out):
    tl.store(out, getattr(cfg, "G") + len(getattr(twin, "G")))
"""

_IMPORTED_GETATTR = """
import os
import types
from builtins import getattr
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))

@triton.jit
def imported_getattr_store(out):
    tl.store(out, getattr(cfg, "G"))
"""


def _two_imports(tmp_path, monkeypatch, source, values):
    """Imports `source` once per value of `INTJ_TEST_G`, from one file."""
    modules = []
    for value in values:
        monkeypatch.setenv("INTJ_TEST_G", str(value))
        modules += _same_file_modules(tmp_path, source, count=1)
    return modules


def test_an_imported_getattr_is_a_read_like_the_builtin(tmp_path, monkeypatch):
    """`from builtins import getattr` binds the builtin in the kernel's globals.

    Codegen calls the same function, so the read meets the same policy: refused
    by default, and under the promise each value gets its own binary.
    """
    modules = _two_imports(tmp_path, monkeypatch, _IMPORTED_GETATTR, (4, 5))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(UnsupportedKernel, match=r"cfg\.G"):
        make_launcher(modules[0].imported_getattr_store)(*_gpu_controls(), out)
    for first in (0, 1):
        launches = [
            lambda *a, m=m: make_launcher(
                m.imported_getattr_store,
                assume_constant_globals=True,
                return_compiled=True,
            )(*a)
            for m in modules
        ]
        _one_cache_then_cold(
            tmp_path / str(first), monkeypatch, launches, [4, 5], first
        )


@pytest.mark.parametrize("first", [0, 1])
def test_hasattr_on_a_module_is_a_read(tmp_path, monkeypatch, first):
    """`hasattr(cfg, "FLAG")` reads the module: refused by default, keyed under the promise."""
    modules = _same_file_modules(tmp_path, _READ_FORMS)
    modules[0].cfg.FLAG = True
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(UnsupportedKernel, match=r"cfg\.FLAG"):
        make_launcher(modules[0].hasattr_store)(*_gpu_controls(), out)
    launches = [
        lambda *a, m=m: make_launcher(
            m.hasattr_store, assume_constant_globals=True, return_compiled=True
        )(*a)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [1, 2], first)


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("store", ["selected_callable_store", "builtin_selector_store"])
def test_a_selector_codegen_reads_is_in_the_identity(
    tmp_path, monkeypatch, store, first
):
    """A module attribute selecting a function: a Python callable `getattr` returns
    and codegen calls, or `cfg.OP` bound to `tl.exp` or `tl.log`.

    Triton lets functions through as no global, so neither is refused; codegen
    bakes each choice into the IR, so each gets its own binary.
    """
    modules = _same_file_modules(tmp_path, _READ_FORMS)
    if store == "selected_callable_store":
        modules[0].cfg.FN, modules[1].cfg.FN = (lambda v: v + 1), (lambda v: v * 5)
        expected = [4, 15]
        dtype = torch.int32
    else:
        modules[0].cfg.OP, modules[1].cfg.OP = tl.exp, tl.log
        expected = [7.38905609893065, 0.6931471805599453]
        dtype = torch.float32
    order = (first, 1 - first)
    warm = {}
    for i in order:
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "shared"))
        out = torch.zeros(1, dtype=dtype, device="cuda")
        compiled = make_launcher(getattr(modules[i], store), return_compiled=True)(
            *_gpu_controls(), out
        )
        torch.cuda.synchronize()
        warm[i] = (out.item(), compiled.hash)
    for i in (0, 1):
        assert warm[i][0] == pytest.approx(expected[i], rel=1e-5), (i, warm)
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / f"cold{i}"))
        compiled = make_launcher(getattr(modules[i], store), return_compiled=True)(
            *_gpu_controls(), torch.zeros(1, dtype=dtype, device="cuda")
        )
        assert compiled.hash == warm[i][1]
    assert warm[0][1] != warm[1][1]


def test_each_module_owner_meets_the_policy_on_its_own(tmp_path):
    """Two modules named `cfg`: one's scalar does not stand in for the other's list."""
    (module,) = _same_file_modules(tmp_path, _READ_FORMS, count=1)
    module.cfg.G, module.twin.G = 1, [1, 2]
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(UnsupportedKernel, match=r"cfg\.G holds a list"):
        make_launcher(module.two_owners_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )


_CONSTEXPR_CALLEE = """
import triton
import triton.language as tl

def make(noinline):
    @triton.jit(noinline=noinline)
    def helper(v):
        return v * 5
    return helper

inlined, outlined = make(False), make(True)

@triton.jit
def passed_store(out, FN: tl.constexpr):
    tl.store(out, FN(3))
"""


def test_a_constexpr_callee_s_noinline_is_in_the_launcher_key(tmp_path):
    """One launcher, the same helper source inlined then `noinline`: two specializations.

    The inlined one keeps Triton's identity, and so its binary.
    """
    (module,) = _same_file_modules(tmp_path, _CONSTEXPR_CALLEE, count=1)
    launch = make_launcher(module.passed_store, return_compiled=True)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    inlined = launch(*_gpu_controls(), out, module.inlined)
    outlined = launch(*_gpu_controls(), out, module.outlined)
    keys = {
        launch.__self__.spec_key(torch.cuda.current_device(), out, fn)[0]
        for fn in (module.inlined, module.outlined)
    }
    native = module.passed_store[(1,)](out, module.inlined)
    torch.cuda.synchronize()
    assert out.item() == 15
    assert len(keys) == 2
    assert inlined.hash != outlined.hash
    assert inlined.hash == native.hash


@pytest.mark.parametrize("first", [0, 1])
def test_a_constexpr_callee_s_noinline_is_in_the_identity(tmp_path, monkeypatch, first):
    """The two helpers through separate launchers in one cache, in either order."""
    (module,) = _same_file_modules(tmp_path, _CONSTEXPR_CALLEE, count=1)
    launches = [
        lambda *a, fn=fn: make_launcher(module.passed_store, return_compiled=True)(
            *a, fn
        )
        for fn in (module.inlined, module.outlined)
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [15, 15], first)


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
    (module,) = _two_imports(tmp_path, monkeypatch, _GETATTR_DEFAULTS, (7,))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    make_launcher(getattr(module, f"{form}_store"))(*_gpu_controls(), out, override)
    torch.cuda.synchronize()
    assert out.item() == (16 if override else 10)


@pytest.mark.parametrize("first", [0, 1])
def test_each_value_a_getattr_default_binds_gets_its_binary(
    tmp_path, monkeypatch, first
):
    """`n=getattr(cfg, "G")` bound to 7 and to 4 when the `def` ran: one binary each."""
    modules = _two_imports(tmp_path, monkeypatch, _GETATTR_DEFAULTS, (7, 4))
    launches = [
        lambda *a, m=m: make_launcher(m.builtin_store, return_compiled=True)(*a, False)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [10, 7], first)


_CONSTEXPR_VALUES = """
import types
import triton
import triton.language as tl

def make(noinline):
    @triton.jit(noinline=noinline)
    def helper(v):
        return v * 5
    return helper

inlined, outlined = make(False), make(True)
cfg = types.ModuleType("cfg")

@triton.jit
def noinline_value_store(out, FN: tl.constexpr):
    tl.store(out, 19 if FN.noinline else 7)

@triton.jit
def walked_and_passed_store(out, FN: tl.constexpr):
    if False:
        outlined(3)  # dead, but the walk visits the outlined helper
    tl.store(out, FN(3))

@triton.jit
def selector_is_store(out, FN: tl.constexpr):
    tl.store(out, 19 if getattr(cfg, "F") is FN else 7)
"""


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize(
    "store,expected",
    [("noinline_value_store", [7, 19]), ("walked_and_passed_store", [15, 15])],
    ids=["read-not-called", "walked-and-passed"],
)
def test_a_constexpr_callee_s_noinline_is_keyed_however_codegen_uses_it(
    tmp_path, monkeypatch, store, expected, first
):
    """`FN.noinline` read without a call, and `FN` called when the walk already
    visited the outlined helper: the same helper source inlined or not, one
    binary each, in either order, as a cold cache builds."""
    (module,) = _same_file_modules(tmp_path, _CONSTEXPR_VALUES, count=1)
    launches = [
        lambda *a, fn=fn: make_launcher(getattr(module, store), return_compiled=True)(
            *a, fn
        )
        for fn in (module.inlined, module.outlined)
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, expected, first)


@pytest.mark.parametrize("first", [0, 1])
def test_a_jit_function_getattr_selects_is_in_the_identity(
    tmp_path, monkeypatch, first
):
    """`getattr(cfg, "F") is FN`, with `cfg.F` the passed helper or another one."""
    modules = _same_file_modules(tmp_path, _CONSTEXPR_VALUES)
    modules[0].cfg.F, modules[1].cfg.F = modules[0].inlined, modules[1].outlined
    launches = [
        lambda *a, m=m: make_launcher(m.selector_is_store, return_compiled=True)(
            *a, m.inlined
        )
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [19, 7], first)


_CONSTEXPR_FUNCTION_READ = """
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = 0

@triton.constexpr_function
def read():
    return getattr(cfg, "G")

@triton.jit
def constexpr_read_store(out):
    tl.store(out, read())
"""


@pytest.mark.parametrize("first", [0, 1])
def test_a_constexpr_function_s_dynamic_read_meets_the_policy(
    tmp_path, monkeypatch, first
):
    """`getattr(cfg, "G")` inside a constexpr function runs as plain Python, where
    neither the walk nor codegen sees the read: refused by default, and under
    the promise each value gets its own binary."""
    modules = _same_file_modules(tmp_path, _CONSTEXPR_FUNCTION_READ)
    for module, value in zip(modules, (7, 19)):
        module.cfg.G = value
    with pytest.raises(UnsupportedKernel, match="read"):
        make_launcher(modules[0].constexpr_read_store).__self__.check()
    launches = [
        lambda *a, m=m: make_launcher(
            m.constexpr_read_store, assume_constant_globals=True, return_compiled=True
        )(*a)
        for m in modules
    ]
    _one_cache_then_cold(tmp_path, monkeypatch, launches, [7, 19], first)


_DEFAULTED_HELPER = """
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))

@triton.jit
def helper(v, n: tl.constexpr = cfg.G):
    return v + n
"""

_PASSING_ROOT = """
import triton
import triton.language as tl

first = None

@triton.jit
def passed_default_store(out, FN: tl.constexpr):
    tl.store(out, FN(3))

@triton.jit
def identity_store(out, FN: tl.constexpr):
    tl.store(out, 19 if FN is first else 7)
"""


def test_one_launcher_tells_same_source_helpers_apart(tmp_path, monkeypatch):
    """Two imports of one helper file, `n=cfg.G` bound to 4 and to 9, passed in turn
    to one launcher: two specializations, two results. So too when the root
    compares `FN is first`."""
    helpers = [
        m.helper for m in _two_imports(tmp_path, monkeypatch, _DEFAULTED_HELPER, (4, 9))
    ]
    (tmp_path / "root").mkdir()
    root = _module_from_source(tmp_path / "root" / "root.py", _PASSING_ROOT)
    setattr(root, "first", helpers[0])
    device = torch.cuda.current_device()
    probe = torch.zeros(1, dtype=torch.int32, device="cuda")
    for store, expected in (
        ("passed_default_store", (7, 12)),
        ("identity_store", (19, 7)),
    ):
        launch = make_launcher(getattr(root, store))
        results = []
        for helper in helpers:
            out = torch.zeros(1, dtype=torch.int32, device="cuda")
            launch(*_gpu_controls(), out, helper)
            torch.cuda.synchronize()
            results.append(out.item())
        keys = {launch.__self__.spec_key(device, probe, h)[0] for h in helpers}
        assert tuple(results) == expected, store
        assert len(keys) == 2, store


_READ_POLICY = """
import types
import triton
import triton.language as tl

class K:
    V = 5

cfg = types.ModuleType("cfg")
cfg.N = None
cfg.K = K
cfg.T = (19, (7, 4))
cfg.FLAG = True
setattr(cfg, "?FLAG", [1, 2])

@triton.jit
def none_getattr_store(out):
    tl.store(out, 1 if getattr(cfg, "N") is None else 2)

@triton.jit
def none_dot_store(out):
    tl.store(out, 1 if cfg.N is None else 2)

@triton.jit
def none_default(v, n: tl.constexpr = cfg.N):
    return v + (1 if n is None else 2)

@triton.jit
def none_default_store(out):
    tl.store(out, none_default(0))

@triton.jit
def class_getattr_store(out):
    tl.store(out, getattr(cfg, "K").V)

@triton.jit
def class_dot_store(out):
    tl.store(out, cfg.K.V)

@triton.jit
def class_default(v, k: tl.constexpr = cfg.K):
    return v + k.V

@triton.jit
def class_default_store(out):
    tl.store(out, class_default(0))

@triton.jit
def nested_tuple_store(out):
    tl.store(out, getattr(cfg, "T")[1][0])

@triton.jit
def presence_then_value_store(out):
    tl.store(out, (1 if hasattr(cfg, "FLAG") else 0) + len(getattr(cfg, "?FLAG")))

@triton.jit
def starred_getattr_store(out):
    tl.store(out, getattr(*"ab", 4))
"""


@pytest.mark.parametrize(
    "store,outcome",
    [
        ("none_getattr_store", "refused"),
        ("none_dot_store", "refused at check"),
        ("none_default_store", 1),
        ("class_getattr_store", 5),
        ("class_dot_store", 5),
        ("class_default_store", 5),
    ],
)
def test_dot_builtin_and_default_reads_agree(tmp_path, store, outcome):
    """One classification: a datum (`None` included) is refused by default, a class
    is a selector, and a default may read either, however the read is spelled."""
    (module,) = _same_file_modules(tmp_path, _READ_POLICY, count=1)
    launch = make_launcher(getattr(module, store))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    if outcome == "refused at check":
        with pytest.raises(UnsupportedKernel, match=r"\['N'\]"):
            launch.__self__.check()
    elif outcome == "refused":
        with pytest.raises(UnsupportedKernel, match=r"cfg\.N"):
            launch(*_gpu_controls(), out)
    else:
        launch(*_gpu_controls(), out)
        torch.cuda.synchronize()
        assert out.item() == outcome


def test_a_supported_tuple_read_through_getattr_is_admitted(tmp_path, monkeypatch):
    """`getattr(cfg, "T")[1][0]` under the promise: the raw tuple is canonical."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _READ_POLICY, count=1)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    try:
        module.nested_tuple_store[(1,)](out)
    except Exception:  # Triton 3.7 cannot index a tuple a builtin returns
        pytest.skip("this Triton refuses the kernel itself")
    make_launcher(module.nested_tuple_store, assume_constant_globals=True)(
        *_gpu_controls(), out
    )
    torch.cuda.synchronize()
    assert out.item() == 7


def test_a_presence_test_does_not_hide_a_value_read(tmp_path):
    """`hasattr(cfg, "FLAG")`, then `getattr(cfg, "?FLAG")`: two reads, each checked."""
    (module,) = _same_file_modules(tmp_path, _READ_POLICY, count=1)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(UnsupportedKernel, match=r"cfg\.\?FLAG holds a list"):
        make_launcher(module.presence_then_value_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )


def test_starred_builtin_arguments_expand_as_triton_expands_them(tmp_path, monkeypatch):
    """`getattr(*"ab", 4)`: Triton refuses the starred string, and so does intj."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _READ_POLICY, count=1)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(Exception):
        module.starred_getattr_store[(1,)](out)
    with pytest.raises(Exception):
        make_launcher(module.starred_getattr_store)(*_gpu_controls(), out)
    torch.cuda.synchronize()
    assert out.item() == 0


@pytest.mark.parametrize("first", [0, 1])
def test_a_cached_binary_is_used_only_for_the_ir_it_was_built_from(
    tmp_path, monkeypatch, first
):
    """Even if intj misjudged an input as covered by Triton's key, a cached binary
    whose recorded frontend IR differs from intj's is never used."""
    from intj import kernel_view

    monkeypatch.setattr(kernel_view, "_classify", lambda src, codegen: (False, [], []))
    modules = _two_imports(tmp_path, monkeypatch, _IMPORTED_GETATTR, (4, 5))
    launches = [
        lambda *a, m=m: make_launcher(
            m.imported_getattr_store, assume_constant_globals=True, return_compiled=True
        )(*a)
        for m in modules
    ]
    order = (first, 1 - first)
    stored = {i: _stored(launches[i], tmp_path / "shared", monkeypatch) for i in order}
    assert [stored[0][0], stored[1][0]] == [4, 5]


_NATIVE_BUILTINS = """
import builtins
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "19"))
cfg.GET = builtins.getattr

class Key(str):
    def __new__(cls):
        return str.__new__(cls, "G")

cfg.Key = Key

@triton.jit
def module_name_store(out):
    tl.store(out, 19 if getattr.__module__ == "builtins" else 7)

@triton.jit
def identity_store(out):
    tl.store(out, 19 if getattr is getattr(builtins, "getattr") else 7)

@triton.jit
def held_store(out):
    tl.store(out, getattr(cfg, "GET")(cfg, "G"))

@triton.jit
def qualified_store(out):
    tl.store(out, getattr(builtins, "getattr")(cfg, "G"))

@triton.jit
def string_key_store(out):
    tl.store(out, getattr(cfg, cfg.Key()))
"""


@pytest.mark.parametrize("first", ["intj", "native"])
@pytest.mark.parametrize("store", ["module_name_store", "identity_store"])
def test_a_kernel_sees_the_real_builtins(tmp_path, monkeypatch, store, first):
    """`getattr.__module__` and `getattr is getattr(builtins, "getattr")` store 19,
    as in native Triton, under Triton's hash, either compiler first on one cache."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _NATIVE_BUILTINS, count=1)
    kernel = getattr(module, store)

    def intj():
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        compiled = make_launcher(kernel, return_compiled=True)(*_gpu_controls(), out)
        torch.cuda.synchronize()
        return out.item(), compiled.hash

    def native():
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        compiled = kernel[(1,)](out)
        torch.cuda.synchronize()
        return out.item(), compiled.hash

    runs = (intj, native) if first == "intj" else (native, intj)
    results = [run() for run in runs]
    assert results[0] == results[1]
    assert results[0][0] == 19


@pytest.mark.parametrize("store", ["held_store", "qualified_store", "string_key_store"])
def test_every_invocation_of_getattr_meets_the_policy(tmp_path, monkeypatch, store):
    """`getattr` held by a module or returned by `getattr`, and a `str` subclass
    name: each lookup is a read, refused by default; under the promise each
    value gets its own binary, in either order."""
    modules = _two_imports(tmp_path, monkeypatch, _NATIVE_BUILTINS, (4, 5))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(UnsupportedKernel, match=r"cfg\.G"):
        make_launcher(getattr(modules[0], store))(*_gpu_controls(), out)
    launches = [
        lambda *a, m=m: make_launcher(
            getattr(m, store), assume_constant_globals=True, return_compiled=True
        )(*a)
        for m in modules
    ]
    for first in (0, 1):
        _one_cache_then_cold(
            tmp_path / str(first), monkeypatch, launches, [4, 5], first
        )


_ASSEMBLY = """
import triton
import triton.language as tl

def make():
    @triton.jit
    def helper(v):
        return v + 1
    return helper

first, other = make(), make()

@triton.jit
def say_store(out, FN: tl.constexpr):
    if FN is first:
        val = tl.inline_asm_elementwise(
            '.set " loc(first)", 7\\n.set " loc(other)", 19\\nv_mov_b32 $0, " loc(first)"',
            constraints="=v", args=(), dtype=tl.int32, is_pure=True, pack=1)
    else:
        val = tl.inline_asm_elementwise(
            '.set " loc(first)", 7\\n.set " loc(other)", 19\\nv_mov_b32 $0, " loc(other)"',
            constraints="=v", args=(), dtype=tl.int32, is_pure=True, pack=1)
    tl.store(out, val)

@triton.jit
def identity_store(out, FN: tl.constexpr):
    tl.store(out, 19 if FN is first else 7)
"""


def _hip_only():
    if not torch.version.hip:
        pytest.skip("the inline assembly is AMDGPU's")


@pytest.mark.parametrize("native", [False, True], ids=["classified", "forced-native"])
@pytest.mark.parametrize("first", [0, 1])
def test_ir_that_differs_only_inside_a_string_is_other_ir(
    tmp_path, monkeypatch, first, native
):
    """Two same-source helpers told apart by identity select assembly whose symbols
    read `" loc(first)"` and `" loc(other)"`. A JIT value compared by identity
    leaves Triton's identity; even forced onto it, MLIR reads the cached IR's
    strings, so neither binary stands in for the other."""
    _hip_only()
    from intj import kernel_view

    if native:
        monkeypatch.setattr(
            kernel_view, "_classify", lambda src, codegen: (False, [], [])
        )
    (module,) = _same_file_modules(tmp_path, _ASSEMBLY, count=1)
    launches = [
        lambda *a, fn=fn: make_launcher(module.say_store, return_compiled=True)(*a, fn)
        for fn in (module.first, module.other)
    ]
    order = (first, 1 - first)
    stored = {i: _stored(launches[i], tmp_path / "shared", monkeypatch) for i in order}
    assert [stored[0][0], stored[1][0]] == [7, 19]
    if not native:
        for i in (0, 1):
            assert _stored(launches[i], tmp_path / f"cold{i}", monkeypatch) == stored[i]


def test_the_same_kernel_from_another_path_reuses_triton_s_binary(
    tmp_path, monkeypatch
):
    """IR that differs only in its locations is the same IR: the second path's
    launch reuses the first's binary under Triton's hash."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    hashes = []
    for directory in ("a", "b"):
        (tmp_path / directory).mkdir()
        module = _module_from_source(tmp_path / directory / "k.py", _CONSTEXPR_CALLEE)
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        launch = make_launcher(module.passed_store, return_compiled=True)
        hashes.append(launch(*_gpu_controls(), out, module.inlined).hash)
        torch.cuda.synchronize()
        assert out.item() == 15
    native = module.passed_store[(1,)](out, module.inlined)
    assert hashes == [native.hash, native.hash]


def test_competing_writers_never_mix_one_group(tmp_path, monkeypatch):
    """Writer A stores its frontend IR; writer B then compiles the other helper in
    full; A then stores its binary. A third compile of B's input stores B's value."""
    from triton.runtime.cache import FileCacheManager

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _ASSEMBLY, count=1)

    def run(fn):
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        make_launcher(module.identity_store)(*_gpu_controls(), out, fn)
        torch.cuda.synchronize()
        return out.item()

    real_put = FileCacheManager.put
    armed = [True]

    def put(self, data, filename, binary=True):
        path = real_put(self, data, filename, binary=binary)
        if armed[0] and filename.endswith(".source"):
            armed[0] = False
            assert run(module.other) == 7  # writer B, between A's two stores
        return path

    monkeypatch.setattr(FileCacheManager, "put", put)
    assert run(module.first) == 19  # writer A
    assert not armed[0]
    assert run(module.other) == 7  # a third compile, B's input


_RETRIED = """
import triton
import triton.language as tl

@triton.jit
def read_store(out):
    tl.store(out, getattr(cfg, "G"))
"""


def test_a_retry_lowers_the_ir_its_identity_fingerprints(tmp_path, monkeypatch):
    """Forced onto Triton's identity, a module accessor yields 19 once and 23 on
    any second run. The second compile hits the first's binary, whose IR differs,
    and retries: it lowers the prepared IR, from the one frontend run."""
    from intj import kernel_view

    monkeypatch.setattr(kernel_view, "_classify", lambda src, codegen: (False, [], []))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    results = []
    for values in ([10], [19, 23]):
        (module,) = _same_file_modules(tmp_path, _RETRIED, count=1)
        cfg = types.ModuleType("cfg")
        setattr(module, "cfg", cfg)
        calls = []

        def accessor(name, values=values, calls=calls):
            if name != "G":
                raise AttributeError(name)
            calls.append(name)
            return values[min(len(calls), len(values)) - 1]

        setattr(cfg, "__getattr__", accessor)
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        make_launcher(module.read_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )
        torch.cuda.synchronize()
        results.append((out.item(), len(calls)))
    assert results == [(10, 1), (19, 1)]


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
    """A helper only codegen selects keeps its Optional parameter hint.

    Its check is Triton's, on an unstripped copy: refused as Triton refuses it,
    every time, with the user's helper untouched.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (module,) = _same_file_modules(tmp_path, _LATE_OPTIONAL, count=1)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch = make_launcher(module.late_optional_store)
    for _ in range(2):
        with pytest.raises(Exception) as failure:
            launch(*_gpu_controls(), out)
        causes = _causes(failure.value)
        assert any("Optional" in cause for cause in causes), causes
    torch.cuda.synchronize()
    assert out.item() == 0
    assert module.helper.hash is None and module.helper.used_global_vals == {}
    with pytest.raises(Exception) as native:  # and native Triton, cold
        module.late_optional_store[(1,)](out)
    assert any("Optional" in cause for cause in _causes(native.value))


_GLUON_SCALED = """
from typing import Optional
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def gluon_scale(v: Optional[torch.Tensor], s):
    return v * s

@gluon.jit
def gluon_scaled_copy(x, o, n, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WARP], [4], [0])
    )
    gl.store(o + off, gluon_scale(gl.load(x + off, mask=off < n, other=0), 2.0), mask=off < n)
"""


def test_a_gluon_kernel_compiles_a_hinted_helper_from_its_view(tmp_path):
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
    assert module.gluon_scale.hash is None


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


CONSTEXPR_GLOBAL = tl.constexpr(3)


@triton.jit
def reads_constexpr_global(x, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * CONSTEXPR_GLOBAL, mask=mask)


def test_constant_globals_are_a_caller_promise():
    """A kernel reading a constexpr global is refused unless the caller promises.

    With `assume_constant_globals=True` it launches with the value triton saw
    when it hashed the kernel, in both call forms.
    """
    with pytest.raises(UnsupportedKernel, match="assume_constant_globals"):
        make_launcher(reads_constexpr_global).__self__.check()
    x = torch.randn(64, device="cuda")
    for launch in (
        make_launcher(reads_constexpr_global, assume_constant_globals=True),
        make_launcher(assume_constant_globals=True)(reads_constexpr_global),
    ):
        o = torch.empty(64, device="cuda")
        launch(0, 0, 1, x, o, 64, 64)
        torch.testing.assert_close(o, 3 * x)


def test_constant_globals_are_not_rechecked_on_a_hit(monkeypatch):
    """No per-launch read: changing the global after the build is not seen.

    Unsupported and undetected (docs/Usage.md); Triton raises instead.
    """
    launch = make_launcher(reads_constexpr_global, assume_constant_globals=True)
    x = torch.randn(64, device="cuda")
    o = torch.empty(64, device="cuda")
    launch(0, 0, 1, x, o, 64, 64)
    monkeypatch.setitem(
        reads_constexpr_global.__globals__, "CONSTEXPR_GLOBAL", tl.constexpr(5)
    )
    o.zero_()
    launch(0, 0, 1, x, o, 64, 64)
    torch.testing.assert_close(o, 3 * x)


_TILES_KERNEL = """
import triton
import triton.language as tl

TILES = {tiles}


@triton.constexpr_function
def ntiles():
    return len(TILES)


@triton.jit
def kernel(o):
    tl.store(o, ntiles())
"""

_CONSTEXPR_KERNEL = """
import triton
import triton.language as tl

TILES = tl.constexpr(len({tiles}))


@triton.jit
def kernel(o):
    tl.store(o, TILES)
"""


def _module_kernel(path, source):
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


@pytest.mark.parametrize("kind", ["plain", "constexpr"])
def test_different_global_values_never_share_a_module(tmp_path, kind):
    """Two kernels differing only in a global's value get two modules.

    Triton's `cache_key` hashes a `tl.constexpr` global's value but not a plain
    one's (a tuple read by a `constexpr_function`, like aiter's
    `_SUPPORTED_TILES`), so for `plain` only the values in the `RenderKey`
    keep the second launcher off the first's module.  The binaries are
    Triton's business: its own compile cache keys on `cache_key` too, so for
    `plain` it hands both the first kernel compiled, exactly as `kernel[grid]`
    does -- only `constexpr` can check the outputs.
    """
    template = _TILES_KERNEL if kind == "plain" else _CONSTEXPR_KERNEL
    kernels = []
    for i, tiles in enumerate((((1, 2),), ((1, 2), (3, 4)))):
        # one module name, so nothing but the global tells the two apart
        (tmp_path / str(i)).mkdir()
        path = tmp_path / str(i) / f"globals_{kind}.py"
        kernels.append(_module_kernel(path, template.format(tiles=tiles)))
    assert (kernels[0].cache_key == kernels[1].cache_key) == (kind == "plain")
    launches = [make_launcher(k, assume_constant_globals=True) for k in kernels]
    out = []
    for launch in launches:
        o = torch.zeros(1, device="cuda", dtype=torch.int32)
        launch(0, 0, 1, o)
        out.append(o.item())
    assert module_of(launches[0]) is not module_of(launches[1])
    if kind == "constexpr":
        assert out == [1, 2]


def test_global_values_canonicalize_or_refuse(tmp_path):
    from triton._C.libtriton import ir

    from intj.plan import _canonical_global

    assert _canonical_global(tl.constexpr(ir.PROPAGATE_NAN.ALL)) == (
        "constexpr",
        ("enum", "triton._C.libtriton.ir", "PROPAGATE_NAN", "ALL"),
    )
    assert _canonical_global(((1, 2), tl.constexpr(True))) == (
        "tuple",
        ("tuple", ("int", "1"), ("int", "2")),
        ("constexpr", ("bool", True)),
    )
    # Triton's `used_global_vals` holds a `deepcopy` of the global (jit.py's
    # `record_reference`), and a pybind11 enum member does not deepcopy to
    # itself, unlike a Python `enum.Enum` member. Canonicalization must not
    # rely on identity with the live member.
    import copy
    import enum

    deepcopied = copy.deepcopy(ir.PROPAGATE_NAN.ALL)
    assert deepcopied is not ir.PROPAGATE_NAN.ALL
    assert _canonical_global(tl.constexpr(deepcopied)) == (
        "constexpr",
        ("enum", "triton._C.libtriton.ir", "PROPAGATE_NAN", "ALL"),
    )

    class _PyEnum(enum.Enum):
        ALL = 1

    py_deepcopied = copy.deepcopy(_PyEnum.ALL)
    assert py_deepcopied is _PyEnum.ALL  # Python enums are singletons
    assert _canonical_global(py_deepcopied) == (
        "enum",
        __name__,
        "test_global_values_canonicalize_or_refuse.<locals>._PyEnum",
        "ALL",
    )
    json.dumps(
        _make_render_key(global_values=(("G", "m", _canonical_global((1,))),)).digest()
    )
    opaque = _module_kernel(
        tmp_path / "opaque_global.py", _TILES_KERNEL.format(tiles="object()")
    )
    with pytest.raises(UnsupportedKernel, match="'TILES' holds a object") as info:
        make_launcher(opaque, assume_constant_globals=True).__self__.check()
    assert "as an argument" not in str(info.value)


_CLASS_KERNEL = """
from typing import NamedTuple

import triton
import triton.language as tl


class {cls}(NamedTuple):
    foo: tl.constexpr


T = {cls}


@triton.jit
def kernel(o):
    tl.store(o, T(3).foo)
"""


def test_class_global_is_keyed_by_name_and_warns_once_per_build(tmp_path):
    """A class global (the NamedTuple repro) is keyed by its qualified name.

    It is refused by default, and launched under `assume_constant_globals=True`
    with one ClassGlobalWarning per check and per build, and none on a launch.
    """
    from intj import ClassGlobalWarning

    kernel = _module_kernel(tmp_path / "class_global.py", _CLASS_KERNEL.format(cls="A"))
    with pytest.raises(UnsupportedKernel, match="assume_constant_globals"):
        make_launcher(kernel).__self__.check()
    with pytest.warns(ClassGlobalWarning, match=r"\['class_global\.A'\]") as record:
        launch = make_launcher(kernel, assume_constant_globals=True)
        launch.__self__.check()
    assert len(record) == 1
    assert record[0].filename == __file__  # stacklevel points at the caller
    o = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.warns(ClassGlobalWarning):
        launch(0, 0, 1, o)  # the build checks again, and the miss
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        launch(0, 0, 1, o)  # a hit
    assert o.item() == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=ClassGlobalWarning)
        make_launcher(
            kernel, assume_constant_globals=True
        ).__self__.check()  # filterable


def test_different_class_globals_never_share_a_module(tmp_path):
    """Kernels differing only in a class global get two modules.

    Same module name, same kernel source (so the same cache_key): only the
    class's qualified name in the RenderKey tells the two apart.
    """
    kernels = []
    for cls in ("A", "B"):
        (tmp_path / cls).mkdir()
        path = tmp_path / cls / "class_global.py"
        kernels.append(_module_kernel(path, _CLASS_KERNEL.format(cls=cls)))
    assert kernels[0].cache_key == kernels[1].cache_key
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", intj.ClassGlobalWarning)
        launches = [make_launcher(k, assume_constant_globals=True) for k in kernels]
        for launch in launches:
            launch.__self__.check()  # the check and the build both warn
        modules = [module_of(launch) for launch in launches]
    assert modules[0] is not modules[1]


_BlockedLayout = gl.BlockedLayout  # a class global, like Triton's layout imports


@gluon.jit
def gluon_class_global(o, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.arange(
        0,
        BLOCK,
        layout=_BlockedLayout([1], [WARP], [4], [0]),  # pyright: ignore[reportArgumentType]  # JIT constexpr is an int
    )
    gl.store(o + off, off)


def test_gluon_layout_class_global_launches():
    """A Gluon kernel building its layout from a global layout class."""
    target = triton.runtime.driver.active.get_current_target()
    assert target is not None
    warp = target.warp_size
    with pytest.warns(intj.ClassGlobalWarning, match="BlockedLayout"):
        launch = make_launcher(gluon_class_global, assume_constant_globals=True)
        launch.__self__.check()
    o = torch.full((256,), -1, device="cuda", dtype=torch.int32)
    with pytest.warns(intj.ClassGlobalWarning, match="BlockedLayout"):
        launch(0, 0, 1, o, 256, warp)  # the build checks again
    torch.testing.assert_close(o, torch.arange(256, device="cuda", dtype=torch.int32))


def test_decorating_under_triton_interpret_succeeds_and_defers_the_refusal():
    """`@make_launcher` under `TRITON_INTERPRET=1` defers its refusal to the call.

    `@triton.jit` there returns an InterpretedFunction, not a JITFunction, so a
    module-level `@make_launcher` must not raise at decoration -- only its
    first call may (intj issue 1).
    """
    from triton import knobs
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.jit import JITFunction

    with knobs.runtime.scope():
        knobs.runtime.interpret = True

        @triton.jit
        def interp_scale(x, o, n, s, BLOCK: tl.constexpr):
            off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = off < n
            tl.store(o + off, tl.load(x + off, mask=mask) * s, mask=mask)

        assert isinstance(interp_scale, InterpretedFunction)
        assert not isinstance(interp_scale, JITFunction)

        deferred = make_launcher(interp_scale)  # must not raise
        with pytest.raises(UnsupportedKernel, match="TRITON_INTERPRET=1"):
            module_of(deferred)


def test_fresh_launcher_builds_and_launches_normally_once_interpret_is_off():
    """A kernel decorated with interpret off builds and launches normally.

    This holds after the interpreter-mode launcher above refuses: it goes
    through the usual path.
    """
    from triton import knobs

    with knobs.runtime.scope():
        knobs.runtime.interpret = True

        @triton.jit
        def interp_scale2(x, o, n, s, BLOCK: tl.constexpr):
            off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = off < n
            tl.store(o + off, tl.load(x + off, mask=mask) * s, mask=mask)

        deferred = make_launcher(interp_scale2)
        with pytest.raises(UnsupportedKernel, match="TRITON_INTERPRET=1"):
            module_of(deferred)

    launch_fn = make_launcher(scale)
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch(launch_fn, (1,), x, o, 8, 2.0, 8)
    torch.testing.assert_close(o, x * 2.0)


def test_launcher_built_with_interpret_off_keeps_launching_if_turned_on_later(
    scale_launcher,
):
    """A built launcher keeps launching after interpret is turned on.

    The interpreter refusal lives only in the build plan (`check()` and the
    first call): once the module is swapped in, a later call never reads the
    knob again.
    """
    from triton import knobs

    module_of(scale_launcher)  # ensure it is already built, interpret off
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    with knobs.runtime.scope():
        knobs.runtime.interpret = True
        launch(scale_launcher, (1,), x, o, 8, 2.0, 8)
    torch.testing.assert_close(o, x * 2.0)


def test_accepts_kernel_with_launch_metadata():
    module_of(make_launcher(uses_launch_metadata, no_gpu=True))


@triton.jit(launch_metadata=lambda *_args: {})
def uses_launch_metadata(x):
    pass


GLOBAL_SCALE = 2.0


@triton.jit
def uses_global(x, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(o + off, tl.load(x + off, mask=mask) * GLOBAL_SCALE, mask=mask)


# ---------------------------------------------------------------- tensor reads


def _read_corpus():
    """Tensors whose pointer, dtype and storage size a launch reads.

    The empty views matter most: `Tensor::data_ptr()` returns null for any
    zero-element tensor even when its storage is live and its storage_offset is
    not, and the reader must match it or it keys unlike Triton.
    """
    base = torch.randn(4096, device="cuda")
    half = torch.randn(4096, device="cuda", dtype=torch.float16)
    return [
        base,
        base[1:],  # unaligned
        base[4:],  # aligned view
        half,
        half[3:],
        torch.zeros(0, device="cuda"),  # empty, no storage
        base[4096:],  # empty, live storage, non-zero storage_offset
        half[4096:],
        torch.zeros(4096, device="cuda", dtype=torch.int32),
        torch.nn.Parameter(torch.randn(4096, device="cuda")),
    ]


def test_tensor_reads_match_triton_specialization(scale_launcher):
    """The load-bearing invariant, over every kind of tensor read."""
    launcher = scale_launcher
    o = torch.empty(4096, device="cuda")
    seen = {}
    for x in _read_corpus():
        args = (x, o, 1024, 2.0, 128)
        key = launcher.__self__.spec_key(0, *args)
        spec = repr(triton_specialization(scale, args))
        assert seen.setdefault(key, spec) == spec, (
            f"key collides for {x.dtype} {x.shape}"
        )


@pytest.mark.parametrize(
    "dtype_name, code",
    [("uint8", 0), ("int32", 3), ("float16", 5), ("float32", 6), ("bfloat16", 15)],
)
def test_dtype_code_matches_torch(dtype_name, code):
    """The THPDtype read: `at::ScalarType`, then the dtype's own name."""
    dtype = getattr(torch, dtype_name)
    assert dtype_code(dtype) == code
    name = ctypes.string_at(id(dtype) + object.__basicsize__ + 1)
    assert name == dtype_name.encode()


def test_live_dtypes_have_no_holes():
    """Every `ScalarType` below the highest one torch names has a size.

    `live_dtypes` enumerates `dir(torch)`, so it only sees dtypes the torch
    namespace names.  `ScalarType` is a plain dense enum, so a gap means some
    code in the middle has no attribute to find it by -- and the C side would
    then reject a perfectly ordinary tensor of that dtype as a layout mismatch.
    Density is the check that `dir(torch)` is still an exhaustive enumeration.
    """
    from intj.scalar_types import live_dtypes

    codes = sorted(live_dtypes())
    assert codes, "no dtype was found at all"
    assert codes == list(range(len(codes))), (
        f"dtype codes {sorted(set(range(max(codes))) - set(codes))} are named nowhere"
    )


@pytest.mark.parametrize("nparams", [3, 7, 8, 15, 16])
def test_rendered_key_puts_every_byte_where_python_says(tmp_path, nparams):
    """The generated decoder writes each width at its globally placed offset."""
    import importlib.util

    names = [f"p{i}" for i in range(nparams)]
    path = tmp_path / f"k{nparams}.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
        f"def k({', '.join(names + [f'C{bits}: tl.constexpr' for bits in (64, 32, 16, 8)])}):\n"
        "    pass\n"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)

    annotation = {
        f"C{bits}": intj.Arg(type=getattr(tl, f"int{bits}")) for bits in (64, 32, 16, 8)
    }
    launch = make_launcher(kernel.k, annotations=annotation)
    module = module_of(launch)
    key = next(key for key, loaded in render_module._LOADED.items() if loaded is module)
    source = pathlib.Path(str(module.__file__)).with_name("k.cpp").read_text()
    pack = source[
        source.index("static INTJ_ALWAYS_INLINE int intj_pack") : source.index(
            "/* Parse one grid"
        )
    ]
    assert "((uint8_t *)key)" not in pack
    assert "intj_key_store16" not in pack and "intj_key_store32" not in pack
    for word in range(key.nwords):
        assert pack.count(f"intj_key_store64(key + {word}, key_word_{word});") == 1

    b_i32 = 128  # INTJ_B_I32, +1 when the value is divisible by 16
    args = [3 + 2 * i for i in range(nparams)] + [
        0x0102030405060708,
        0x10203040,
        0x1234,
        0x42,
    ]
    blob, np_ = launch.__self__.spec_key(0, *args)

    assert (len(blob), np_) == (key.nwords * 8, nparams)
    for param in key.params[:nparams]:
        (field,) = param.annotation.key_fields
        assert (field.kind, field.width) == ("descriptor", 1)
        assert blob[field.offset] == b_i32
    for param, value, width in zip(key.params[nparams:], args[nparams:], (8, 4, 2, 1)):
        (field,) = param.annotation.key_fields
        assert (field.kind, field.width) == ("payload", width)
        assert blob[field.offset : field.offset + width] == value.to_bytes(
            width, "little"
        )
    assert blob[key.device_offset] == 0
    assert blob[key.device_offset + 1 :] == bytes(len(blob) - key.device_offset - 1)

    for i in range(nparams):
        alt = list(args)
        alt[i] = 16
        other, _ = launch.__self__.spec_key(0, *alt)
        offset = key.params[i].annotation.key_fields[0].offset
        assert other[offset] == b_i32 + 1
        assert [b for j, b in enumerate(other) if j != offset] == [
            b for j, b in enumerate(blob) if j != offset
        ]


def test_unannotated_key_decode_stays_direct():
    launchers = [
        make_launcher(scale, no_gpu=True, verify_annotation=verify)
        for verify in (False, True)
    ]
    modules = [module_of(k) for k in launchers]
    for module in modules:
        source = pathlib.Path(str(module.__file__)).with_name("scale.cpp").read_text()
        pack = source[
            source.index("static INTJ_ALWAYS_INLINE int intj_pack") : source.index(
                "/* Parse one grid"
            )
        ]

        assert "intj_decoded decoded_" not in pack
        assert "intj_decode_argument" not in pack
        assert "intj_decode_constexpr" not in pack

    args = (torch.empty(8), torch.empty(8), 8, 2.0, 16)
    assert launchers[0].__self__.spec_key(0, *args) == launchers[1].__self__.spec_key(
        0, *args
    )


def test_unsupported_dtype_is_refused():
    """The dtype gate holds for an empty tensor too, which skips the pointer math.

    Under a byte code every unmapped dtype would alias every other one.
    """
    o = torch.empty(4096, device="cuda")
    launch = make_launcher(scale)
    for x in (
        torch.zeros(4, device="cuda", dtype=torch.complex64),
        torch.zeros(0, device="cuda", dtype=torch.complex64),
    ):
        with pytest.raises(RuntimeError, match="triton does not take"):
            launch.__self__.spec_key(0, x, o, 1024, 2.0, 128)


def test_device_above_255_is_refused(axpy_launcher):
    """One byte holds the device, so 256 would alias 0 -- a wrong-context launch."""
    x = torch.randn(64, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    for device in (256, -1):
        with pytest.raises(TypeError, match=r"\[0, 256\)"):
            axpy_launcher(device, stream, (1,), x, x, x, 64, 1.5, True, None, 128)


def test_dtype_index_table_matches_triton():
    """The compact index must be exactly as fine as triton's specialization.

    Two torch dtypes share an index iff triton canonicalizes them to the same
    type -- torch.bool, torch.uint1 and torch.int1 are all `u1`.  Finer would
    cost redundant cache entries; coarser would launch the wrong kernel.
    """
    from triton._utils import type_canonicalisation_dict

    table = dtype_index_table()
    assert len(table) == NDTYPES

    canonical: dict[int, str] = {}
    for name in dir(torch):
        value = getattr(torch, name, None)
        if not isinstance(value, torch.dtype):
            continue
        canon = type_canonicalisation_dict.get(str(value).split(".")[-1])
        index = table[dtype_code(value)]
        if canon is None:
            assert index == 0xFF, f"{value} is not a triton type but got index {index}"
            continue
        assert index < 32, f"{value} got index {index}, which does not fit 5 bits"
        assert canonical.setdefault(index, canon) == canon, (
            f"index {index} maps to both {canonical[index]} and {canon}"
        )

    assert canonical, "no torch dtype canonicalized; the table is empty"
    # the three spellings triton folds into one type must share one index
    # torch's stubs omit uint1 and int1.
    assert table[dtype_code(torch.bool)] == table[dtype_code(getattr(torch, "uint1"))]
    assert table[dtype_code(getattr(torch, "int1"))] == table[dtype_code(torch.bool)]
    # and a dtype triton has never accepted must be refused
    assert table[dtype_code(torch.complex64)] == 0xFF


def test_dtype_index_table_is_deterministic():
    """Same torch, same triton, same table -- a module keys on it."""
    dtype_index_table.cache_clear()
    first = dtype_index_table()
    dtype_index_table.cache_clear()
    assert dtype_index_table() == first


def test_launch_correctness_on_views(scale_launcher):
    launcher = scale_launcher
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    check_matches_triton(scale, launcher, (8,), (x, o, 1024, 2.0, 128), 1)
    check_matches_triton(scale, launcher, (8,), (x[1:], o, 1023, 2.0, 128), 1)


def test_build_refuses_where_cpp_extension_cannot_import(tmp_path, monkeypatch):
    """`check()` passes without cpp_extension; a build that needs it refuses.

    `check()` asks `cxx_lib_dirs`, which does not import it, so a cpp_extension
    that is installed but fails to import (setuptools under
    `SETUPTOOLS_USE_DISTUTILS=stdlib` on 3.12) says no only when a build asks.
    """
    from intj.render import build

    try:
        build.compiler_path("c++")  # the key reads its identity
    except Exception:
        pytest.skip("no C++ compiler")
    missing = (str(tmp_path / "lib"),)  # no `.so` on disk has this rpath
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: missing)
    monkeypatch.setattr(build, "cxx_toolchain", lambda: None)
    monkeypatch.setattr(render_module, "_LOADED", {})
    kernel = _kernel_from_source(tmp_path, "unconfirmed_kernel", "x, n")
    launch = make_launcher(kernel, no_gpu=True)
    launch.__self__.check()
    with pytest.raises(UnsupportedKernel, match="cpp_extension"):
        launch(0, 0, (1,), 0, 1)
    assert not render_module._LOADED


def test_module_on_disk_loads_without_asking_cpp_extension(tmp_path, monkeypatch):
    """A module already built loads even where cpp_extension now fails."""
    from intj.render import build

    if build.cxx_lib_dirs() is None:  # also caches the answer
        pytest.skip("no C++ compiler or torch headers")
    kernel = _kernel_from_source(tmp_path, "on_disk_kernel", "x, n")
    built = make_launcher(kernel, no_gpu=True)
    built(0, 0, (1,), 0, 1)

    def unavailable():
        raise AssertionError("asked cpp_extension for a module already on disk")

    monkeypatch.setattr(build, "cxx_toolchain", unavailable)
    monkeypatch.setattr(render_module, "_LOADED", {})
    launch = make_launcher(kernel, no_gpu=True)
    launch(0, 0, (1,), 0, 1)
    assert module_of(launch).__file__ == module_of(built).__file__


def test_warm_first_call_skips_unneeded_imports(tmp_path):
    """A first call whose `.so` is on disk imports neither of two costly modules.

    `torch.utils.cpp_extension` (~55 ms) only a build reads: `check()` and the
    digest are decided without it.  `triton.runtime.interpreter` (~4 ms) only
    `@triton.jit` under `TRITON_INTERPRET=1` needs.  The module is built here,
    so the one fresh process (`import torch` alone can take seconds) only loads
    it.
    """
    import importlib.util

    from intj.render.build import cxx_toolchain

    if cxx_toolchain() is None or importlib.util.find_spec("setuptools") is None:
        pytest.skip("no C++ compiler, torch headers or setuptools")
    kernel = _kernel_from_source(tmp_path, "warm_kernel", "x, n")
    built = make_launcher(kernel, no_gpu=True)
    built(0, 0, (1,), 0, 1)
    path = module_of(built).__file__
    assert path is not None
    assert pathlib.Path(path).with_name("warm_kernel.cpp").exists()
    script = """
import importlib.util
import sys
from intj import make_launcher
from intj.launcher import module_of

spec = importlib.util.spec_from_file_location("warm_kernel", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
launch = make_launcher(module.warm_kernel, no_gpu=True)
launch(0, 0, (1,), 0, 1)
print(module_of(launch).__file__)
print("torch.utils.cpp_extension" in sys.modules)
print("triton.runtime.interpreter" in sys.modules)
"""
    run = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "warm_kernel.py")],
        cwd=tmp_path,
        env=_tested_intj_env(),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == [path, "False", "False"]


def test_intj_thpvariable_matches_torch_headers():
    """`runtime/intj_thpvariable.h` declares THPVariable's head as torch does."""
    from intj.render.build import cxx_toolchain
    from intj.tools.cpp_detect import check

    if cxx_toolchain() is None:
        pytest.skip("no C++ compiler and torch headers")
    check()


def test_module_is_keyed_on_the_torch_version(monkeypatch):
    """Compiled against torch's headers, a module gets a new digest with a new torch."""

    def digest_dir():
        return pathlib.Path(
            str(module_of(make_launcher(scale)).__file__)
        ).parent.parent.name

    before = digest_dir()
    monkeypatch.setattr(render_module, "_torch_version", lambda: "99.99.0")
    assert digest_dir() != before


def test_a_failed_set_torch_abi_changes_nothing():
    """A rejected call must not leave a half-installed table behind.

    The method is reachable from python on a module that is already configured
    and whose kernel cache already holds entries.  Installing the dtype table
    before validating the rest meant a call that raised still committed it --
    and an all-zero table keys every dtype to index 0, so a float16 binary runs
    on float32 memory with no error at all.  Silent, and the worst failure this
    design has.
    """
    launch = make_launcher(scale)
    module = module_of(launch)
    o = torch.empty(64, device="cuda")

    def keys():
        return {
            d: launch.__self__.spec_key(
                0, torch.zeros(64, device="cuda", dtype=d), o, 64, 2.0, 128
            )
            for d in (torch.float32, torch.float16)
        }

    before = keys()
    assert len(set(before.values())) == 2, "two dtypes must key apart to begin with"

    index = dtype_index_table()
    for table in (
        b"\xff" * (NDTYPES - 1),  # wrong length
        bytes([32]) + index[1:],  # an index past five bits
    ):
        with pytest.raises(ValueError):
            module._set_torch_abi(table)
        # per case, not once at the end: each rejection has its own way of
        # committing early, and one masks the next
        assert keys() == before
    # a valid all-zero table, refused only because one is installed
    with pytest.raises(RuntimeError, match="already installed"):
        module._set_torch_abi(bytes(NDTYPES))
    assert keys() == before


def test_set_torch_abi_needs_the_dtype_index():
    """`_set_torch_abi(dtype_index)`: the one table every tensor key reads."""
    module = module_of(make_launcher(scale))
    for args in ((), (None, dtype_index_table())):
        with pytest.raises(TypeError, match="dtype_index"):
            module._set_torch_abi(*args)
    with pytest.raises(ValueError, match="dtype index table"):
        module._set_torch_abi(b"\xff" * (NDTYPES - 1))


def test_storageless_tensor_is_refused():
    """A sparse tensor has no data pointer: reading the fields must raise, not hand the kernel a null."""
    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0, 1]]), torch.tensor([1.0, 2.0]), (4,)
    ).cuda()
    o = torch.empty(1024, device="cuda")
    launch = make_launcher(scale)
    with pytest.raises(RuntimeError):
        launch.__self__.spec_key(0, sparse, o, 1024, 2.0, 128)


def test_tensors_with_unusual_impls():
    """Reading fields cannot see the bitfields that make torch's accessors throw.

    `storage_access_should_throw_`, `throw_on_immutable_data_ptr_` and
    `size_bytes_is_heap_allocated_` are invisible to it. In practice the impls
    carrying them belong to `Tensor` *subclasses*, which INTJ_DECODE's
    exact-type test already refuses -- this pins that reasoning.
    """
    launch = make_launcher(scale)
    o = torch.empty(1024, device="cuda")
    with torch.inference_mode():
        inference = torch.randn(1024, device="cuda")
    plain = torch.randn(1024, device="cuda")
    assert launch.__self__.spec_key(0, inference, o, 1024, 2.0, 128) == (
        launch.__self__.spec_key(0, plain, o, 1024, 2.0, 128)
    )
    launch.__self__.spec_key(0, torch.zeros(1024, device="meta"), o, 1024, 2.0, 128)

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as fake_mode:
        fake = fake_mode.from_tensor(torch.randn(1024, device="cuda"))
    with pytest.raises(TypeError):  # a subclass: refused before any read
        launch.__self__.spec_key(0, fake, o, 1024, 2.0, 128)


def test_launchers_share_a_launcher_type_with_private_state(
    bound_kernel, device_kernel
):
    """Launchers of two kernels share one launcher type and keep compile state private."""
    from intj.launcher import _stub

    first, second = (
        make_launcher(kernel, no_gpu=True) for kernel in (bound_kernel, device_kernel)
    )
    assert first(0, 0, 1, 0, 0, 7) is None and second(0, 0, 1, 7) is None
    t1, t2 = type(first.__self__), type(second.__self__)
    assert t1 is t2 and issubclass(t1, _stub().Launcher)
    assert t1.__itemsize__ == 0
    assert first.__self__._compile_state is not second.__self__._compile_state


def test_sibling_launchers_compile_once_each(monkeypatch):
    """Sibling launchers reuse C code and own separate compiled-kernel caches."""

    real, compiles = compiler.triton_load, []

    def counted(*args, **kwargs):
        compiles.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "triton_load", counted)
    first, second = make_launcher(scale), make_launcher(scale)
    assert first.__self__ is not second.__self__
    x = torch.ones(64, device="cuda")
    o = torch.zeros_like(x)
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    first(device, stream, 1, x, o, 64, 2.0, 64)
    second(device, stream, 1, x, o, 64, 3.0, 64)
    torch.cuda.synchronize()
    assert o[0].item() == 3.0
    assert module_of(first) is module_of(second) and len(compiles) == 2
    first(device, stream, 1, x, o, 64, 4.0, 64)
    second(device, stream, 1, x, o, 64, 5.0, 64)
    assert o[0].item() == 5.0
    assert len(compiles) == 2


def test_decoration_needs_no_gpu(monkeypatch):
    """Decoration, the decorator form and check() never query a target."""

    def forbidden(*args, **kwargs):
        raise AssertionError("decoration touched the GPU")

    with monkeypatch.context() as patch:
        patch.setattr("intj.backend.current_target", forbidden)
        patch.setattr("intj.backend.current_device", forbidden)
        plain = make_launcher(grid_arg_num=1)(scale)
        plain.__self__.check()  # check() is GPU-free too
    x = torch.ones(64, device="cuda")
    o = torch.zeros_like(x)
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    plain(device, stream, 1, x, o, 64, 2.0, 64)
    torch.cuda.synchronize()
    assert o[0].item() == 2.0


def test_failed_first_call_leaves_the_launcher_unbuilt(scalar_kernel, monkeypatch):
    real, calls = render_module._build_module, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise UnsupportedKernel("intj: transient")
        return real(*args, **kwargs)

    monkeypatch.setattr(render_module, "_build_module", flaky)
    launch = make_launcher(scalar_kernel, no_gpu=True)
    with pytest.raises(UnsupportedKernel, match="transient"):
        launch(0, 0, 1, 7)
    assert launch(0, 0, 1, 7) is None
    assert len(calls) == 2


def test_dynamic_num_warps_keys_separate_records():
    launch = make_launcher(
        act_store, dynamic_options=("num_warps",), return_compiled=True
    )
    o = torch.zeros(1, device="cuda")
    two = launch(*_gpu_controls(), 2, o, 1.0, "pos")
    four = launch(*_gpu_controls(), 4, o, 1.0, "pos")
    assert two.metadata.num_warps == 2 and four.metadata.num_warps == 4
    assert launch(*_gpu_controls(), 2, o, 1.0, "pos") is two
    assert tuple(inspect.signature(launch).parameters) == (
        "device",
        "stream",
        "grid",
        "num_warps",
        "o",
        "x",
        "ACT",
    )
    # Triton's own `assert` in parse_options (not a power of two), raised on
    # this miss; like Triton's, it vanishes under `python -O`
    with pytest.raises(AssertionError):
        launch(*_gpu_controls(), 3, o, 1.0, "pos")


def test_declared_knob_stays_out_of_the_render_key(monkeypatch):
    """The live value of a declared knob is not read into the RenderKey.

    So flipping it before the first call builds no second module.
    """
    from triton import knobs

    def build():
        launch = make_launcher(act_store, dynamic_options=("knobs.runtime.debug",))
        return module_of(launch)

    first = build()
    monkeypatch.setattr(knobs.runtime, "debug", not knobs.runtime.debug)
    assert build() is first


def test_declared_knob_only_keys_and_must_match_the_live_value(monkeypatch):
    """A declared knob only keys records, and a miss must match its live value.

    intj never sets a declared knob.  A miss whose value differs from the live
    knob raises and records nothing; each live value compiles its own record,
    and an old value still hits its record after the knob changed.
    """
    from triton import knobs

    monkeypatch.setattr(knobs.runtime, "debug", False)
    compiles, real = [], compiler.triton_load

    def spy(*args, **kwargs):
        compiles.append(knobs.runtime.debug)
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "triton_load", spy)
    launch = make_launcher(
        act_store,
        dynamic_options=("knobs.runtime.debug",),
        options={"num_stages": 1},  # a module of its own: every value compiles here
        return_compiled=True,
    )
    o = torch.zeros(1, device="cuda")
    with pytest.raises(
        ValueError,
        match="dynamic knob 'knobs.runtime.debug' passed True but the current value is False",
    ):
        launch(*_gpu_controls(), True, o, 1.0, "pos")
    assert knobs.runtime.debug is False and compiles == []
    off = launch(*_gpu_controls(), False, o, 1.0, "pos")
    assert compiles == [False] and knobs.runtime.debug is False
    monkeypatch.setattr(knobs.runtime, "debug", True)
    on = launch(*_gpu_controls(), True, o, 1.0, "pos")  # the refused key, now live
    assert compiles == [False, True] and knobs.runtime.debug is True
    assert on is not off and on.metadata.debug and not off.metadata.debug
    assert launch(*_gpu_controls(), False, o, 1.0, "pos") is off  # a hit: no check
    assert compiles == [False, True]


def test_declared_knob_without_an_option_compiles_per_value(monkeypatch):
    """A declared knob that feeds no compile option still compiles per value.

    knobs.compilation.disable_line_info feeds neither a compile option nor the
    specialization: only the knob values in the compile identity keep its two
    values apart.
    """
    from triton import knobs

    launch = make_launcher(
        act_store,
        dynamic_options=("knobs.compilation.disable_line_info",),
        return_compiled=True,
    )
    o = torch.zeros(1, device="cuda")
    monkeypatch.setattr(knobs.compilation, "disable_line_info", False)
    lines = launch(*_gpu_controls(), False, o, 1.0, "pos")
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    bare = launch(*_gpu_controls(), True, o, 1.0, "pos")
    assert launch(*_gpu_controls(), True, o, 1.0, "pos") is bare
    asm = "amdgcn" if "amdgcn" in lines.asm else "ptx"
    assert ".loc" in lines.asm[asm] and ".loc" not in bare.asm[asm]


@needs_hip  # knobs.amd.use_buffer_ops is a HIP knob
def test_declared_knob_reaches_the_specialization(monkeypatch):
    """A declared knob reaches the specialization's compiler input.

    HIP's pointer specialization reads knobs.amd.use_buffer_ops: with the live
    knob matching the passed value, the compiler input follows it.
    """
    from triton import knobs

    launch = make_launcher(
        act_store, dynamic_options=("knobs.amd.use_buffer_ops",), return_compiled=True
    )
    o = torch.zeros(1, device="cuda")
    monkeypatch.setattr(knobs.amd, "use_buffer_ops", True)
    on = launch(*_gpu_controls(), True, o, 1.0, "pos")
    monkeypatch.setattr(knobs.amd, "use_buffer_ops", False)
    off = launch(*_gpu_controls(), False, o, 1.0, "pos")
    assert "tt.pointer_range" in str(on.src.attrs)
    assert "tt.pointer_range" not in str(off.src.attrs)
    assert launch(*_gpu_controls(), False, o, 1.0, "pos") is off


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"dynamic_options": ("knobs.nope.x",)}, "unknown knob"),
        ({"dynamic_options": ("knobs.runtime.nope",)}, "unknown knob"),
        ({"dynamic_options": ("num_warps",), "options": {"num_warps": 4}}, "both"),
        (
            {"dynamic_options": ("knobs.runtime.debug",), "options": {"debug": True}},
            "both",
        ),
        ({"dynamic_options": ("num_warps", "num_warps")}, "repeats"),
        ({"dynamic_options": ("x",)}, "kernel parameter"),
        ({"dynamic_options": ("stream",)}, "not allowed"),
        ({"dynamic_options": ("num_warps",), "no_gpu": True}, "GPU"),
        # final review minor 2: a knob overwrites these outright, so a
        # per-call value would be keyed but never reach the compile
        (
            {"dynamic_options": ("instrumentation_mode",)},
            r"overwritten by 'knobs\.compilation\.instrumentation_mode'",
        ),
        (
            {"dynamic_options": ("fpsan_homomorphic_casts",)},
            r"overwritten by 'knobs\.compilation\.fpsan_homomorphic_casts'",
        ),
    ],
)
def test_dynamic_option_refusals(kwargs, match):
    with pytest.raises(UnsupportedKernel, match=match):
        make_launcher(act_store, **kwargs).__self__.check()


def test_unknown_dynamic_option_is_refused_on_the_first_call():
    launch = make_launcher(act_store, dynamic_options=("num_warpz",))
    with pytest.raises(UnsupportedKernel, match="unknown compile option"):
        launch(*_gpu_controls(), 4, torch.zeros(1, device="cuda"), 1.0, "pos")


@triton.jit
def dyn_axpy(
    o, x, n, ACT: tl.constexpr, DT: tl.constexpr, FN: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    v = FN(tl.load(x + offs, mask=offs < n)).to(DT)
    if ACT == "neg":
        v = -v
    tl.store(o + offs, v, mask=offs < n)


_DYNAMIC = (
    "num_warps",
    "knobs.runtime.debug",
    "knobs.compilation.disable_line_info",
) + (("knobs.amd.use_buffer_ops",) if ON_HIP else ())


def check_dynamic_invariant():
    """Same key => same annotated ASTSource, same canonical options, same knobs."""
    import itertools

    from triton.compiler import make_backend

    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compile_options import canonical_options, knob_options, live_knobs
    from intj.compiler import _split_dynamic
    from intj.specialization import call_layout, compiler_input

    launch = make_launcher(dyn_axpy, dynamic_options=_DYNAMIC)
    module, device = module_of(launch), torch.cuda.current_device()
    params = call_layout(resolve_annotations(dyn_axpy, None))
    target = current_target()
    backend, knobs_now = make_backend(target), live_knobs()
    x = torch.randn(64, device="cuda")
    o = torch.empty_like(x)
    seen = {}
    per_value = [(2, 4)] + [(False, True)] * (len(_DYNAMIC) - 1)
    for dyn in itertools.product(*per_value):
        options, dyn_knobs = _split_dynamic(_DYNAMIC, dyn)
        knob_values = {**knobs_now, **dyn_knobs}
        with live_knob_values(dyn_knobs):
            canonical = canonical_options(
                target, knob_options(dyn_axpy, options, knob_values)
            ).hash()
            for act in ("neg", "".join(["n", "e", "g"]), "pos"):
                for dt in (tl.float32, tl.float16):
                    for fn in (_twice, _thrice, triton.jit(_twice.fn)):
                        public = (o, x, 64, act, dt, fn, 64)
                        key, _ = launch.__self__.spec_key(device, *dyn, *public)
                        truth = (
                            compiler_input(dyn_axpy, params, public, backend),
                            canonical,
                            tuple(sorted(knob_values.items())),
                        )
                        assert seen.setdefault(key, truth) == truth, (
                            "intj key collides for dynamic values"
                        )


def test_dynamic_values_are_never_coarser_than_triton():
    check_dynamic_invariant()


@pytest.mark.parametrize("dropped", _DYNAMIC)
def test_dynamic_invariant_catches_a_dropped_value(monkeypatch, dropped):
    original = specialization._dynamic_key_fields
    monkeypatch.setattr(
        specialization,
        "_dynamic_key_fields",
        lambda name: () if name == dropped else original(name),
    )
    with pytest.raises(AssertionError, match="collides"):
        check_dynamic_invariant()


def test_dynamic_invariant_catches_a_dropped_object_id(monkeypatch):
    monkeypatch.setattr(launcher._Interner, "__call__", lambda self, value: 0)
    with pytest.raises(AssertionError, match="collides"):
        check_dynamic_invariant()


@triton.jit
def warps_store(o, num_warps: tl.constexpr, SCALE: tl.constexpr):
    tl.store(o + tl.arange(0, 64), tl.full([64], num_warps * SCALE, tl.int32))


@pytest.mark.parametrize("declared", [False, True], ids=["argument", "dynamic"])
def test_constexpr_option_parameter_feeds_the_option(declared):
    """A `num_warps: tl.constexpr` parameter is also the compile option.

    As Triton's `k[grid](o, num_warps=8)` makes it: one record per value, each
    compiled with that many warps.  Declared in dynamic_options, its value
    moves to the dynamic values and leaves the kernel arguments.
    """
    launch = make_launcher(
        warps_store,
        dynamic_options=("num_warps",) if declared else (),
        return_compiled=True,
    )
    launch.__self__.build()  # the build sets the signature
    names = ("num_warps", "o", "SCALE") if declared else ("o", "num_warps", "SCALE")
    assert tuple(inspect.signature(launch).parameters)[3:] == names

    def call(warps):
        args = (warps, o, 1) if declared else (o, warps, 1)
        return launch(*_gpu_controls(), *args)

    o = torch.zeros(64, device="cuda", dtype=torch.int32)
    records = {}
    for warps in (2, 4, 8):
        records[warps] = call(warps)
        assert records[warps].metadata.num_warps == warps
        torch.cuda.synchronize()
        assert (o == warps).all()
    assert len({id(r) for r in records.values()}) == 3
    assert call(2) is records[2]


def test_baked_constexpr_option_parameter_feeds_its_value():
    launch = make_launcher(
        warps_store,
        annotations={"num_warps": Arg(value=8)},
        return_compiled=True,
    )
    o = torch.zeros(64, device="cuda", dtype=torch.int32)
    assert launch(*_gpu_controls(), o, 3).metadata.num_warps == 8
    torch.cuda.synchronize()
    assert (o == 24).all()


def test_static_option_naming_a_constexpr_parameter_bakes_it():
    launch = make_launcher(warps_store, options={"num_warps": 8}, return_compiled=True)
    launch.__self__.build()
    assert tuple(inspect.signature(launch).parameters)[3:] == ("o", "SCALE")
    o = torch.zeros(64, device="cuda", dtype=torch.int32)
    assert launch(*_gpu_controls(), o, 3).metadata.num_warps == 8
    torch.cuda.synchronize()
    assert (o == 24).all()


@pytest.mark.parametrize(
    "given",
    [{"options": {"SCALE": 2}}, {"dynamic_options": ("SCALE",)}],
    ids=["options", "dynamic"],
)
def test_constexpr_that_is_no_compile_option_is_refused_as_one(given):
    """Whether a name is a compile option needs the target: the first call refuses."""
    launch = make_launcher(warps_store, **given)
    launch.__self__.check()
    with pytest.raises(
        UnsupportedKernel, match=r"unknown compile option\(s\) \['SCALE'\]"
    ):
        launch(*_gpu_controls(), torch.zeros(64, device="cuda"), 4)


@pytest.mark.parametrize(
    "given, match",
    [
        ({"dynamic_options": ("o",)}, "'o' is a runtime kernel parameter"),
        (
            {
                "options": {"num_warps": 8},
                "annotations": {"num_warps": Arg(value=4)},
            },
            r"options \['num_warps'\] also named in annotations",
        ),
        (
            {
                "dynamic_options": ("num_warps",),
                "annotations": {"num_warps": Arg(value=4)},
            },
            "'num_warps' is also baked",
        ),
        (
            {
                "dynamic_options": ("num_warps",),
                "annotations": {"num_warps": Arg(type=tl.int32)},
            },
            "'num_warps' takes no annotation",
        ),
    ],
    ids=["runtime", "options-baked", "dynamic-baked", "dynamic-typed"],
)
def test_option_parameter_misuse_is_refused_at_check(given, match):
    with pytest.raises(UnsupportedKernel, match=match):
        make_launcher(warps_store, **given).__self__.check()


def test_grids_read_a_dynamic_option_parameter():
    o = torch.zeros(64, device="cuda", dtype=torch.int32)
    seen = []

    def remember(meta):
        seen.append(meta["num_warps"])
        return (1,)

    by_py = make_launcher(warps_store, dynamic_options=("num_warps",), grid_py=remember)
    by_py(torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, 4, o, 1)
    assert seen == [4]

    def grid(num_warps: int):
        return (num_warps // 8,)

    by_cpp = make_launcher(warps_store, dynamic_options=("num_warps",), grid_cpp=grid)
    device, stream = (
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
    )
    o.zero_()
    by_cpp(device, stream, 4, o, 1)  # a zero-volume grid: nothing runs
    torch.cuda.synchronize()
    assert (o == 0).all()
    by_cpp(device, stream, 8, o, 1)
    torch.cuda.synchronize()
    assert (o == 8).all()


@triton.jit
def option_axpy(
    o, x, n, num_warps: tl.constexpr, num_stages: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    tl.store(o + offs, tl.load(x + offs, mask=offs < n) * num_stages, mask=offs < n)


def check_option_parameter_invariant(dynamic=()):
    """Asserts that option parameters keep the key no coarser than Triton's.

    Same key => same annotated ASTSource and same canonical options, the
    options being what Triton's keyword call makes of the parameters; and the
    launcher really compiles with them.  `dynamic` names the ones passed as
    dynamic values instead of kernel arguments.
    """
    from triton.compiler import make_backend

    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compile_options import canonical_options, knob_options, live_knobs
    from intj.specialization import call_layout, compiler_input

    launch = make_launcher(option_axpy, dynamic_options=dynamic, return_compiled=True)
    module, device = module_of(launch), torch.cuda.current_device()
    params = call_layout(resolve_annotations(option_axpy, None))
    names = option_axpy.arg_names
    target = current_target()
    backend, knobs_now = make_backend(target), live_knobs()
    x = torch.randn(64, device="cuda")
    o = torch.empty_like(x)
    seen = {}
    for warps, stages, block in itertools.product((2, 4), (1, 2), (64, 128)):
        public = (o, x, 64, warps, stages, block)
        options = {"num_warps": warps, "num_stages": stages}
        call = (
            *(public[names.index(n)] for n in dynamic),
            *(v for n, v in zip(names, public) if n not in dynamic),
        )
        key, _ = launch.__self__.spec_key(device, *call)
        truth = (
            compiler_input(option_axpy, params, public, backend),
            canonical_options(
                target, knob_options(option_axpy, options, knobs_now)
            ).hash(),
        )
        assert seen.setdefault(key, truth) == truth, "intj key collides"
        md = launch(*_gpu_controls(), *call).metadata
        assert (md.num_warps, md.num_stages) == (warps, stages), "option not fed"


@pytest.mark.parametrize("dynamic", [(), ("num_warps",), ("num_stages", "num_warps")])
def test_option_parameters_are_never_coarser_than_triton(dynamic):
    check_option_parameter_invariant(dynamic)


def test_option_parameter_invariant_catches_a_dropped_dynamic_value(monkeypatch):
    original = specialization._dynamic_key_fields
    monkeypatch.setattr(
        specialization,
        "_dynamic_key_fields",
        lambda name: () if name == "num_warps" else original(name),
    )
    with pytest.raises(AssertionError, match="collides"):
        check_option_parameter_invariant(("num_warps",))


def test_option_parameter_invariant_catches_an_unfed_option(monkeypatch):
    # the key is unchanged, so a fresh module table keeps the loaded module's
    # compile function (built unmutated) out of the way
    monkeypatch.setattr(render_module, "_LOADED", {})
    monkeypatch.setattr(
        compile_options, "parameter_options", lambda backend, params: ()
    )
    with pytest.raises(AssertionError, match="option not fed"):
        check_option_parameter_invariant()
