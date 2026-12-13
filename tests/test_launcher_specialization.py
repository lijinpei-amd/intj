# pyright: standard
"""Launcher keys and checks of constexpr and ordinary parameters, compared with Triton.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import ctypes
import dis
import functools
import inspect
import pathlib
import struct
import sys
import types

import pytest
import torch
import triton.language as tl

from intj import make_launcher
from intj import backend as backends
from intj import (
    ASSUME,
    DIV16,
    NEVER,
    ONE,
    RANGE32,
    Param,
    POWER_OF_TWO_OR_ZERO,
    PTR_RANGE,
    RUNTIME,
)
from intj.launcher import (
    UnsupportedKernel,
    module_of,
    override_compile,
)
from intj.render import module as render_module
from intj.render.build import RUNTIME as RUNTIME_DIR
from intj.render.build import build
from test_launcher import (
    _kernel_from_source,
    _make_render_key,
    launch,
    scale,
)

# the fixtures this file's tests take as parameters
from test_launcher import (
    bound_kernel,  # noqa: F401
    device_kernel,  # noqa: F401
    pointer_kernel,  # noqa: F401
    power_kernel,  # noqa: F401
    scalar_kernel,  # noqa: F401
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


def test_repeated_key_uses_last_lookup_before_hash(tmp_path):
    # the same kernel name as the fixture, with `x` a tl.constexpr
    device_kernel = _kernel_from_source(
        tmp_path, "device_kernel", "x: triton.language.constexpr"
    )
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        annotations={"x": Param(type=tl.int32)},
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

    body = (RUNTIME_DIR / "intj_module_body.h").read_text()
    call = body[
        body.index("static PyObject *intj_call") : body.index(
            "static PyObject *intj_bound_entry"
        )
    ]
    walk_body = body[
        body.index("static INTJ_ALWAYS_INLINE intj_kernel *intj_lookup") : body.index(
            "static int intj_fill"
        )
    ]
    assert "intj_lookup(" in call
    assert "intj_cache_lookup(&bound->cache, key)" in walk_body
    assert "intj_hash(key)" not in call and "intj_hash(key)" not in walk_body


def test_retry_and_reentrant_miss(tmp_path):
    device_kernel = _kernel_from_source(
        tmp_path, "device_kernel", "x: triton.language.constexpr"
    )
    launch = make_launcher(
        device_kernel,
        no_gpu=True,
        annotations={"x": Param(type=tl.int32)},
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
    from intj.render.plan import _launcher_params, _spec_key

    backend = BACKENDS.get(backend_name, HOST)
    variable_args, _, _ = _launcher_params(
        resolve_annotations(
            device_kernel,
            {"x": Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER})},
        )
    )
    key_fields, device_offset, nwords = _spec_key(variable_args)
    key = _make_render_key(
        plan_overrides=dict(
            variable_args=variable_args,
            key_fields=key_fields,
            device_offset=device_offset,
            nwords=nwords,
        ),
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
    assert f'#define INTJ_LAUNCH_SYMBOL "{backend.launch_symbol}"' in source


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
            Param(type=tl.int8, param_spec={ONE: NEVER, DIV16: NEVER}),
            True,
            TypeError,
            "type",
        ),
        (
            "x",
            Param(type=tl.int8, param_spec={ONE: NEVER, DIV16: NEVER}),
            128,
            OverflowError,
            "range",
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={ONE: ASSUME}),
            2,
            ValueError,
            "equal_to_one",
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={DIV16: ASSUME}),
            17,
            ValueError,
            "aligned_16",
        ),
        (
            "x: triton.language.constexpr",
            Param(type=tl.int8, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
            3,
            ValueError,
            "power_of_two_or_zero",
        ),
    ],
)
def test_checked_failures_precede_cold_and_hot_lookup(
    tmp_path, signature, annotation, bad, error, constraint
):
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
            Param(type=tl.int8, value=128, param_spec={ONE: NEVER, DIV16: NEVER}),
            "fit type",
        ),
        ("x", Param(type=tl.int32, param_spec={ONE: ASSUME}, value=2), "equal_to_one"),
        ("x", Param(type=tl.int32, param_spec={DIV16: ASSUME}, value=17), "aligned_16"),
        (
            "x: triton.language.constexpr",
            Param(type=tl.int8, value=3, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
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
            "x": Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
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
        annotations={
            "N": Param(
                type=(tl.int64, tl.uint64), param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}
            )
        },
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
        Param(param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
        Param(type=(tl.int64, tl.uint64), param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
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
        annotations={"N": Param(type=dtype)},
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


@pytest.mark.parametrize("annotation", [None, Param()])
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
        annotations={"N": Param(type=choices)},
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
        annotations={"N": Param(type=(None, tl.int1, tl.int8, tl.float64))},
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
        annotations={"N": Param(type=(None, tl.int1, tl.int8, tl.uint8))},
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
        annotations={"N": Param(type=None)},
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
        annotations={"p": Param(value=value)},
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
        (Param(type=tl.int1), (False, True)),
        (Param(type=tl.float64), (-0.0, 0.0, 1.0, 1.0 + 2**-52)),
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
        annotations={"N": Param(type=tl.float64)},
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
            annotations={"N": Param(type=tl.dtype(name))},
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
        annotations={"N": Param(type=dtype, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME})},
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
        annotations={
            "N": Param(type=tl.int8, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME})
        },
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
        Param(value=2**64),
        Param(value=-(2**63) - 1),
        Param(type=tl.int8, value=128),
        Param(type=tl.uint8, value=-1),
        Param(type=tl.int8, value=3, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
        Param(value=True, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
        Param(value=2**64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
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
                    "N": Param(
                        type=(tl.int8, tl.uint64),
                        param_spec={POWER_OF_TWO_OR_ZERO: ASSUME},
                    )
                },
                verify_annotation=verify,
                no_gpu=True,
            )
        )
        source = (
            pathlib.Path(str(module.__file__)).with_name("power_kernel.cpp").read_text()
        )
        assert source.count("INTJ_UNLIKELY(!(") == (2 if verify else 0)
        assert source.count("intj_decode_constexpr(") == 1


def test_constexpr_callback_receives_original_objects(power_kernel):
    launch = make_launcher(
        power_kernel,
        annotations={"N": Param(type=(tl.int8, tl.int64, tl.float64))},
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
        (Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}), 7, 2**31),
        (Param(type=tl.int1), True, 1),
        (Param(type=tl.float64), 1.25, 1),
        (Param(type=None), None, 0),
        (
            Param(type=(tl.int32, tl.float32), param_spec={ONE: NEVER, DIV16: NEVER}),
            7,
            None,
        ),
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
        annotations={"x": Param(type=dtype, param_spec={ONE: NEVER, DIV16: NEVER})},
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
        annotations={"x": Param(type=tl.int8, param_spec={ONE: NEVER, DIV16: NEVER})},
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
            "x": Param(
                type=(tl.int8, tl.int64, tl.float64),
                param_spec={ONE: NEVER, DIV16: NEVER},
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
        annotations={"x": Param(type=tl.int8, param_spec={DIV16: ASSUME})},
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
            "x": Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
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
            "x": Param(
                type=(tl.pointer_type(tl.float8e4b15), tl.int32),
                param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER},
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
        annotations={"x": Param(param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER})},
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
            annotations={"x": Param(param_spec=spec)},
            no_gpu=True,
        )
        assert launch.__self__.spec_key(0, small) == launch.__self__.spec_key(0, large)
        with monkeypatch.context() as ranged_backend:
            ranged_backend.setattr(backends.HOST, "pointer_range", True)
            ranged_launch = make_launcher(
                pointer_kernel,
                annotations={"x": Param(param_spec=spec)},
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
    """`Param(param_spec={PTR_RANGE: RUNTIME})`: a tensor's `ptr_range()` decides its range bit."""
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
            annotations={
                "x": Param(param_spec={PTR_RANGE if on else RANGE32: RUNTIME})
            },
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
            annotations={"x": Param(param_spec={ONE: ASSUME, DIV16: ASSUME})},
            no_gpu=True,
        ).__self__.check()
    equal = make_launcher(
        scalar_kernel,
        annotations={"x": Param(type=tl.int32, param_spec={ONE: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    assert equal.__self__.spec_key(0, 1)[1] == 0
    with pytest.raises(ValueError, match="x.*equal_to_one"):
        equal(0, 0, 1, 2)
    pointer = make_launcher(
        pointer_kernel,
        annotations={
            "x": Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: ASSUME, RANGE32: ASSUME},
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
    # Null pointers (None / 0) pass without reading uninitialized storage_nbytes.
    assert pointer.__self__.spec_key(0, None) == (bytes(8), 1)
    assert pointer.__self__.spec_key(0, 0) == (bytes(8), 1)


@pytest.mark.parametrize("fact", [RANGE32, PTR_RANGE])
def test_checked_pointer_range_assume_handles_null_and_rejects_raw_address(
    tmp_path, fact
):
    import subprocess

    from intj.launcher_base import python_include
    from intj.render import build as render_build
    from test_launcher import _module_from_source

    typed_ptr_range = _module_from_source(
        tmp_path / "typed_ptr_range.py",
        "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef typed_ptr_range(x: tl.pointer_type(tl.float32)):\n    pass\n",
    ).typed_ptr_range

    launch = make_launcher(
        typed_ptr_range,
        annotations={"x": Param(param_spec={fact: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    assert launch.__self__.spec_key(0, None)[1] == 1
    assert launch.__self__.spec_key(0, 0)[1] == 1
    assert launch.__self__.spec_key(0, torch.empty(8))[1] == 1
    # A raw non-zero address has no storage size to verify against 2 GiB.
    with pytest.raises(ValueError, match="x.*pointer_range_32"):
        launch(0, 0, 1, 16)
    with pytest.raises(ValueError, match="x.*pointer_range_32"):
        launch(0, 0, 1, torch.empty(2**29, dtype=torch.float32))
    # Generated source must compile cleanly under -Wmaybe-uninitialized.
    mod_file = pathlib.Path(str(module_of(launch).__file__))
    cpp = mod_file.with_name("typed_ptr_range.cpp")
    flags = render_build.build_flags(
        render_module._torch_version(),
        render_module._triton_identity(),
        render_module._cxx_abi(),
    )
    subprocess.run(
        [
            render_build.compiler_path("c++"),
            "-O2",
            "-Wall",
            "-Wuninitialized",
            "-Wmaybe-uninitialized",
            "-Werror",
            "-Wno-unused-but-set-variable",
            "-c",
            str(cpp),
            "-o",
            str(tmp_path / "check.o"),
            f"-I{python_include()}",
            *(f"-I{d}" for d in flags["include_dirs"]),
            *flags["ccflags"],
        ],
        check=True,
    )


def test_meta_tensor_slice_pointer_alignment(pointer_kernel):
    launch = make_launcher(pointer_kernel, no_gpu=True)
    base = torch.empty(10, dtype=torch.float32, device="meta")
    unaligned = base[2:]  # data_ptr == 8
    aligned = base[4:]  # data_ptr == 16
    assert unaligned.data_ptr() % 16 != 0 and aligned.data_ptr() % 16 == 0
    assert launch.__self__.spec_key(0, unaligned) != launch.__self__.spec_key(
        0, aligned
    )
    assert launch.__self__.spec_key(0, base) == launch.__self__.spec_key(0, aligned)


@pytest.mark.parametrize("value,slots", [(7, 3), (None, 2), (True, 3), (-0.0, 3)])
def test_baked_argument_removes_public_value_and_key(bound_kernel, value, slots):
    launch = make_launcher(
        bound_kernel,
        # NEVER for each fact the baked value's type holds: an int's two
        annotations={
            "p": Param(
                value=value,
                param_spec={ONE: NEVER, DIV16: NEVER} if type(value) is int else {},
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
        annotations={"x": Param(type=tl.float64, value=value)},
        no_gpu=True,
    )
    assert launch(0, 0, 1) is None
    assert launch.__self__.spec_key(0) == (bytes(8), 1)
    path = pathlib.Path(str(module_of(launch).__file__))
    assert f"UINT64_C(0x{bits})" in path.with_name("scalar_kernel.cpp").read_text()


def test_annotation_module_identity(scalar_kernel):
    annotations = [
        Param(type=(tl.int32, tl.float32), param_spec={ONE: NEVER, DIV16: NEVER}),
        Param(
            type=(tl.float32, tl.int32, tl.int32), param_spec={ONE: NEVER, DIV16: NEVER}
        ),
        Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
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
            annotations={"x": Param(type=tl.int32, param_spec={DIV16: ASSUME})},
            verify_annotation=verify,
            no_gpu=True,
        )
        path = pathlib.Path(str(module_of(launch).__file__))
        sources.append(path.with_name("scalar_kernel.cpp").read_text())
    checked, unchecked = sources
    assert checked.count("INTJ_UNLIKELY(!(") == 3
    assert "INTJ_UNLIKELY(!(" not in unchecked
    assert "aligned_16" not in unchecked
    assert checked.count("intj_decode_argument(") == 1
    assert unchecked.count("intj_decode_argument(") == 1


def test_no_gpu_skips_target_driver_compile_and_launch(monkeypatch, render_keys):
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
    key = render_keys[-1]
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
