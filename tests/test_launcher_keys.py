# pyright: standard
"""Compiler-input invariants, render keys, the runtime maps and the dtype tables.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import json
import os
import pathlib
import subprocess
import sys
import sysconfig
import types

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pyright: ignore[reportMissingImports]  # dependency on Python <3.11

import pytest
import torch
import triton
import triton.language as tl

import intj
import intj.backend
from intj import make_launcher
from intj import (
    ASSUME,
    DIV16,
    NEVER,
    ONE,
    RANGE32,
    Param,
    POWER_OF_TWO_OR_ZERO,
)
from intj.launcher import (
    UnsupportedKernel,
    module_of,
    override_compile,
)
from knob_helpers import (
    POINTER_RANGE,
    needs_pointer_range,
)
from intj.render import module as render_module
from intj.render.build import build, compiler_identity
from intj.render.key import (
    Grid,
    GridCode,
    LauncherParamDynamicOption,
)
from intj.render.plan import RenderPlan
from intj.scalar_types import NDTYPES, dtype_code, dtype_index_table
from test_launcher import (
    _OnConstexpr,
    _make_render_key,
    _unwrap,
    keyed_store,
    scale,
)

# the fixtures this file's tests take as parameters
from test_launcher import (
    pointer_kernel,  # noqa: F401
    scalar_kernel,  # noqa: F401
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


def _recording_input_launcher(kernel, annotation, *, no_gpu, render_keys):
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
    from intj.compiler import KernelCompiler, compiler_input
    from triton.backends.compiler import GPUTarget
    from triton.compiler import make_backend

    native = make_launcher(
        kernel,
        annotations={"x": annotation},
        no_gpu=no_gpu,
        verify_annotation=True,
    )
    module_of(native)
    key = render_keys[-1]
    backend = make_backend(
        GPUTarget("hip", "gfx942", 64) if no_gpu else current_target()
    )
    state = native.__self__._compile_state
    assert isinstance(state, KernelCompiler)
    real_compile = state.compile_miss
    calls = []

    def input_of(*args):
        return compiler_input(
            kernel,
            key.plan.variable_args,
            args,
            backend,
            baked_params=key.plan.baked_params,
        )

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
            Param(param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            ((2, 3), (2**31, 2**31 + 1), (2**63, 2**63 + 1)),
            "signature",
            id="ordinary-descriptor",
        ),
        pytest.param(
            Param(type=tl.int32), ((1, 1), (2, 3)), "signature", id="equal-one"
        ),
        pytest.param(
            Param(type=tl.int32),
            ((16, 32), (17, 33)),
            "attrs",
            id="scalar-alignment",
        ),
        pytest.param(
            _OnConstexpr(Param()),
            ((False, False), (0, 0), (0.0, 0.0)),
            "canonical_constants",
            id="constexpr-descriptor",
        ),
        pytest.param(
            _OnConstexpr(Param(type=tl.float64)),
            ((0.0, 0.0), (-0.0, -0.0)),
            "canonical_constants",
            id="float64-sign",
        ),
        *[
            pytest.param(
                _OnConstexpr(Param(type=getattr(tl, f"int{width}"))),
                ((1, 1), (2, 2)),
                "canonical_constants",
                id=f"payload-{width}",
            )
            for width in (8, 16, 32, 64)
        ],
        pytest.param(
            _OnConstexpr(
                Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME})
            ),
            ((0, 0), (1, 1), (-1, -1), (2, 2)),
            "canonical_constants",
            id="power-payload",
        ),
    ],
)
def test_runtime_compiler_input_invariant(
    tmp_path,
    scalar_kernel,
    render_keys,
    no_gpu,
    annotation,
    groups,
    field,
):
    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, render_keys=render_keys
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
    tmp_path, pointer_kernel, monkeypatch, render_keys, fact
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
        tmp_path, pointer_kernel, render_keys, False, Param(), groups, field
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
        (
            Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
            (7, 9),
            "i32",
            (),
            (),
        ),
        (Param(type=tl.float64), (1.25, 2.5), "fp64", (), ()),
        (
            Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: ASSUME, RANGE32: ASSUME},
            ),
            (None, 0),
            "*fp32",
            (),
            (((0,), (("tt.divisibility", 16), ("tt.pointer_range", 32))),),
        ),
        (
            _OnConstexpr(Param(type=None)),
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
    render_keys,
    no_gpu,
    annotation,
    values,
    signature,
    constants,
    attrs,
):
    """A key holding only the device byte compiles once, with the declared input."""
    from intj.compiler import CompilerInput

    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    native, compiler_input, calls = _recording_input_launcher(
        scalar_kernel, annotation, no_gpu=no_gpu, render_keys=render_keys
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
    from intj.render.plan import _launcher_params, _spec_key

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

    params, _, _ = _launcher_params(resolve_annotations(module.k, None))
    fields, device_offset, nwords = _spec_key(params)
    offsets = {(f.owner, f.kind): f.offset for f in fields}

    assert [p.name for p in params] == names + cxnames
    assert [p.index for p in params] == list(range(nparams + nconstexpr))
    assert [p.call_index for p in params] == list(range(nparams + nconstexpr))
    assert [offsets[p.index, "descriptor"] for p in params[:nparams]] == [
        8 * nconstexpr + i for i in range(nparams)
    ]
    assert [offsets[p.index, "payload"] for p in params[nparams:]] == [
        8 * i for i in range(nconstexpr)
    ]
    assert device_offset == 8 * nconstexpr + nparams + nconstexpr
    assert nwords == (device_offset + 8) // 8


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

    monkeypatch.setattr(render_module, "load", capture)
    with pytest.raises(Captured):
        module_of(make_launcher(scalar_kernel, no_gpu=True))
    assert len(keys) == 1
    assert keys[0].compiler == compiler_identity("c++")
    assert keys[0].intj_sources == render_module.intj_sources()
    assert "-fvisibility=hidden" in keys[0].build_flags
    # the block layout the launch path's measurements rely on is keyed too
    assert "-freorder-blocks-algorithm=simple" in keys[0].build_flags


_GRID_CPP = Grid(
    "cpp",
    code=GridCode(
        (),
        (
            "  int64_t gv_0 = 1;",
            "  if (intj_grid_output(gv_0, &dims[0]) != 0) return -1;",
        ),
    ),
)


@pytest.mark.parametrize(
    "plan_overrides,key_overrides",
    [
        ({"key_fields": (), "device_offset": 0, "nwords": 5}, {}),
        ({"dynamic_options": (LauncherParamDynamicOption("num_warps", 0),)}, {}),
        ({}, {"compiler": ("gcc", "14")}),
        (
            {
                "grid": Grid(
                    "cpp",
                    code=GridCode(
                        (), ("  if (intj_grid_output(2, &dims[0]) != 0) return -1;",)
                    ),
                )
            },
            {},
        ),
    ],
)
def test_value_types_compare_hash_and_serialize(plan_overrides, key_overrides):
    """A `RenderKey` carries only immutable fields, so it behaves as a value.

    A list field anywhere in it would compare fine and raise on hash().
    """
    one = _make_render_key(plan_overrides={"grid": _GRID_CPP})
    same = _make_render_key(plan_overrides={"grid": _GRID_CPP})
    other = _make_render_key(
        plan_overrides={"grid": _GRID_CPP, **plan_overrides}, **key_overrides
    )
    assert one == same and one != other
    assert hash(one) == hash(same) and hash(one) != hash(other)
    assert len({one: 1, same: 2, other: 3}) == 2
    dump = lambda v: json.dumps(dataclasses.asdict(v), sort_keys=True)  # noqa: E731
    assert dump(one) == dump(same) and dump(one) != dump(other)


def test_render_key_digest_tracks_every_field():
    def variants(obj):
        for field in dataclasses.fields(obj):
            value = getattr(obj, field.name)
            if isinstance(value, bool):
                changed = not value
            elif isinstance(value, str):
                changed = "zz"
            elif isinstance(value, int):
                changed = value + 1
            elif isinstance(value, tuple):
                changed = value + ("zz",)
            elif isinstance(value, RenderPlan):
                changed = dataclasses.replace(value, nwords=value.nwords + 1)
            else:
                changed = (1, 2)
            yield field.name, dataclasses.replace(obj, **{field.name: changed})

    key = _make_render_key()
    for name, other in variants(key):
        assert other.digest() != key.digest(), name
    for name, plan in variants(key.plan):
        assert dataclasses.replace(key, plan=plan).digest() != key.digest(), name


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
        annotations={"K": Param(type=tl.int8)},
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
def test_rendered_key_puts_every_byte_where_python_says(tmp_path, nparams, render_keys):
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
        f"C{bits}": intj.Param(type=getattr(tl, f"int{bits}"))
        for bits in (64, 32, 16, 8)
    }
    launch = make_launcher(kernel.k, annotations=annotation)
    module = module_of(launch)
    plan = render_keys[-1].plan
    source = pathlib.Path(str(module.__file__)).with_name("k.cpp").read_text()
    pack = source[
        source.index("static INTJ_ALWAYS_INLINE int intj_pack") : source.index(
            '#include "intj_module_body.h"'
        )
    ]
    assert "((uint8_t *)key)" not in pack
    assert "intj_key_store16" not in pack and "intj_key_store32" not in pack
    for word in range(plan.nwords):
        assert pack.count(f"intj_key_store64(key + {word}, key_word_{word});") == 1

    b_i32 = 128  # INTJ_B_I32, +1 when the value is divisible by 16
    args = [3 + 2 * i for i in range(nparams)] + [
        0x0102030405060708,
        0x10203040,
        0x1234,
        0x42,
    ]
    blob, np_ = launch.__self__.spec_key(0, *args)

    assert (len(blob), np_) == (plan.nwords * 8, nparams)
    for param in plan.variable_args[:nparams]:
        (field,) = plan.field_map(param.index).values()
        assert (field.kind, field.width) == ("descriptor", 1)
        assert blob[field.offset] == b_i32
    for param, value, width in zip(
        plan.variable_args[nparams:], args[nparams:], (8, 4, 2, 1)
    ):
        (field,) = plan.field_map(param.index).values()
        assert (field.kind, field.width) == ("payload", width)
        assert blob[field.offset : field.offset + width] == value.to_bytes(
            width, "little"
        )
    assert blob[plan.device_offset] == 0
    assert blob[plan.device_offset + 1 :] == bytes(len(blob) - plan.device_offset - 1)

    for i in range(nparams):
        alt = list(args)
        alt[i] = 16
        other, _ = launch.__self__.spec_key(0, *alt)
        offset = plan.field_map(plan.variable_args[i].index)["descriptor"].offset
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
                '#include "intj_module_body.h"'
            )
        ]

        assert "intj_pack_auto_argument(" in pack
        assert "intj_decode_argument(" not in pack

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


def test_constexpr_refuses_tl_dtype_subclasses():
    """Subclasses like tl.pointer_type omit fields (address_space) from .name."""

    @triton.jit
    def cx_kernel(T: tl.constexpr):
        pass

    launch = make_launcher(cx_kernel, no_gpu=True)
    assert launch.__self__.spec_key(0, tl.float16)[1] == 0
    for bad in (
        tl.pointer_type(tl.float16, address_space=1),
        tl.pointer_type(tl.float16, address_space=3),
        tl.block_type(tl.float16, [16]),
    ):
        with pytest.raises(TypeError, match="unsupported argument 'T'"):
            launch.__self__.spec_key(0, bad)
