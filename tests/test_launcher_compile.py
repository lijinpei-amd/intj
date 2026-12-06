# pyright: standard
"""Launches compared with Triton's own: grids, compile options, built modules.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import pathlib

import pytest
import torch
import triton

from intj import compile_options, compiler, make_launcher
from intj import Param
from intj.launcher import (
    UnsupportedKernel,
    module_of,
    override_compile,
)
from knob_helpers import triton_specialization
from intj.render import module as render_module
from test_launcher import (
    axpy,
    check_matches_triton,
    gluon_copy,
    launch,
    matmul,
    scale,
    scale_nospec,
    write_program_ids,
)

# the fixtures this file's tests take as parameters
from test_launcher import (
    power_kernel,  # noqa: F401
    scalar_kernel,  # noqa: F401
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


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


def test_gluon_and_triton_reuse_launcher_binary():
    plain = triton.jit(
        gluon_copy.fn  # pyright: ignore[reportFunctionMemberAccess]  # Gluon wraps the function at runtime
    )
    gluon_module = module_of(make_launcher(gluon_copy, no_gpu=True))
    triton_module = module_of(make_launcher(plain, no_gpu=True))
    assert gluon_module.__file__ == triton_module.__file__
    assert gluon_module is not triton_module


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


def test_grid_y_and_z_dimensions():
    """gy and gz must reach the kernel in the right order."""
    launcher = make_launcher(write_program_ids)
    o = torch.zeros(2 * 3 * 64, device="cuda", dtype=torch.int32)
    check_matches_triton(write_program_ids, launcher, (1, 3, 2), (o, 64, 3 * 64, 64), 0)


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


def test_newer_triton_fpsan_knob_is_baked_into_compile_options(
    scalar_kernel, monkeypatch
):
    from triton import knobs

    seen = {}

    class Captured(Exception):
        pass

    def capture(option, b, stub):
        seen.update(
            compile_options.knob_options(
                option.jit_func, b.compile_options.base, b.compile_options.knobs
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
    first_module, second_module = module_of(first), module_of(second)
    assert first_module is not second_module
    assert first_module.__file__ == second_module.__file__
    first_state = first.__self__._compile_state
    second_state = second.__self__._compile_state
    assert isinstance(first_state, compiler.KernelCompiler)
    assert isinstance(second_state, compiler.KernelCompiler)
    assert first_state is not second_state
    assert first is not second  # each launcher owns its cache


def test_compile_override_is_private_and_restores_built_launcher(power_kernel):
    first = make_launcher(power_kernel, no_gpu=True, annotations={"N": Param()})
    second = make_launcher(power_kernel, no_gpu=True, annotations={"N": Param()})
    module = module_of(first)
    assert module_of(second).__file__ == module.__file__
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
    """A new module from a cached .so skips rendering and compilation."""
    import intj.render.build as render_build

    module_of(make_launcher(scale, options={"num_stages": 5}))

    def fail(*args, **kwargs):
        raise AssertionError("rebuilt a module that was already on disk")

    monkeypatch.setattr(render_build, "build", fail)
    module_of(make_launcher(scale, options={"num_stages": 5}))


def test_modules_stay_out_of_the_import_system():
    """Each launcher loads a fresh module outside sys.modules.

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

    second = module_of(make_launcher(scale, options={"num_stages": 6}))
    assert second.__file__ == first.__file__  # same .so ...
    assert second is not first  # ... but a module of its own

    reference = weakref.ref(second)
    del second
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


def test_device_above_255_is_refused(axpy_launcher):
    """One byte holds the device, so 256 would alias 0 -- a wrong-context launch."""
    x = torch.randn(64, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    for device in (256, -1):
        with pytest.raises(TypeError, match=r"\[0, 256\)"):
            axpy_launcher(device, stream, (1,), x, x, x, 64, 1.5, True, None, 128)


def test_launch_correctness_on_views(scale_launcher):
    launcher = scale_launcher
    x = torch.randn(1024, device="cuda")
    o = torch.empty(1024, device="cuda")
    check_matches_triton(scale, launcher, (8,), (x, o, 1024, 2.0, 128), 1)
    check_matches_triton(scale, launcher, (8,), (x[1:], o, 1023, 2.0, 128), 1)
