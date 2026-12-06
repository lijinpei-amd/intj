# pyright: standard
"""Callable and explicit-dimension launch grids."""

import builtins
import dataclasses
import gc
import importlib.util
import inspect
import weakref

import pytest
import torch
import triton
import triton.language as tl

from intj import DIV16, NEVER, RANGE32, Param, make_launcher
from intj.launcher import UnsupportedKernel, module_of, override_compile


GLOBAL_GRID_OFFSET = 1


@triton.jit
def write_programs(out, X, Y):
    x = tl.program_id(0)
    y = tl.program_id(1)
    z = tl.program_id(2)
    tl.store(out + x + X * (y + Y * z), 1)


# `write_programs` with `X` a tl.constexpr, for the tests that bake it: an
# annotation no longer turns a runtime parameter into a constexpr
@triton.jit
def write_programs_baked(out, X: tl.constexpr, Y):
    x = tl.program_id(0)
    y = tl.program_id(1)
    z = tl.program_id(2)
    tl.store(out + x + X * (y + Y * z), 1)


@pytest.mark.gpu
@pytest.mark.parametrize("dimensions,shape", [(1, (3,)), (2, (3, 2)), (3, (3, 2, 4))])
def test_grid_arg_num_passes_each_requested_dimension(dimensions, shape):
    launcher = make_launcher(write_programs, grid_arg_num=dimensions)
    out = torch.zeros(24, device="cuda", dtype=torch.int32)
    launcher(
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        *shape,
        out,
        3,
        2,
    )
    torch.cuda.synchronize()
    count = 3 if dimensions == 1 else 6 if dimensions == 2 else 24
    torch.testing.assert_close(out[:count], torch.ones_like(out[:count]))
    torch.testing.assert_close(out[count:], torch.zeros_like(out[count:]))


@pytest.mark.gpu
def test_decorator_factory_form_matches_call_form_with_grid_arg_num():
    """The decorator-factory form builds the same launcher as the call form.

    `@make_launcher(grid_arg_num=1)` on a stacked def builds the same launcher as
    `make_launcher(kernel, grid_arg_num=1)`.
    """

    @make_launcher(grid_arg_num=1)
    @triton.jit
    def deco_write_programs(out, X, Y):
        x = tl.program_id(0)
        y = tl.program_id(1)
        z = tl.program_id(2)
        tl.store(out + x + X * (y + Y * z), 1)

    out = torch.zeros(24, device="cuda", dtype=torch.int32)
    deco_write_programs(
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        3,
        out,
        3,
        2,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out[:3], torch.ones_like(out[:3]))
    torch.testing.assert_close(out[3:], torch.zeros_like(out[3:]))


def test_grid_arg_num_zero_skips_launch_and_argument_decode():
    launcher = make_launcher(write_programs, grid_arg_num=2, no_gpu=True)
    assert launcher(0, 0, 0, 3, object(), object(), object()) is None
    three = make_launcher(write_programs, grid_arg_num=3, no_gpu=True)
    three.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(three).parameters) == (
        "device",
        "stream",
        "grid_x",
        "grid_y",
        "grid_z",
        "out",
        "X",
        "Y",
    )
    assert three(0, 0, 1, 0, 3, object(), object(), object()) is None


def test_grid_modes_validate_options_and_keep_separate_modules():
    assert callable(make_launcher(write_programs, dynamic_options=(), no_gpu=True))
    for value in (0, 4, True, 1.0, "2"):
        with pytest.raises(ValueError, match="grid_arg_num must be 1, 2, or 3"):
            launch = make_launcher(write_programs, grid_arg_num=value, no_gpu=True)  # pyright: ignore[reportArgumentType]
            launch.__self__.check()
    for modes in (
        {"grid_arg_num": 1, "grid_cpp": compiled_grid},
        {"grid_arg_num": 2, "grid_py": lambda meta: (1,)},
        {"grid_cpp": compiled_grid, "grid_py": lambda meta: (1,)},
    ):
        with pytest.raises(ValueError, match="choose only one"):
            make_launcher(write_programs, no_gpu=True, **modes).__self__.check()
    with pytest.raises(TypeError, match="grid_py must be callable"):
        make_launcher(write_programs, grid_py=3, no_gpu=True).__self__.check()  # pyright: ignore[reportArgumentType]

    def first_grid(X: int):
        return (1,)

    def second_grid(X: int):
        return (2,)

    first = make_launcher(write_programs, grid_cpp=first_grid, no_gpu=True)
    again = make_launcher(write_programs, grid_cpp=first_grid, no_gpu=True)
    second = make_launcher(write_programs, grid_cpp=second_grid, no_gpu=True)
    one_dim = make_launcher(write_programs, grid_arg_num=1, no_gpu=True)
    two_dim = make_launcher(write_programs, grid_arg_num=2, no_gpu=True)
    assert module_of(first).__file__ == module_of(again).__file__
    assert (
        len(
            {module_of(launch).__file__ for launch in (first, second, one_dim, two_dim)}
        )
        == 4
    )


def test_grid_py_receives_current_meta_on_every_call_and_owns_callback():
    first_seen = []
    second_seen = []

    def first(meta):
        first_seen.append(meta)
        return (1,)

    def second(meta):
        second_seen.append(meta)
        return (1,)

    first_launch = make_launcher(write_programs, grid_py=first, no_gpu=True)
    second_launch = make_launcher(write_programs, grid_py=second, no_gpu=True)
    assert first_launch.__self__ is not second_launch.__self__
    assert module_of(first_launch).__file__ == module_of(second_launch).__file__
    compiled = []

    def compile_once(key, nparams, device, *args):
        compiled.append(bytes(key))
        return 0, 1, 0, nparams

    override_compile(first_launch, compile_once)
    override_compile(second_launch, compile_once)
    for x in (3, 4):
        assert first_launch(0, 0, 0, x, 2) is None
    misses = len(compiled)
    assert misses >= 1
    assert first_launch(0, 0, 0, 4, 2) is None
    assert len(compiled) == misses
    assert second_launch(0, 0, 0, 4, 2) is None
    assert len(compiled) == misses + 1  # each launcher owns its cache
    assert second_launch(0, 0, 0, 7, 2) is None
    assert [meta["X"] for meta in first_seen] == [3, 4, 4]
    assert [meta["X"] for meta in second_seen] == [4, 7]
    assert all(set(meta) == {"out", "X", "Y"} for meta in first_seen + second_seen)
    assert len({id(meta) for meta in first_seen + second_seen}) == 5


def test_grid_py_callback_cycle_is_collected():
    def make_cycle():
        holder = {}

        def grid(meta):
            holder.get("launcher")
            return (0,)

        holder["launcher"] = make_launcher(write_programs, grid_py=grid, no_gpu=True)
        return weakref.ref(grid)

    callback_ref = make_cycle()
    gc.collect()
    assert callback_ref() is None


def test_grid_py_receives_baked_values():
    seen = []

    def grid(meta):
        seen.append(dict(meta))
        return (0,)

    launch = make_launcher(
        write_programs_baked,
        grid_py=grid,
        no_gpu=True,
        annotations={"X": Param(value=3)},
    )
    launch.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(launch).parameters) == (
        "device",
        "stream",
        "out",
        "Y",
    )
    assert launch(0, 0, 0, 2) is None
    assert seen == [{"out": 0, "X": 3, "Y": 2}]


@pytest.mark.gpu
def test_grid_py_gpu_dimensions_and_exception():
    def grid(meta):
        assert isinstance(meta["out"], torch.Tensor)
        if meta["X"] < 0:
            raise RuntimeError("grid error")
        return (meta["X"], meta["Y"], 4)

    launcher = make_launcher(write_programs, grid_py=grid)
    out = torch.zeros(24, device="cuda", dtype=torch.int32)
    launcher(
        torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, out, 3, 2
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.ones_like(out))
    with pytest.raises(RuntimeError, match="grid error"):
        launcher(
            torch.cuda.current_device(),
            torch.cuda.current_stream().cuda_stream,
            out,
            -1,
            2,
        )


def compiled_grid(X: int, Y: int, *, cap: int, active: bool):
    tiles = triton.cdiv(X, 2)
    return (min(tiles, cap), Y if active else 1)


@pytest.mark.gpu
def test_grid_cpp_uses_reused_and_extra_arguments_without_python_callback():
    launcher = make_launcher(write_programs, grid_cpp=compiled_grid)
    out = torch.zeros(6, device="cuda", dtype=torch.int32)
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    launcher(device, stream, 1, True, out, 3, 2)
    torch.cuda.synchronize()
    assert out.tolist() == [1, 0, 0, 1, 0, 0]
    out.zero_()
    launcher(device, stream, 2, True, out, 3, 2)
    torch.cuda.synchronize()
    assert out.tolist() == [1, 1, 0, 1, 1, 0]


def test_grid_cpp_checks_python_floor_and_integer_bounds():
    def floor_grid(X: int):
        return (X // -2 + 3,)

    floor = make_launcher(write_programs, grid_cpp=floor_grid, no_gpu=True)
    assert floor(0, 0, object(), 5, object()) is None  # -3 + 3 = 0; no kernel decode

    def overflow_grid(X: int):
        return (X + 1,)

    overflow = make_launcher(write_programs, grid_cpp=overflow_grid, no_gpu=True)
    with pytest.raises(OverflowError):
        overflow(0, 0, 0, 2**63 - 1, 2)
    with pytest.raises(TypeError):
        overflow(0, 0, 0, True, 2)

    def divide_grid(X: int):
        return (X // 0,)

    divide = make_launcher(write_programs, grid_cpp=divide_grid, no_gpu=True)
    with pytest.raises(ZeroDivisionError):
        divide(0, 0, 0, 2, 2)


def test_grid_cpp_validates_final_dimensions_and_checked_arithmetic():
    def identity_grid(X: int):
        return (X,)

    identity = make_launcher(write_programs, grid_cpp=identity_grid, no_gpu=True)
    for value in (-1, 2**32):
        with pytest.raises(ValueError, match="grid dimensions"):
            identity(0, 0, 0, value, 2)
    with pytest.raises(OverflowError):
        identity(0, 0, 0, 2**63, 2)

    def multiply_grid(X: int):
        return (X * 2,)

    multiply = make_launcher(write_programs, grid_cpp=multiply_grid, no_gpu=True)
    with pytest.raises(OverflowError):
        multiply(0, 0, 0, 2**62, 2)

    def floor_grid(X: int):
        return (X // -1,)

    floor = make_launcher(write_programs, grid_cpp=floor_grid, no_gpu=True)
    with pytest.raises(OverflowError):
        floor(0, 0, 0, -(2**63), 2)


def test_grid_cpp_reuses_baked_value_and_prepends_extra():
    def grid(X: int, Y: int, *, cap: int):
        return (X + Y - cap,)

    launch = make_launcher(
        write_programs_baked,
        grid_cpp=grid,
        no_gpu=True,
        annotations={
            "out": Param(
                type=tl.pointer_type(tl.int32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
            ),
            "X": Param(value=3),
        },
    )
    launch.__self__.build()  # the build sets the signature
    assert tuple(inspect.signature(launch).parameters) == (
        "device",
        "stream",
        "cap",
        "out",
        "Y",
    )
    assert launch(0, 0, 7, 0, 4) is None  # 3 + 4 - 7 = 0
    with pytest.raises(ValueError, match="grid dimensions"):
        launch(0, 0, 8, 0, 4)
    assert launch(0, 0, 6, 0, 4) is None


def test_grid_controls_do_not_change_kernel_specialization():
    def grid(X: int, *, cap: int):
        return (min(X, cap),)

    cpp = make_launcher(write_programs, grid_cpp=grid, no_gpu=True)
    explicit = make_launcher(write_programs, grid_arg_num=1, no_gpu=True)
    for launcher, calls in ((cpp, (1, 2)), (explicit, (1, 2))):
        misses = []

        def compile_once(key, nparams, device, *args):
            misses.append(bytes(key))
            return 0, 1, 0, nparams

        override_compile(launcher, compile_once)
        for value in calls:
            assert launcher(0, 0, value, 0, 3, 2) is None
        assert len(misses) == 1


def test_cuda_grid_modes_compile_without_cuda_gpu(tmp_path, render_keys):
    from intj.backend import BACKENDS
    from intj.render.build import build

    launchers = {
        "grid_arg_num": make_launcher(
            write_programs,
            grid_arg_num=2,
            no_gpu=True,
        ),
        "grid_cpp": make_launcher(
            write_programs,
            grid_cpp=compiled_grid,
            no_gpu=True,
        ),
        "grid_py": make_launcher(
            write_programs,
            grid_py=lambda meta: (1,),
            no_gpu=True,
        ),
    }
    backend = BACKENDS["cuda"]
    for name, launcher in launchers.items():
        module_of(launcher)
        key = dataclasses.replace(
            render_keys[-1],
            driver_path="/intj-test-no-driver.so",
            launch_symbol=backend.launch_symbol,
            error_symbol=backend.error_symbol,
            error_style=backend.error_style,
        )
        binary = tmp_path / f"{name}.so"
        build(binary, key)
        assert binary.is_file()


def test_grid_cpp_refuses_unannotated_or_captured_names():
    def unannotated(X):
        return (X,)

    with pytest.raises(UnsupportedKernel, match="annotat"):
        make_launcher(
            write_programs, grid_cpp=unannotated, no_gpu=True
        ).__self__.check()
    unannotated.__annotations__["X"] = int
    with pytest.raises(UnsupportedKernel, match="annotat"):
        make_launcher(
            write_programs, grid_cpp=unannotated, no_gpu=True
        ).__self__.check()

    captured = 3

    def uses_capture(X: int):
        return (X + captured,)

    with pytest.raises(UnsupportedKernel, match="free variable"):
        make_launcher(
            write_programs, grid_cpp=uses_capture, no_gpu=True
        ).__self__.check()


def test_grid_cpp_refuses_invalid_source_and_unsupported_syntax():
    def wrong_name(Z: int):
        return (Z,)

    def wrong_extra(*, X: int):
        return (X,)

    def wrong_annotation(X: float):
        return (X,)

    def defaulted(X: int = 1):
        return (X,)

    def global_read(X: int):
        return (X + GLOBAL_GRID_OFFSET,)

    def modulo(X: int):
        return (X % 2,)

    for grid, message in (
        (wrong_name, "must name a kernel parameter"),
        (wrong_extra, "must not name a kernel parameter"),
        (wrong_annotation, "int or bool annotation"),
        (defaulted, "cannot have defaults"),
        (global_read, "unknown or global name"),
        (modulo, "unsupported arithmetic operator"),
        (lambda X: (X,), "one Python def function"),
    ):
        with pytest.raises(UnsupportedKernel, match=message):
            make_launcher(write_programs, grid_cpp=grid, no_gpu=True).__self__.check()

    generated = {}
    exec("def grid(X: int):\n    return (X,)\n", generated)
    with pytest.raises(UnsupportedKernel, match="available Python source"):
        make_launcher(
            write_programs, grid_cpp=generated["grid"], no_gpu=True
        ).__self__.check()


def test_grid_cpp_refuses_shadowed_helpers(tmp_path):
    def local_min(X: int):
        result = min(X, 2)  # pyright: ignore[reportUnboundVariable]
        min = 1
        return (result,)

    def extra_triton(X: int, *, triton: int):
        return (triton.cdiv(X, 2),)  # pyright: ignore[reportAttributeAccessIssue]

    def local_triton(X: int):
        result = triton.cdiv(X, 2)  # pyright: ignore[reportUnboundVariable, reportAttributeAccessIssue]
        triton = 1
        return (result,)

    for grid, helper in (
        (local_min, "min"),
        (extra_triton, "triton"),
        (local_triton, "triton"),
    ):
        with pytest.raises(UnsupportedKernel, match=helper):
            make_launcher(write_programs, grid_cpp=grid, no_gpu=True).__self__.check()

    path = tmp_path / "shadowed_builtin_grid.py"
    path.write_text("def grid(X: int):\n    return (min(X, 2),)\n")
    spec = importlib.util.spec_from_file_location("shadowed_builtin_grid", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "min": max}
    spec.loader.exec_module(module)
    with pytest.raises(UnsupportedKernel, match="min"):
        make_launcher(
            write_programs, grid_cpp=module.grid, no_gpu=True
        ).__self__.check()


def test_launch_doc_deduplicates_colliding_dynamic_option_names():
    from intj.render.plan import build_plan

    def extra_warps(X: int, *, num_warps: int):
        return (X + num_warps,)

    plan = build_plan(
        make_launcher(
            write_programs,
            grid_cpp=extra_warps,
            dynamic_options=("num_warps",),
        ).__self__.options
    )
    sig = inspect._signature_fromstr(  # pyright: ignore[reportAttributeAccessIssue]
        inspect.Signature, object, plan.doc.decode().splitlines()[0]
    )
    assert tuple(sig.parameters) == (
        "device",
        "stream",
        "num_warps",
        "num_warps_",
        "out",
        "X",
        "Y",
    )

    @triton.jit
    def knob_named(x, knobs_runtime_debug):
        pass

    plan_knob = build_plan(
        make_launcher(
            knob_named,
            dynamic_options=("knobs.runtime.debug",),
        ).__self__.options
    )
    sig_knob = inspect._signature_fromstr(  # pyright: ignore[reportAttributeAccessIssue]
        inspect.Signature, object, plan_knob.doc.decode().splitlines()[0]
    )
    assert tuple(sig_knob.parameters) == (
        "device",
        "stream",
        "grid",
        "knobs_runtime_debug_",
        "x",
        "knobs_runtime_debug",
    )
