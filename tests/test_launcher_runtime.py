# pyright: standard
"""Global values, interpreter mode, the C++ toolchain and torch ABI, sibling
launchers, and dynamic and option parameters.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import json
import pathlib
import subprocess
import sys
import warnings

import pytest
import torch
import triton
import triton.language as tl

import intj
import intj.backend
from intj import compile_options, compiler, launcher, make_launcher
from intj import Arg
from intj.launcher import (
    UnsupportedKernel,
    module_of,
)
from knob_helpers import (
    ON_HIP,
    live_knob_values,
    needs_hip,
)
from intj import specialization
from intj.render import module as render_module
from intj.scalar_types import NDTYPES, dtype_index_table
from test_launcher import (
    _gpu_controls,
    _kernel_from_source,
    _make_render_key,
    _tested_intj_env,
    _thrice,
    _twice,
    act_store,
    dyn_axpy,
    gluon_class_global,
    launch,
    option_axpy,
    reads_constexpr_global,
    scale,
    uses_launch_metadata,
    warps_store,
)

# the fixtures this file's tests take as parameters
from test_launcher import (
    bound_kernel,  # noqa: F401
    device_kernel,  # noqa: F401
    scalar_kernel,  # noqa: F401
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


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


def test_accepts_kernel_with_launch_metadata():
    module_of(make_launcher(uses_launch_metadata, no_gpu=True))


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
            module._C_set_torch_abi(table)
        # per case, not once at the end: each rejection has its own way of
        # committing early, and one masks the next
        assert keys() == before
    # a valid all-zero table, refused only because one is installed
    with pytest.raises(RuntimeError, match="already installed"):
        module._C_set_torch_abi(bytes(NDTYPES))
    assert keys() == before


def test_set_torch_abi_needs_the_dtype_index():
    """`_C_set_torch_abi(dtype_index)`: the one table every tensor key reads."""
    module = module_of(make_launcher(scale))
    for args in ((), (None, dtype_index_table())):
        with pytest.raises(TypeError, match="dtype_index"):
            module._C_set_torch_abi(*args)
    with pytest.raises(ValueError, match="dtype index table"):
        module._C_set_torch_abi(b"\xff" * (NDTYPES - 1))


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
    assert t1 is t2 and issubclass(t1, _stub()._C_Launcher)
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
