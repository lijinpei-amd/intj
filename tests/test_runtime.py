# pyright: standard
"""The rendered module, end to end, without triton or a GPU.

Builds the real `entry.c.jinja` render with the system compiler against a stub
driver that records each launch, with nothing but torch installed: importing
triton would turn a free-threaded build's GIL back on, which
`test_gil_stays_off_on_a_free_threaded_build` checks.

The module is C++ against torch's headers, so this needs a C++ compiler (`$CXX`,
else `c++`) and torch's headers; the `built` fixture fails without them.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import dis
import gc
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import sysconfig
import threading
import time
import weakref
from collections.abc import Callable

import pytest
import torch

from intj import compiler, launcher, launcher_base
from intj import NEVER, RUNTIME
from intj.annotation import CanonicalAnnotation, ResolvedParam
from intj.render import build
from intj.render import module as render_module
from intj.render.context import render
from intj.render.key import RenderKey
from intj.render.plan import _launcher_params, _spec_key
from intj.scalar_types import NDTYPES

_STUB = r"""
#include <stdint.h>
#include <string.h>

uint64_t c_stub_params[16];
uint64_t c_stub_launch[5]; /* gx, gy, gz, block_dim, stream */
long c_stub_calls;

int32_t stub_launch(void *f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                    uint32_t by, uint32_t bz, uint32_t shared, void *stream,
                    void **params, void **extra) {
  __atomic_fetch_add(&c_stub_calls, 1, __ATOMIC_RELAXED);
  if ((uintptr_t)f == 0xbad)
    return 7;
  uint64_t launch[5] = {gx, gy, gz, bx, (uint64_t)(uintptr_t)stream};
  memcpy(c_stub_launch, launch, sizeof(launch));
  /* the fake handle is 0x1000 + the argument count */
  for (uintptr_t i = 0; i < (uintptr_t)f - 0x1000; i++)
    memcpy(&c_stub_params[i], params[i], 8);
  return 0;
}

const char *stub_error(int32_t status) { return "stub failure"; }
"""

#: x: tensor, n: int, m: do_not_specialize int, f: float, flag: bool, BLOCK: constexpr
_AUTO = CanonicalAnnotation(
    kind="argument",
    types=None,
    equal_to_one=RUNTIME,
    aligned_16=RUNTIME,
    pointer_range_32=RUNTIME,
    power_of_two_or_zero=False,
    baked_value=(),
)
# ONE and DIV16 fixed, the pointer range still measured: the modes this
# hand-built key always had, so its render does not change
_NEVER = dataclasses.replace(_AUTO, equal_to_one=NEVER, aligned_16=NEVER)
# what resolve_annotations gives a constexpr: no fact applies
_CONSTEXPR = dataclasses.replace(
    _AUTO,
    kind="constexpr",
    equal_to_one=NEVER,
    aligned_16=NEVER,
    pointer_range_32=NEVER,
)
_VARIABLE_ARGS, _, _ = _launcher_params(
    (
        ResolvedParam("x", 0, _AUTO),
        ResolvedParam("n", 1, _AUTO),
        ResolvedParam("m", 2, _NEVER),
        ResolvedParam("f", 3, _AUTO),
        ResolvedParam("flag", 4, _AUTO),
        ResolvedParam("BLOCK", 5, _CONSTEXPR),
    )
)
_SPEC_KEY = _spec_key(_VARIABLE_ARGS)


def _cc(language: str) -> str:
    return (
        os.environ.get("CXX", "c++")
        if language == "c++"
        else os.environ.get("CC", "cc")
    )


@contextlib.contextmanager
def _test_compiler():
    """Points intj's compiler lookup, which asks triton, at `_cc`."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(build, "compiler_path", _cc)
        build.cxx_toolchain.cache_clear()
        build.cxx_lib_dirs.cache_clear()
        try:
            yield
        finally:
            build.cxx_toolchain.cache_clear()
            build.cxx_lib_dirs.cache_clear()


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    out = tmp_path_factory.mktemp("stub")
    src, lib = out / "stub.c", out / "stub.so"
    src.write_text(_STUB)
    subprocess.run(
        [_cc("c"), "-shared", "-fPIC", "-O2", str(src), "-o", str(lib)], check=True
    )
    return ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL), str(lib)


class Stub:
    """A view of the stub driver's counters and last recorded launch."""

    def __init__(self, lib):
        self.lib = lib

    def calls(self) -> int:
        return ctypes.c_long.in_dll(self.lib, "c_stub_calls").value

    def last(self, nparams: int):
        """Returns `(grid, block_dim, stream, params)` of the last launch."""
        launch = list((ctypes.c_uint64 * 5).in_dll(self.lib, "c_stub_launch"))
        params = list((ctypes.c_uint64 * 16).in_dll(self.lib, "c_stub_params"))
        return tuple(launch[:3]), launch[3], launch[4], params[:nparams]


def _key(driver_path: str = "") -> RenderKey:
    """Returns the key the `built` fixture renders and builds."""
    return RenderKey(
        module_name="rt_kernel",
        kernel_repr="test_runtime.kernel",
        variable_args=_VARIABLE_ARGS,
        spec_key=_SPEC_KEY,
        verify_annotation=False,
        spec_pointer_range=1,
        driver_path=driver_path,
        launch_symbol="stub_launch",
        error_symbol="stub_error",
        error_style="return",
        torch_version=render_module._torch_version(),
        cxx_abi=render_module._cxx_abi(),
        python_version=sys.version_info[:3],
        free_threaded=bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        # rendered and built here directly, so never hashed or read
        template="",
        target=(),
        options="",
        triton=(),
        compiler=(),
        build_flags=(),
        ext_suffix=None,
        intj_sources="",
    )


@pytest.fixture(scope="module")
def rendered_binary(stub, tmp_path_factory):
    """Builds one entry binary against the stub driver."""
    lib, lib_path = stub
    key = _key(lib_path)
    with _test_compiler():
        if build.cxx_toolchain() is None:
            pytest.fail("no C++ compiler or no torch headers: every module needs both")
        flags = build.build_flags(key)
    out = tmp_path_factory.mktemp("entry")
    src = out / "entry.cpp"
    so = out / f"{key.module_name}{sysconfig.get_config_var('EXT_SUFFIX')}"
    src.write_text(render(key))
    subprocess.run(
        [
            _cc(flags["language"]),
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Werror",
            "-Wno-unused-but-set-variable",
            "-x",
            flags["language"],
            *flags["ccflags"],
            *(
                f"-I{d}"
                for d in [*flags["include_dirs"], sysconfig.get_paths()["include"]]
            ),
            str(src),
            "-o",
            str(so),
            *(f"-L{d}" for d in flags.get("library_dirs", [])),
            *(f"-l{lib}" for lib in flags.get("libraries", [])),
        ],
        check=True,
    )
    return key.module_name, so, Stub(lib)


_DTYPE_INDEX = bytes(c if c < 32 else 0xFF for c in range(NDTYPES))


@pytest.fixture
def built(rendered_binary):
    """Loads a fresh module, with its driver and recorded compile inputs."""
    name, so, driver = rendered_binary
    spec = importlib.util.spec_from_file_location(name, so)
    module = importlib.util.module_from_spec(spec)  # pyright: ignore[reportArgumentType]
    spec.loader.exec_module(module)  # pyright: ignore
    return module, driver, []


def _f32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


@pytest.fixture
def fresh_lib_dirs():
    build.cxx_lib_dirs.cache_clear()
    yield
    build.cxx_lib_dirs.cache_clear()


def test_cxx_lib_dirs_agree_with_cpp_extension(monkeypatch):
    """Found without cpp_extension, the lib dirs are the ones it gives.

    They decide `check()`'s toolchain refusal and enter the digest as an rpath.
    """
    with _test_compiler():
        toolchain = build.cxx_toolchain()  # imports cpp_extension
        monkeypatch.delitem(sys.modules, "torch.utils.cpp_extension", raising=False)
        found = build._lib_dirs_without_cpp_extension()
    if toolchain is None:
        assert found is None
    elif found is not None:
        assert found == tuple(toolchain[1])


@pytest.mark.parametrize(
    "lib, headers, agree, setuptools, imported, certain",
    [
        (True, "runtime", True, True, False, True),
        (False, "runtime", True, True, False, False),
        (True, None, True, True, False, False),
        (True, "sentinel", True, True, False, False),
        (True, "runtime", False, True, False, False),
        (True, "runtime", True, False, False, False),
        (True, "runtime", True, True, True, False),
    ],
    ids=[
        "certain",
        "no-lib",
        "no-header",
        "sentinel-only",
        "roots-differ",
        "no-setuptools",
        "imported",
    ],
)
def test_lib_dirs_without_cpp_extension_answer_only_when_certain(
    tmp_path, monkeypatch, lib, headers, agree, setuptools, imported, certain
):
    """Certain only where the runtime's own torch includes are in the two roots.

    `sentinel-only` is the header the probe used to look for, which the runtime
    does not include.
    """
    root = tmp_path / "torch"
    if lib:
        (root / "lib").mkdir(parents=True)
    include = root / "include"
    planted = {
        "runtime": build._TORCH_HEADERS,
        "sentinel": ("torch/csrc/autograd/python_variable.h",),
        None: (),
    }[headers]
    for name in planted:
        # torch/version.h sits in the second root, as in the wheels
        base = (
            include / "torch/csrc/api/include" if name == "torch/version.h" else include
        )
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).touch()
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args):
        if name == "setuptools":
            return importlib.machinery.ModuleSpec(name, None) if setuptools else None
        if name == "torch.utils.cpp_extension":
            origin = str(root / "utils" / "cpp_extension.py")
            return importlib.machinery.ModuleSpec(name, None, origin=origin)
        return real_find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(
        "torch._utils_internal.get_file_path",
        lambda *parts: str(root if agree else tmp_path / "elsewhere"),
    )
    if imported:
        # any module: only its presence is read
        monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", sys)
    else:
        monkeypatch.delitem(sys.modules, "torch.utils.cpp_extension", raising=False)
    expected = (str(root / "lib"),) if certain else None
    assert build._lib_dirs_without_cpp_extension() == expected


def test_cxx_lib_dirs_ask_cpp_extension_when_unsure(monkeypatch, fresh_lib_dirs):
    monkeypatch.setattr(build, "compiler_path", _cc)
    monkeypatch.setattr(build, "_lib_dirs_without_cpp_extension", lambda: None)
    for toolchain, expected in [((["/i"], ["/l"]), ("/l",)), (None, None)]:
        monkeypatch.setattr(build, "cxx_toolchain", lambda t=toolchain: t)
        build.cxx_lib_dirs.cache_clear()
        assert build.cxx_lib_dirs() == expected


def test_cxx_lib_dirs_need_a_cxx_compiler(monkeypatch, fresh_lib_dirs):
    def no_compiler(language):
        raise RuntimeError(f"Failed to find {language} compiler")

    monkeypatch.setattr(build, "compiler_path", no_compiler)
    monkeypatch.setattr(build, "_lib_dirs_without_cpp_extension", lambda: ("/l",))
    assert build.cxx_lib_dirs() is None


@pytest.mark.parametrize(
    "toolchain, match",
    [(None, "fails to import"), ((["/i"], ["/elsewhere"]), "disagrees")],
    ids=["unavailable", "disagrees"],
)
def test_build_refuses_where_cpp_extension_disagrees(monkeypatch, toolchain, match):
    """The digest was decided without cpp_extension: a build checks it."""
    monkeypatch.setattr(build, "compiler_path", _cc)
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: ("/l",))
    monkeypatch.setattr(build, "cxx_toolchain", lambda: toolchain)
    with pytest.raises(launcher.UnsupportedKernel, match=match):
        build.build_flags(_key())


def test_build_flags_add_cpp_extension_includes_to_digest_flags(monkeypatch):
    monkeypatch.setattr(build, "compiler_path", _cc)
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: ("/l",))
    monkeypatch.setattr(build, "cxx_toolchain", lambda: (["/i"], ["/l"]))
    key = _key()
    flags, digest = build.build_flags(key), build.digest_flags(key)
    assert flags["include_dirs"] == [*digest["include_dirs"], "/i"]
    assert {k: v for k, v in flags.items() if k != "include_dirs"} == {
        k: v for k, v in digest.items() if k != "include_dirs"
    }
    assert flags["library_dirs"] == ["/l"]
    assert "-Wl,-rpath,/l" in flags["ccflags"]


@pytest.mark.parametrize(
    "changed",
    [
        {"torch_version": "2.14.1+rocm7.2"},
        {"torch_version": "2.14.0.dev20260805+rocm7.1"},
        {"triton": ("3.8.0", 1, 2.0)},
    ],
)
def test_triton_compile_cache_keys_on_the_headers_a_build_reads(monkeypatch, changed):
    """An in-place upgrade of torch or triton must not get the old object back.

    Triton caches `compile_so_from_src` on the source and the flags as
    strings, so whatever names the headers has to reach one or the other:
    the two keys here render the same C against the same include paths.
    """
    monkeypatch.setattr(build, "compiler_path", _cc)
    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: ("/l",))
    monkeypatch.setattr(build, "cxx_toolchain", lambda: (["/i"], ["/l"]))
    compiled = []

    def compile_so_bytes(src, name, flags):
        compiled.append((src, name, flags))
        return b""

    monkeypatch.setattr(build, "_compile_so_bytes", compile_so_bytes)
    monkeypatch.setattr(build, "_install", lambda *_: None)
    key = dataclasses.replace(_key(), torch_version="2.14.0+rocm7.2")
    for k in (key, dataclasses.replace(key, **changed)):
        build.build(pathlib.Path("unused.so"), k)
    assert compiled[0][0] == compiled[1][0]  # the same source...
    assert compiled[0] != compiled[1]  # ...so the flags tell them apart


@pytest.mark.parametrize(
    "version", ["2.14.0+rocm7.2", "2.14.0.dev20260804+rocm7.1", "2.14.0+cu130"]
)
def test_module_keys_on_the_full_torch_version(monkeypatch, version):
    """The key records torch's whole version: a patch, nightly or local build moves it."""
    monkeypatch.setattr(torch, "__version__", version)
    assert render_module._torch_version() == version


def test_render_code_edits_move_the_module_digest(tmp_path):
    """The key covers intj's Python, not only its version, template and headers."""
    package = tmp_path / "intj"
    shutil.copytree(
        render_module.PACKAGE, package, ignore=shutil.ignore_patterns("__pycache__")
    )
    before = render_module.sources_digest(package)
    assert before == render_module.intj_sources()
    context = package / "render" / "context.py"
    context.write_text(context.read_text() + "# a fix\n")
    assert render_module.sources_digest(package) != before


def test_init_validates_dtype_index_and_commits_once(built, stub_module):
    module, _, _ = built
    cls = type("L", (stub_module._CLauncherState,), {"__slots__": ()})
    unbuilt = stub_module._C_new_launcher(cls, None)
    for bad in (b"\xff" * (NDTYPES - 1), bytes([32]) + _DTYPE_INDEX[1:]):
        with pytest.raises(ValueError, match="dtype index table"):
            module._C_init(unbuilt.__self__, stub_module._CLauncherState, bad, print)
    module._C_init(unbuilt.__self__, stub_module._CLauncherState, _DTYPE_INDEX, print)
    second = stub_module._C_new_launcher(cls, None)
    with pytest.raises(RuntimeError, match="already has a launcher"):
        module._C_init(
            second.__self__, stub_module._CLauncherState, _DTYPE_INDEX, print
        )


def test_gil_stays_off_on_a_free_threaded_build(built):
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("default build")
    assert not sys._is_gil_enabled()  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("grid", [(2, 3), [2, 3]])
def test_arguments_reach_the_launch(built, launch, grid):
    module, stub, compiles = built
    x = torch.arange(8, dtype=torch.float32)
    launch(0, 77, grid, x, 5, -7, 1.5, True, 64)
    grid, block, stream, params = stub.last(5)
    assert (grid, block, stream) == ((2, 3, 1), 128, 77)
    assert params == [x.data_ptr(), 5, 2**64 - 7, _f32(1.5), 1]
    before = len(compiles)
    launch(0, 0, 4, x, 5, -7, 1.5, True, 64)
    assert len(compiles) == before  # a hit: no second compile
    assert stub.last(0)[0] == (4, 1, 1)


@pytest.mark.parametrize(
    "value",
    [
        0,
        16,
        17,
        -17,
        2**30 - 1,
        2**30,
        -(2**30),
        2**31,
        2**60 + 3,
        2**63 - 1,
        -(2**63),
        2**63,
        2**64 - 1,
        2**64,
        -(2**63) - 1,
        2**90,
        2**100,
    ],
)
def test_int_values(built, launch, value):
    module, stub, _ = built
    x = torch.zeros(4)
    if not -(2**63) <= value < 2**64:
        with pytest.raises(OverflowError):
            launch(0, 0, 1, x, value, 0, 0.0, False, 64)
        return
    launch(0, 0, 1, x, value, value, 0.0, False, 64)
    assert stub.last(3)[3] == [x.data_ptr(), value % 2**64, value % 2**64]


def test_int_one_is_folded_into_the_key(built, launch):
    module, stub, _ = built
    x = torch.zeros(4)
    launch(0, 0, 1, x, 1, 9, 0.0, False, 64)
    assert stub.last(2)[3] == [x.data_ptr(), 9]


def test_spec_key_buckets(built, launch):
    module, _, _ = built
    x = torch.zeros(64)

    def key(*args):
        return launch.__self__._c_spec_key(0, *args)[0]

    ints = [key(x, v, 0, 0.0, False, 64) for v in (17, 16, 2**31, 2**63, 1)]
    assert len(set(ints)) == len(ints)
    assert key(x, 17, 0, 0.0, False, 64) == key(x, 19, 0, 0.0, False, 64)
    assert key(x, 17, 16, 0.0, False, 64) == key(
        x, 17, 17, 0.0, False, 64
    )  # do_not_specialize
    assert key(x, 17, 0, 0.0, False, 64) != key(x.half(), 17, 0, 0.0, False, 64)
    assert key(x, 17, 0, 0.0, False, 64) != key(
        x[1:], 17, 0, 0.0, False, 64
    )  # alignment
    assert key(x, 17, 0, 0.0, False, 64) != key(x, 17, 0, 0.0, False, 128)
    assert key(x, 17, 0, 0.0, False, 2**64 - 1) != key(x, 17, 0, 0.0, False, 2**63 - 1)


def test_bad_arguments(built, launch):
    module, stub, _ = built
    x = torch.zeros(4)
    with pytest.raises(TypeError):
        launch(0, 0, 1, x, 5, 0, 0.0, False)
    with pytest.raises(TypeError, match="unsupported argument 'n'"):
        launch(0, 0, 1, x, "5", 0, 0.0, False, 64)
    with pytest.raises(TypeError, match="device"):
        launch(256, 0, 1, x, 5, 0, 0.0, False, 64)
    for grid in ((1, 1, 1, 1), [], [1, 1, 1, 1], [-1], [2**32], [None]):
        with pytest.raises(ValueError, match="grid"):
            launch(0, 0, grid, x, 5, 0, 0.0, False, 64)
    calls = stub.calls()
    assert launch(0, 0, (4, 0), x, 5, 0, 0.0, False, 64) is None
    assert stub.calls() == calls  # an empty grid launches nothing


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="requires free threading"
)
def test_list_grid_survives_concurrent_resize(built, stub_module):
    """A list resize must not invalidate the grid parser's borrowed item array."""
    module, _, _ = built
    # Isolate a potential native crash from the rest of the suite.
    code = f"""
import importlib.util
import sys
import threading
import torch
spec = importlib.util.spec_from_file_location({module.__name__!r}, {module.__file__!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
spec = importlib.util.spec_from_file_location("_intj_launcher_base", {stub_module.__file__!r})
launcher_base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher_base)
build = lambda header: (module._C_init(header, launcher_base._CLauncherState, {_DTYPE_INDEX!r}, print), None, b"")
launch = launcher_base._C_new_launcher(type("L", (launcher_base._CLauncherState,), {{"__slots__": (), "_build_body": build}}), None)
assert not sys._is_gil_enabled()
grid = [0, 1000, 1000]
stop = threading.Event()
started = threading.Event()
def resize():
    started.set()
    while not stop.is_set():
        grid[:] = []
        grid[:] = [0, 1000, 1000]
thread = threading.Thread(target=resize)
thread.start()
started.wait()
try:
    for _ in range(200_000):
        try:
            # Every valid snapshot has zero volume, so no kernel is needed.
            assert launch(0, 0, grid, None, 5, 0, 0.0, False, 64) is None
        except ValueError as error:
            assert "between 1 and 3 dimensions" in str(error)
finally:
    stop.set()
    thread.join()
"""
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_launch_failure_is_reported(built, launch):
    module, _, _ = built
    with pytest.raises(RuntimeError, match="stub_launch failed: stub failure"):
        launch(0, 0, 1, torch.zeros(4), 5, 0, 0.0, False, 999)


def test_unreadable_tensor_names_the_argument(built, launch):
    """The reader's error is re-raised naming the argument, with its own as the cause.

    Goes through `PyErr_GetRaisedException`, which is a shim below 3.12.
    """
    module, _, _ = built
    sparse = torch.zeros(4).to_sparse()
    with pytest.raises(RuntimeError, match="tensor argument 'x'") as info:
        launch(0, 0, 1, sparse, 5, 0, 0.0, False, 64)
    assert info.value.__cause__ is not None


def test_custom_sizes_policy_tensors_are_a_known_limitation(built, launch):
    """A nested tensor reads as empty: a null pointer.  Documented, not fixed.

    It stores `numel_ == 0` and reports `numel() == 8` through a virtual
    override; reading the field cannot see the policy bit that says so.  See
    `docs/Usage.md`.  This pins the behaviour, so that a torch change or a
    decision to start detecting these shows up here instead of silently.
    """
    _, stub, _ = built
    nested = torch.nested.nested_tensor([torch.randn(3), torch.randn(5)])
    assert nested.numel() == 8 and nested.data_ptr() != 0
    launch(0, 0, 1, nested, 5, 0, 0.0, False, 64)
    assert stub.last(5)[3][0] == 0, "expected the known-wrong null pointer"
    # mkldnn has no storage at all, and that *is* detected
    with pytest.raises(RuntimeError, match="tensor argument 'x'"):
        launch(0, 0, 1, torch.randn(4, 4).to_mkldnn(), 5, 0, 0.0, False, 64)


def test_concurrent_launches(built, launch):
    """Cold fills and hits from many threads at once all reach the launch.

    With the GIL this is interleaving only; on a free-threaded build it is the
    cache lock's test.
    """
    module, stub, _ = built
    x = torch.zeros(4)
    nthreads, iters = 8, 400
    errors = []
    barrier = threading.Barrier(nthreads)

    def work(t):
        try:
            barrier.wait()
            for i in range(iters):
                launch(0, 0, 1, x, 5, t, 0.0, False, 1000 + (i * 7 + t) % 64)
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    before = stub.calls()
    threads = [threading.Thread(target=work, args=(t,)) for t in range(nthreads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert stub.calls() - before == nthreads * iters


def test_load_stub_reports_a_missing_compiler_as_unsupported(tmp_path_factory):
    """A missing host compiler raises `UnsupportedKernel`, not a subprocess error.

    Final review minor 3: a decoration-time build must never raise a bare
    subprocess error -- refusals are loud, per AGENTS.md.
    """
    root = tmp_path_factory.mktemp("launcher_base_missing_cc")
    with pytest.raises(launcher.UnsupportedKernel, match="host compiler") as excinfo:
        launcher_base.load_stub(root, "intj-test-nonexistent-cc")
    assert isinstance(excinfo.value.__cause__, OSError)


def test_load_stub_reports_a_compile_failure_as_unsupported(
    tmp_path_factory, monkeypatch
):
    def fail(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 1, stdout=b"", stderr=b"intj_launcher_base.c:1:1: error: bad token\n"
        )

    monkeypatch.setattr(subprocess, "run", fail)
    root = tmp_path_factory.mktemp("launcher_base_failing_cc")
    with pytest.raises(launcher.UnsupportedKernel, match="bad token") as excinfo:
        launcher_base.load_stub(root, _cc("c"))
    assert isinstance(excinfo.value.__cause__, subprocess.CalledProcessError)


# Here rather than in test_launcher.py: needing neither triton nor a GPU, it
# runs in ci's test-cpu and on interpreters triton has no wheel for.
_NO_TRITON = '''
class NoTriton:
    """Fails every search for triton, and counts them."""

    searches = 0

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name != "triton":
            return None
        cls.searches += 1
        raise ModuleNotFoundError("No module named 'triton'", name="triton")


sys.meta_path.insert(0, NoTriton)
checks = lambda: NoTriton.searches
'''

_OLD_TRITON = """
reads = 0


def __getattr__(name):  # counts the version checks
    global reads
    if name != "__version__":
        raise AttributeError(name)
    reads += 1
    return "3.5.0"
"""


@pytest.mark.parametrize("found", [None, "3.5.0"])
def test_make_launcher_checks_triton_once(tmp_path, found):
    """Without Triton >=3.7 every `make_launcher` call refuses; only the first looks.

    Missing, triton is searched for once, and every refusal chains the
    import's ModuleNotFoundError; old (a stub package), its `__version__` is
    read once.
    """
    if found is None:
        setup = _NO_TRITON
    else:
        (tmp_path / "triton").mkdir()
        (tmp_path / "triton" / "__init__.py").write_text(_OLD_TRITON)
        setup = "checks = lambda: sys.modules['triton'].reads"
    probe = f"""
import json, sys
{setup}
import intj
from intj.launcher import UnsupportedKernel

refusals = []
for _ in range(2):
    try:
        intj.make_launcher(object())
    except UnsupportedKernel as error:
        refusals.append([str(error), type(error.__cause__).__name__])
print(json.dumps([refusals, checks()]))
"""
    package_root = os.path.dirname(os.path.dirname(launcher.__file__))
    run = subprocess.run(
        [sys.executable, "-c", probe],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(tmp_path), package_root]),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    message = "intj: Triton >=3.7 is required; install `intj[launcher]`"
    if found is None:
        refusal = [message, "ModuleNotFoundError"]  # the cause, chained
    else:
        refusal = [f"{message} (found {found})", "NoneType"]
    assert json.loads(run.stdout) == [[refusal, refusal], 1]


@pytest.fixture(scope="module")
def stub_module(tmp_path_factory):
    return launcher_base.load_stub(tmp_path_factory.mktemp("launcher_base"), _cc("c"))


_CALL = (0, 0, 1)  # device, stream, grid


def _interner():
    ids = {}
    return lambda v: ids.setdefault(v, len(ids)) if type(v) is str else None


def _built(address, options=None):
    # a `_build_body` result: the entry, the options to publish, no signature
    return address, options, b""


def _compile_state(compiles):
    state = compiler.KernelCompiler.host()

    def compile_cb(_key, nparams, _device, *args):
        compiles.append(args[-1])
        return (0xBAD if args[-1] == 999 else 0x1000 + nparams, 128, 0, nparams)

    state.override = compile_cb
    return state


def _init_launcher(module, holder, state, interner):
    base = next(c for c in type(holder).__mro__ if c.__name__ == "_CLauncherState")
    address = module._C_init(holder, base, _DTYPE_INDEX, interner)
    holder._compile_state = state
    return address


def _new_launcher(stub_module, options, build, *, compile_miss=None):
    # a launcher whose type's `_build_body` is `build(launcher)`
    namespace = {"__slots__": ("_compile_state",), "_build_body": build}
    if compile_miss is not None:
        namespace["_compile_miss"] = compile_miss
    cls = type("L", (launcher.LauncherState, stub_module._CLauncherState), namespace)
    return stub_module._C_new_launcher(cls, options)


@pytest.fixture
def launch(built, stub_module):
    """A built launcher over the fixture module: what `module.entry` used to be."""
    module, _, _ = built
    fn = _new_launcher(
        stub_module,
        None,
        lambda header: _built(
            _init_launcher(
                module,
                header,
                _compile_state(built[2]),
                _interner(),
            )
        ),
    )
    fn(*_args())
    return fn


def _args():
    return (*_CALL, torch.zeros(4), 5, -7, 1.5, True, 64)


def test_compile_method_is_called_only_on_misses(built, stub_module, monkeypatch):
    module, driver, _ = built
    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(module, h, _compile_state(built[2]), _interner())
        ),
    )
    args = _args()
    launch(*args)
    cls = type(launch.__self__)
    original = getattr(cls, "_compile_miss", None)
    assert original is not None, "the C miss path must dispatch through LauncherState"

    def refuse(self, *call):
        raise RuntimeError("compile method refused the miss")

    monkeypatch.setattr(cls, "_compile_miss", refuse)
    calls = driver.calls()
    assert launch(*args) is None
    assert driver.calls() == calls + 1
    missed = (*args[:-1], 128)
    with pytest.raises(RuntimeError, match="compile method refused"):
        launch(*missed)
    assert driver.calls() == calls + 1
    monkeypatch.setattr(cls, "_compile_miss", original)
    assert launch(*missed) is None
    assert driver.last(5)[:3] == ((1, 1, 1), 128, _CALL[1])


def test_compile_state_referent_cycle_is_collected(built, stub_module):
    module, _, _ = built

    class Owner:
        launch: Callable[..., object]

    owner = Owner()
    state = _compile_state(built[2])
    state.seen[b"owner"] = owner
    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(_init_launcher(module, h, state, _interner())),
    )
    launch(*_args())
    owner.launch = launch
    assert launch.__self__._compile_state is state
    ref = weakref.ref(owner)
    del owner, state, launch
    gc.collect()
    assert ref() is None


def test_stub_stays_out_of_sys_modules_and_matches_the_header(built, stub_module):
    module, _, _ = built
    assert "_intj_launcher_base" not in sys.modules
    assert stub_module._C_header_size() == module._C_header_size()


def test_first_call_builds_and_swaps_for_old_references(built, stub_module):
    module, _, _ = built
    builds = []

    def build(header):
        builds.append(1)
        return _built(
            _init_launcher(
                module,
                header,
                _compile_state(built[2]),
                _interner(),
            )
        )

    launch = _new_launcher(stub_module, None, build)
    before = launch  # a reference taken before the build
    function = ctypes.pythonapi.PyCFunction_GetFunction
    function.argtypes, function.restype = [ctypes.py_object], ctypes.c_void_p
    shim = function(launch)
    assert launch.__self__.c_module is None and builds == []
    args = _args()
    assert launch(*args) is None
    assert builds == [1] and function(before) != shim
    assert launch.__self__.c_module is module and launch.__self__._c_build() is module
    a, b, c, d, e, f, g, h, i = args

    def call():
        # explicit positionals: `before(*args)` is CALL_FUNCTION_EX, never specialized
        return before(a, b, c, d, e, f, g, h, i)

    for _ in range(100):
        assert call() is None
    assert builds == [1]
    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    if sys.version_info >= (3, 11) and not (
        free_threaded and sys.version_info[:2] == (3, 13)
    ):
        names = {i.opname for i in dis.get_instructions(call, adaptive=True)}  # pyright: ignore[reportCallIssue]
        assert names & {
            "PRECALL_NO_KW_BUILTIN_FAST",
            "CALL_NO_KW_BUILTIN_FAST",
            "CALL_BUILTIN_FAST",
        }


def test_failed_build_raises_and_the_next_call_retries(built, stub_module):
    module, _, _ = built
    attempts = []

    def build(header):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first build fails")
        return _built(
            _init_launcher(
                module,
                header,
                _compile_state(built[2]),
                _interner(),
            )
        )

    launch = _new_launcher(stub_module, None, build)
    with pytest.raises(RuntimeError, match="first build fails"):
        launch(*_args())
    assert launch(*_args()) is None and len(attempts) == 2


def test_concurrent_first_calls_build_once(built, stub_module):
    module, _, _ = built
    builds = []

    def build(header):
        builds.append(1)
        time.sleep(0.05)  # hold the build lock while the others arrive
        return _built(
            _init_launcher(
                module,
                header,
                _compile_state(built[2]),
                _interner(),
            )
        )

    launch = _new_launcher(stub_module, None, build)
    barrier, results, errors = threading.Barrier(8), [], []

    def worker():
        barrier.wait()
        try:
            results.append(launch(*_args()))
        except BaseException as error:  # noqa: BLE001  report, do not hang
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and results == [None] * 8 and builds == [1]


def test_call_during_build_is_refused(built, stub_module):
    module, _, _ = built
    seen = []

    def build(header):
        try:
            launch(*_args())
        except RuntimeError as error:
            seen.append(str(error))
        return _built(
            _init_launcher(
                module,
                header,
                _compile_state(built[2]),
                _interner(),
            )
        )

    launch = _new_launcher(stub_module, None, build)
    assert launch(*_args()) is None
    assert seen and "while it was being built" in seen[0]


@pytest.mark.parametrize("failure", ["raises", "malformed"])
def test_a_failure_after_init_unpublishes_and_the_next_call_retries(
    built, stub_module, failure
):
    """A build failing once `_C_init` published the state block releases it.

    Otherwise every retry's `_C_init` would refuse a half-built launcher.
    """
    module, _, _ = built
    interners = []

    def tracked():
        interner = _interner()
        interners.append(weakref.ref(interner))
        return interner

    def build(header):
        address = _init_launcher(module, header, _compile_state(built[2]), tracked())
        if len(interners) > 1:
            return _built(address)
        if failure == "raises":
            raise KeyboardInterrupt  # say, a Ctrl-C right after `_C_init` returned
        return address, None, "not bytes"

    launch = _new_launcher(stub_module, None, build)
    with pytest.raises(KeyboardInterrupt if failure == "raises" else TypeError):
        launch(*_args())
    h = launch.__self__
    assert not h.c_built and h.c_module is None
    assert interners[0]() is None  # the published state block was released
    assert launch(*_args()) is None and len(interners) == 2
    assert h.c_module is module


def test_a_build_waits_on_another_launchers_lock_outside_a_cycle(stub_module):
    """A thread holding one build lock waits on another held by a thread waiting on none."""
    first = _new_launcher(stub_module, "first", print).__self__
    second = _new_launcher(stub_module, "second", print).__self__
    held = threading.Event()

    def hold_second():
        held.set()
        time.sleep(0.1)  # the main thread reaches `second` meanwhile

    holder = threading.Thread(target=second._c_locked, args=(hold_second,))
    holder.start()
    held.wait()
    assert first._c_locked(lambda: second._c_locked(lambda: 7)) == 7
    holder.join()


def test_a_wait_cycle_between_build_locks_is_refused_once(stub_module):
    """Two threads each holding one build lock and taking the other's.

    The second to try would close a cycle and is refused; the first then
    waits for the refused one's lock and gets it.
    """
    launchers = [_new_launcher(stub_module, n, print).__self__ for n in "ab"]
    both_hold = threading.Barrier(2, timeout=10)
    results, errors = [], []

    def run(mine, other):
        def cross():
            both_hold.wait()
            return other._c_locked(lambda: mine.c_options)

        try:
            results.append(mine._c_locked(cross))
        except RuntimeError as error:
            errors.append(str(error))

    threads = [
        threading.Thread(target=run, args=pair, daemon=True)
        for pair in (launchers, launchers[::-1])
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads), "deadlocked"
    assert len(results) == 1 and results[0] in ("a", "b")
    assert len(errors) == 1 and "would deadlock" in errors[0]


@pytest.mark.parametrize("subclass", [False, True], ids=["base", "subclass"])
def test_unbuilt_and_built_launchers_are_collected(built, stub_module, subclass):
    module, _, _ = built

    class Owner:
        launch: Callable[..., object]

    # the bare base has no `_build_body`, so it is only ever unbuilt
    for call_first in (False, True) if subclass else (False,):
        owner = Owner()

        # Python 3.13t immortalizes classes after the first thread starts.
        # Keep the owner on the instance so the class cannot retain it.
        def build(header):
            return _built(
                _init_launcher(
                    module,
                    header,
                    _compile_state(built[2]),
                    _interner(),
                ),
                header.c_options,
            )

        # The options hold the owner before and after the build, forming a cycle.
        owner.launch = (
            _new_launcher(stub_module, owner, build)
            if subclass
            else stub_module._C_new_launcher(stub_module._CLauncherState, owner)
        )
        if call_first:
            owner.launch(*_args())
        ref = weakref.ref(owner)
        del owner, build
        gc.collect()
        assert ref() is None, f"leaked (called first: {call_first})"


def test_memo_referent_cycle_is_collected(built, stub_module):
    """The memo's object can reach its own launcher; GC must see the memo."""
    module, _, _ = built

    class Value:
        launch: Callable[..., object]

    def compile_cb(_key, nparams, _device, *_args):  # keeps no argument
        return (0x1000 + nparams, 128, 0, nparams)

    value = Value()
    value.launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(
                module,
                h,
                _compile_state(built[2]),
                lambda v: 0 if type(v) is Value else None,
            )
        ),
        compile_miss=lambda self, *call: compile_cb(*call),
    )
    value.launch(*_CALL, torch.zeros(4), 5, -7, 1.5, True, value)  # memoized
    ref = weakref.ref(value)
    del value
    gc.collect()
    assert ref() is None


def test_str_constexpr_keys_by_value(built, stub_module):
    module, _, _ = built
    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(module, h, _compile_state(built[2]), _interner())
        ),
    )
    launch(*_args())
    x = torch.zeros(4)

    def key(value):
        return launch.__self__._c_spec_key(0, x, 5, -7, 1.5, True, value)[0]

    assert key("act") == key("".join(["a", "c", "t"])) != key("other")
    assert key(0) != key("act")  # an int never shares an object's code


def test_memo_holds_its_object_until_replaced(built, stub_module):
    module, _, _ = built
    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(module, h, _compile_state(built[2]), _interner())
        ),
    )
    first, second = "".join(["o", "n", "e"]), "".join(["t", "w", "o"])
    launch(*_CALL, torch.zeros(4), 5, -7, 1.5, True, first)
    held = sys.getrefcount(first)
    launch(*_CALL, torch.zeros(4), 5, -7, 1.5, True, second)
    assert sys.getrefcount(first) == held - 1  # the memo moved and let go
    launch(*_CALL, torch.zeros(4), 5, -7, 1.5, True, first)
    assert sys.getrefcount(first) == held
    with pytest.raises(TypeError, match="unsupported argument 'BLOCK' of type list"):
        launch(*_CALL, torch.zeros(4), 5, -7, 1.5, True, [1])


def test_launchers_come_only_from_new_launcher(stub_module):
    with pytest.raises(TypeError, match="come from make_launcher"):
        stub_module._CLauncherState()

    class Sub(stub_module._CLauncherState):
        __slots__ = ()

    with pytest.raises(TypeError, match="come from make_launcher"):
        Sub()
    for cls in (object, int):
        with pytest.raises(TypeError, match="_C_new_launcher"):
            stub_module._C_new_launcher(cls, None)
    with pytest.raises(TypeError, match="_C_new_launcher"):
        stub_module._C_new_launcher(Sub, None, print)  # no builder argument
    assert type(stub_module._C_new_launcher(Sub, None).__self__) is Sub


@pytest.mark.parametrize("slots", [("extra",), None], ids=["slots", "dict"])
def test_launcher_subclass_fields_survive_build_and_are_collected(
    built, stub_module, slots
):
    module, driver, compiles = built

    def build_body(self):
        return _built(
            _init_launcher(module, self, _compile_state(built[2]), _interner())
        )

    namespace: dict[str, object] = {"_build_body": build_body}
    if slots is not None:
        namespace["__slots__"] = ("_compile_state", *slots)
    cls = type("L", (launcher.LauncherState, stub_module._CLauncherState), namespace)
    launch = stub_module._C_new_launcher(cls, None)

    class Owner:
        launch: Callable[..., object]

    owner = Owner()
    owner.launch = launch
    launch.__self__.extra = owner
    ref = weakref.ref(owner)
    args = _args()
    calls, misses = driver.calls(), len(compiles)
    assert launch(*args) is None
    assert launch(*args) is None
    assert driver.calls() == calls + 2 and len(compiles) == misses + 1
    assert launch.__self__.extra is owner
    assert launch.__self__.c_module is module
    with pytest.raises(TypeError, match="unbuilt launcher"):
        module._C_init(
            launch.__self__, stub_module._CLauncherState, _DTYPE_INDEX, _interner()
        )
    unbuilt = stub_module._C_new_launcher(cls, None)
    with pytest.raises(RuntimeError, match="module already has a launcher"):
        module._C_init(
            unbuilt.__self__, stub_module._CLauncherState, _DTYPE_INDEX, _interner()
        )
    assert unbuilt.__self__.c_module is None
    del owner, launch
    gc.collect()
    assert ref() is None


def test_init_rejects_objects_with_unrelated_c_layouts(built, stub_module):
    module, _, _ = built
    words = (stub_module._C_header_size() - object.__basicsize__) // struct.calcsize(
        "P"
    )
    same = type("SameSize", (), {"__slots__": tuple(f"slot{i}" for i in range(words))})
    larger = type("Larger", (same,), {"__slots__": ("extra",)})
    assert same.__basicsize__ == stub_module._C_header_size()
    for value in (object(), same(), larger()):
        with pytest.raises(TypeError, match="unbuilt launcher"):
            module._C_init(
                value, stub_module._CLauncherState, _DTYPE_INDEX, _interner()
            )


def test_init_rejects_invalid_launcher_type(built, stub_module):
    module, _, _ = built
    cls = type("L", (stub_module._CLauncherState,), {"__slots__": ()})
    launch = stub_module._C_new_launcher(cls, None)
    for bad_type in (object(), object, tuple):
        with pytest.raises(TypeError, match="C launcher base"):
            module._C_init(launch.__self__, bad_type, _DTYPE_INDEX, _interner())


def test_init_rejects_a_launcher_from_another_stub(built, stub_module, tmp_path):
    module, _, _ = built
    other = launcher_base.load_stub(tmp_path, _cc("c"))
    cls = type("Other", (other._CLauncherState,), {"__slots__": ()})
    launch = other._C_new_launcher(cls, None)
    with pytest.raises(TypeError, match="unbuilt launcher"):
        module._C_init(
            launch.__self__, stub_module._CLauncherState, _DTYPE_INDEX, _interner()
        )
    assert launch.__self__.c_module is None


def test_locked_runs_python_under_the_build_lock(stub_module):
    launch = _new_launcher(stub_module, "before", print)
    h = launch.__self__
    assert (h.c_options, h.c_module, h.c_built, launch.__text_signature__) == (
        "before",
        None,
        False,
        None,
    )
    with pytest.raises(RuntimeError, match="build lock"):
        h._c_set_options("unlocked")
    assert h._c_locked(lambda: h._c_set_options(h.c_options + "!")) is None
    assert h.c_options == "before!"
    with pytest.raises(KeyError):
        h._c_locked(lambda: {}["x"])  # fn's error, and the lock released
    assert h._c_locked(lambda: 7) == 7
    with pytest.raises(RuntimeError, match="while it was being built"):
        h._c_locked(lambda: h._c_locked(print))  # no re-entry
    assert h.c_options == "before!"


def test_build_body_must_return_entry_options_and_doc(stub_module):
    for result, error in (
        (7, TypeError),
        ((7, "o"), TypeError),
        ((7, "o", "not bytes"), TypeError),
        ((0, "o", b""), RuntimeError),  # a NULL entry
    ):
        launch = _new_launcher(stub_module, "before", lambda h, r=result: r)
        with pytest.raises(error):
            launch()
        assert launch.__self__.c_options == "before"  # nothing published
    bare = stub_module._C_new_launcher(stub_module._CLauncherState, "before")
    with pytest.raises(AttributeError, match="_build_body"):
        bare()
    assert not bare.__self__.c_built


def test_build_publishes_options_and_signature_and_refuses_edits(built, stub_module):
    module, _, _ = built
    launch = _new_launcher(
        stub_module,
        "unbuilt",
        lambda h: (
            _init_launcher(module, h, _compile_state(built[2]), _interner()),
            "resolved",
            b"(a, /)\n--\n\n",
        ),
    )
    h = launch.__self__
    assert launch.__text_signature__ is None
    launch(*_args())
    assert h.c_options == "resolved" and launch.__text_signature__ == "(a, /)"
    assert h.c_built
    with pytest.raises(RuntimeError, match="fixed"):
        h._c_locked(lambda: h._c_set_options("again"))
    assert h.c_options == "resolved"


def test_options_reads_race_edits_safely(stub_module):
    launchers = [_new_launcher(stub_module, "before", print) for _ in range(200)]
    seen, stop = set(), threading.Event()

    def read():
        while not stop.is_set():
            for k in launchers:
                seen.add(k.__self__.c_options)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for t in readers:
        t.start()
    for k in launchers:
        h = k.__self__
        h._c_locked(lambda: h._c_set_options("after"))
    stop.set()
    for t in readers:
        t.join()
    assert seen <= {"before", "after"}
    assert all(k.__self__.c_options == "after" for k in launchers)


def test_miss_gets_the_device_then_the_arguments(built, stub_module):
    """Every module misses through one call: the device, then the arguments."""
    module, _, _ = built
    calls = []

    def compile_miss(self, keyblob, nparams, device, *args):
        calls.append((device, args))
        return launcher.LauncherState._compile_miss(
            self, keyblob, nparams, device, *args
        )

    launch = _new_launcher(
        stub_module,
        None,
        lambda h: _built(
            _init_launcher(module, h, _compile_state(built[2]), _interner())
        ),
        compile_miss=compile_miss,
    )
    args = _args()
    assert launch(*args) is None
    assert [device for device, _ in calls] == [_CALL[0]]
    public = args[len(_CALL) :]
    assert len(calls[0][1]) == len(public)
    assert all(got is passed for got, passed in zip(calls[0][1], public))


def test_torch_header_probe_is_what_the_runtime_includes():
    """The toolchain probe looks for exactly the torch headers the runtime includes."""
    import re

    included = {
        match.group(1)
        for header in build.RUNTIME.glob("*.h")
        for match in re.finditer(
            r"^#include <((?:ATen|c10|torch)/[^>]+)>", header.read_text(), re.M
        )
    }
    assert included and set(build._TORCH_HEADERS) == included
