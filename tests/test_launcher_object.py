# pyright: standard
"""The launcher object: decoration records options; check() and the option edits."""

import dataclasses
import gc
import subprocess
import sys
import textwrap
import threading
import time
import weakref
from types import ModuleType
from typing import Any

import pytest
import triton
import triton.language as tl

from intj import MakeLauncherOptions, compiler, make_launcher
from intj import Arg
from intj.launcher import LauncherState, UnsupportedKernel
from intj.options import OPTION_FIELDS, MakeLauncherKwargs


@triton.jit
def store(x, n):
    tl.store(x + tl.arange(0, 1), n)


_HOST: "dict[str, Any]" = {"no_gpu": True}


def test_decoration_records_and_check_validates():
    launch = make_launcher(store, no_gpu=1)  # pyright: ignore[reportArgumentType]  # no check at decoration
    assert launch.__self__.options == MakeLauncherOptions(store, no_gpu=1)  # pyright: ignore[reportArgumentType]
    assert isinstance(launch.__self__, LauncherState)
    with pytest.raises(TypeError, match="no_gpu must be a bool"):
        launch.__self__.check()
    with pytest.raises(TypeError, match="no_gpu must be a bool"):
        launch(0, 0, 1, 0, 4)  # the first call checks too, and retries


def test_unknown_keyword_fails_at_decoration():
    with pytest.raises(
        TypeError, match=r"unexpected keyword argument\(s\) \['bogus'\]"
    ):
        make_launcher(store, bogus=1)  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="bogus"):
        make_launcher(bogus=1)  # pyright: ignore[reportCallIssue]


def test_siblings_use_private_modules_from_one_binary():
    first, second = (make_launcher(store, **_HOST) for _ in range(2))
    first_module, second_module = first.__self__.build(), second.__self__.build()
    assert first_module.__file__ == second_module.__file__
    assert first_module is not second_module
    assert type(first_module).__basicsize__ > ModuleType.__basicsize__
    assert gc.get_referents(first_module).count(type(first_module)) == 1
    second_ref = weakref.ref(second_module)
    del second, second_module
    gc.collect()
    assert second_ref() is None
    assert first(0, 0, 1, 0, 4) is None


def test_compile_state_is_published_only_after_initialization(monkeypatch):
    from intj import _imports
    from intj.render import module as render_module

    # torch's first import keeps its importer's frames, and so the build's
    # compile state, alive: run alone, this file's first build would import it
    _imports.ensure_torch_imported()
    launch = make_launcher(store, **_HOST)
    h = launch.__self__
    assert not hasattr(h, "_compile_state")
    states = []
    original_state = LauncherState._new_compile_state

    def new_state(self, *args):
        state = original_state(self, *args)
        states.append(weakref.ref(state))
        return state

    original_build = render_module._build_module

    def refuse_init(*args):
        raise RuntimeError("initialization refused")

    def build_module(b, stub):
        module = original_build(b, stub)
        monkeypatch.setattr(module, "_C_init", refuse_init)
        return module

    monkeypatch.setattr(LauncherState, "_new_compile_state", new_state)
    monkeypatch.setattr(render_module, "_build_module", build_module)
    with pytest.raises(RuntimeError, match="initialization refused"):
        h.build()
    gc.collect()
    assert states[0]() is None
    assert not hasattr(h, "_compile_state") and not h._C_built
    assert h._C_module is None
    monkeypatch.undo()
    h.build()
    assert type(h._compile_state) is compiler.KernelCompiler


@pytest.fixture
def kern_dir(tmp_path):
    (tmp_path / "kern.py").write_text(
        textwrap.dedent(
            """
            import triton
            import triton.language as tl

            @triton.jit
            def k(x):
                tl.store(x, 1)
            """
        )
    )
    return tmp_path


def test_check_refuses_triton_interpret():
    from triton import knobs

    with knobs.runtime.scope():
        knobs.runtime.interpret = True
        launch = make_launcher(store, **_HOST)  # decoration refuses nothing
        for run in (launch.__self__.check, lambda: launch(0, 0, 1, 0, 4)):
            with pytest.raises(UnsupportedKernel, match="TRITON_INTERPRET=1"):
                run()
    launch.__self__.check()  # the refusal is not remembered


@pytest.mark.parametrize(
    "wrap",
    [
        lambda k: triton.autotune(configs=[triton.Config({})], key=[])(k),
        lambda k: triton.heuristics({})(k),
        lambda k: triton.autotune(configs=[triton.Config({})], key=[])(
            triton.heuristics({})(k)
        ),
    ],
    ids=["autotune", "heuristics", "nested"],
)
def test_tuner_wrapped_kernels_are_refused_at_check(wrap):
    launch = make_launcher(wrap(store))  # decoration refuses nothing
    for run in (launch.__self__.check, lambda: launch(0, 0, 1, 0, 4)):
        with pytest.raises(
            UnsupportedKernel,
            match="@triton.autotune and @triton.heuristics are not supported",
        ):
            run()
    assert not launch.__self__._C_built


def test_decoration_imports_no_torch(kern_dir):
    tmp_path = kern_dir
    probe = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import intj, kern
torch_before = "torch" in sys.modules
intj.make_launcher(kern.k, no_gpu=True)
assert torch_before or "torch" not in sys.modules, "make_launcher imported torch"
from intj import _imports
assert _imports.torch is None
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def _option(launch):
    option = launch.__self__.options
    assert isinstance(option, MakeLauncherOptions)
    return option


def test_each_launcher_checks_its_own_options(monkeypatch):
    import intj.launcher as launcher

    calls = []
    real = launcher.build_plan
    monkeypatch.setattr(
        launcher, "build_plan", lambda o: calls.append(o.ndebug) or real(o)
    )
    base = make_launcher(store, **_HOST)
    for k in (base, base.__self__.replace_delayed(_second)):
        k.__self__.check()
    assert calls == [True, False]


def test_check_is_a_dry_run():
    delayed_calls = []

    def delayed():
        delayed_calls.append(1)
        return _HOST

    launch = make_launcher(store, delayed=delayed)
    launch.__self__.check()
    launch.__self__.check()
    assert delayed_calls == [1, 1]
    assert launch.__self__.options.delayed is delayed  # nothing stored
    assert launch.__text_signature__ is None  # pyright: ignore[reportAttributeAccessIssue]  # a C function's
    assert launch(0, 0, 1, 0, 4) is None and delayed_calls == [1, 1, 1]
    assert launch.__self__.options.delayed is None
    assert launch.__text_signature__ is not None  # pyright: ignore[reportAttributeAccessIssue]  # a C function's
    launch.__self__.check()  # built: nothing runs
    assert delayed_calls == [1, 1, 1]


def test_launcher_object_is_not_instantiable():
    launch = make_launcher(store, **_HOST)
    with pytest.raises(TypeError, match="come from make_launcher"):
        type(launch.__self__)()


def test_kwargs_typeddict_matches_the_dataclass():
    assert set(MakeLauncherKwargs.__annotations__) == OPTION_FIELDS
    assert "jit_func" not in OPTION_FIELDS and "delayed" not in OPTION_FIELDS


def test_decoration_snapshots_mutable_arguments():
    annotations: dict[str, Arg] = {}
    dynamic = []
    launch = make_launcher(
        store, annotations=annotations, dynamic_options=dynamic, **_HOST
    )
    annotations["n"] = Arg(value=5)  # would bake n, dropping it from the call
    dynamic.append("num_warps")  # would be refused: no_gpu compiles nothing
    assert launch(0, 0, 1, 0, 4) is None
    option = _option(launch)
    assert option.annotations == {} and option.dynamic_options == ()


def test_concurrent_first_decorations_share_one_stub(kern_dir):
    probe = f"""
import sys, threading, time
sys.path.insert(0, {str(kern_dir)!r})
from intj import launcher_base
real, loads = launcher_base.load_stub, []
def slow(*args):
    loads.append(1)
    time.sleep(0.2)  # every thread misses the stub before any load returns
    return real(*args)
launcher_base.load_stub = slow
import intj, kern
barrier, errors = threading.Barrier(8), []
def decorate():
    barrier.wait()
    try:
        intj.make_launcher(kern.k, no_gpu=True)
    except BaseException as error:
        errors.append(repr(error))
threads = [threading.Thread(target=decorate) for _ in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert errors == [], errors
assert len(loads) == 1, loads
intj.make_launcher(kern.k, no_gpu=True)  # and every later decoration
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_option_holds_delayed_outside_option_fields():
    def delayed():
        return {}

    option = MakeLauncherOptions(store, delayed=delayed)
    assert option.delayed is delayed
    assert MakeLauncherOptions(store).delayed is None
    assert "delayed" not in OPTION_FIELDS
    assert "delayed" not in MakeLauncherKwargs.__annotations__


def _first():
    return {"verify_annotation": True}


def _second():
    return {"ndebug": False}


_EDITS = [
    ("replace_delayed", (_second,), {}),
    ("replace_delayed", (None,), {}),
    ("chain_delayed", (_second,), {}),
    ("resolve_delayed", (), {}),
]


def _edit_base():
    return make_launcher(store, delayed=_first, **_HOST)


def _comparable(option):
    # a chained delayed is a fresh closure each time: compare what it returns
    delayed = option.delayed
    return dataclasses.replace(option, delayed=None), (
        None if delayed is None else delayed()
    )


@pytest.mark.parametrize("name, args, kwargs", _EDITS)
def test_in_place_and_copying_edits_agree(name, args, kwargs):
    base = _edit_base()
    before = _option(base)
    copy = getattr(base.__self__, name)(*args, **kwargs)
    assert _option(base) == before  # the copying form leaves it alone
    in_place = _edit_base()
    assert getattr(in_place.__self__, "_" + name)(*args, **kwargs) is None
    assert _comparable(_option(copy)) == _comparable(_option(in_place))


@pytest.mark.parametrize("name, args, kwargs", _EDITS)
def test_in_place_edits_refused_once_built_allowed_after_check(name, args, kwargs):
    checked = _edit_base()
    checked.__self__.check()
    getattr(checked.__self__, "_" + name)(*args, **kwargs)  # check() fixes nothing
    built = _edit_base()
    built.__self__.build()
    if name == "resolve_delayed":
        built.__self__._resolve_delayed()  # nothing left to resolve: a no-op
        return
    with pytest.raises(RuntimeError, match="options are fixed"):
        getattr(built.__self__, "_" + name)(*args, **kwargs)
    copy = getattr(built.__self__, name)(*args, **kwargs)
    assert copy.__self__._C_module is None  # the copy is unbuilt


def test_resolve_and_chain_delayed():
    k = make_launcher(store, delayed=lambda: _HOST)
    resolved = k.__self__.resolve_delayed()
    assert _option(resolved).delayed is None and _option(resolved).no_gpu is True
    assert _option(k).delayed is not None
    chained = k.__self__.chain_delayed(lambda: {"no_gpu": False, "ndebug": False})
    assert _option(chained.__self__.resolve_delayed()).no_gpu is False  # later wins
    plain = make_launcher(store)
    assert _option(plain.__self__.chain_delayed(_first)).delayed is _first
    assert _option(k.__self__.replace_delayed(None)).delayed is None


def test_resolve_delayed_racing_the_first_call_does_nothing():
    started, calls, errors = threading.Event(), [], []

    def delayed():
        calls.append(None)
        started.set()
        time.sleep(0.2)  # the other thread's resolve waits on the build lock
        return _HOST

    k = make_launcher(store, delayed=delayed)

    def resolve():
        started.wait()
        try:
            k.__self__._resolve_delayed()  # finds it built: nothing to resolve
        except BaseException as error:  # noqa: BLE001  report, do not hang
            errors.append(error)

    t = threading.Thread(target=resolve)
    t.start()
    assert k(0, 0, 1, 0, 4) is None
    t.join()
    assert errors == [] and len(calls) == 1
    assert _option(k).delayed is None


def test_resolve_delayed_still_raises_when_delayed_does_while_unbuilt():
    def delayed():
        raise RuntimeError("from delayed")

    k = make_launcher(store, delayed=delayed, **_HOST)
    with pytest.raises(RuntimeError, match="from delayed"):
        k.__self__._resolve_delayed()
    assert _option(k).delayed is delayed


def test_delayed_editors_refuse_non_callables():
    k = make_launcher(store, **_HOST)
    with pytest.raises(TypeError, match="callable"):
        k.__self__.replace_delayed(7)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="callable"):
        k.__self__.chain_delayed(None)  # pyright: ignore[reportArgumentType]


def test_chain_delayed_validates_each_function():
    k = make_launcher(store, delayed=lambda: [("no_gpu", True)])  # pyright: ignore[reportArgumentType]
    chained = k.__self__.chain_delayed(lambda: _HOST)
    with pytest.raises(TypeError, match="must return a mapping"):
        chained.__self__.check()


def test_concurrent_in_place_edits_both_land():
    k = make_launcher(store, **_HOST)
    barrier, ran = threading.Barrier(2), []

    def chain(name):
        barrier.wait()
        for i in range(50):
            k.__self__._chain_delayed(lambda tag=(name, i): ran.append(tag) or {})

    threads = [threading.Thread(target=chain, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    delayed = _option(k).delayed
    assert delayed is not None
    delayed()
    assert len(ran) == 100


def test_in_place_edit_racing_the_first_call():
    started = threading.Event()

    def delayed():
        started.set()
        time.sleep(0.2)  # the other thread's edit waits on the build lock
        return _HOST

    k = make_launcher(store, delayed=delayed)
    errors = []

    def edit():
        started.wait()
        try:
            k.__self__._chain_delayed(_second)
        except RuntimeError as error:
            errors.append(str(error))

    t = threading.Thread(target=edit)
    t.start()
    assert k(0, 0, 1, 0, 4) is None
    t.join()
    assert len(errors) == 1 and "options are fixed" in errors[0]
    assert _option(k).ndebug is True  # what the module was built from


def test_check_names_a_missing_cxx_compiler(monkeypatch):
    """Every module is C++: without a C++ compiler, check() refuses and says so."""
    from intj.render import build

    real = build.compiler_path

    def compiler_path(language):
        if language == "c++":
            raise RuntimeError("Failed to find C++ compiler")
        return real(language)

    monkeypatch.setattr(build, "compiler_path", compiler_path)
    with pytest.raises(UnsupportedKernel, match=r"needs a C\+\+ compiler"):
        make_launcher(store, no_gpu=True).__self__.check()


def test_check_names_missing_torch_headers(monkeypatch):
    """Every module builds against torch's headers: without them, check() refuses."""
    from intj.render import build

    monkeypatch.setattr(build, "cxx_lib_dirs", lambda: None)
    with pytest.raises(UnsupportedKernel, match=r"needs torch's C\+\+ headers"):
        make_launcher(store, no_gpu=True).__self__.check()


def test_check_refuses_a_configured_compiler_that_does_not_exist(kern_dir):
    """`CXX` naming no executable is refused at check(), in a fresh process.

    Triton's finder returns a configured `CXX` unchanged, existing or not.
    """
    probe = f"""
import sys
sys.path.insert(0, {str(kern_dir)!r})
import kern
from intj import make_launcher
from intj.errors import UnsupportedKernel
try:
    make_launcher(kern.k, no_gpu=True).__self__.check()
except UnsupportedKernel as error:
    print("refused:", error)
else:
    print("accepted")
"""
    import os

    env = {**os.environ, "CXX": "/nonexistent/intj-review-cxx"}
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("refused:"), run.stdout
    assert "needs a C++ compiler" in run.stdout and "intj-review-cxx" in run.stdout


@pytest.mark.parametrize("cxx", ["g++", "clang++"])
def test_the_layout_flag_reaches_only_a_compiler_that_takes_it(tmp_path, cxx):
    """`-freorder-blocks-algorithm=simple` is GCC's: keyed and passed under g++,
    left out under clang++, and either builds a host launcher on its first call.
    """
    import os
    import shutil

    path = shutil.which(cxx)
    if path is None:
        pytest.skip(f"no {cxx}")
    (tmp_path / "kern.py").write_text(
        "import triton\n\n@triton.jit\ndef k(x, n):\n    pass\n"
    )
    probe = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import kern
from intj import make_launcher
from intj.render import module as render_module
keys = []
load = render_module.load
def capture(key, *rest):
    keys.append(key)
    return load(key, *rest)
render_module.load = capture
assert make_launcher(kern.k, no_gpu=True)(0, 0, 1, 7, 8) is None
print("flag" if "-freorder-blocks-algorithm=simple" in keys[0].build_flags else "none")
"""
    env = {**os.environ, "CXX": path, "TRITON_HOME": str(tmp_path / "home")}
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.split()[-1] == ("flag" if cxx == "g++" else "none")


@pytest.fixture
def partial_torch(tmp_path, monkeypatch):
    """Points torch's C++ toolchain at a tree lacking the runtime's headers.

    Its include dirs hold only `torch/csrc/autograd/python_variable.h`, the
    header the probe used to look for, which the runtime does not include.
    Calling it with `fast=True` also makes the tree the root `cxx_lib_dirs`
    finds without importing cpp_extension.
    """
    import importlib.util
    import os
    import pathlib
    import types

    import torch
    from torch.utils import cpp_extension

    from intj.render import build

    root = tmp_path / "torch"
    sentinel = root / "include/torch/csrc/autograd/python_variable.h"
    sentinel.parent.mkdir(parents=True)
    sentinel.touch()
    (root / "include/torch/csrc/api/include").mkdir(parents=True)
    (root / "lib").symlink_to(pathlib.Path(torch.__file__).parent / "lib")
    includes = [str(root / "include"), str(root / "include/torch/csrc/api/include")]
    real_find_spec = importlib.util.find_spec

    def install(fast: bool) -> None:
        monkeypatch.setattr(cpp_extension, "include_paths", lambda *_, **__: includes)
        monkeypatch.setattr(
            cpp_extension, "library_paths", lambda *_, **__: [str(root / "lib")]
        )
        if fast:

            def find_spec(name, *args, **kwargs):
                if name == "torch.utils.cpp_extension":
                    origin = str(root / "utils" / "cpp_extension.py")
                    return types.SimpleNamespace(origin=origin)
                return real_find_spec(name, *args, **kwargs)

            monkeypatch.setattr(importlib.util, "find_spec", find_spec)
            monkeypatch.setattr(
                "torch._utils_internal.get_file_path",
                lambda *parts: os.path.join(str(tmp_path), *parts),
            )
            monkeypatch.delitem(sys.modules, "torch.utils.cpp_extension", raising=False)
        build.cxx_toolchain.cache_clear()
        build.cxx_lib_dirs.cache_clear()

    yield install
    build.cxx_toolchain.cache_clear()
    build.cxx_lib_dirs.cache_clear()


@pytest.mark.parametrize("fast", [False, True], ids=["cpp_extension", "fast"])
def test_check_needs_the_headers_the_runtime_includes(partial_torch, fast):
    """python_variable.h alone is not enough: check() and the first call refuse.

    The tree used to pass both discovery paths and then fail the compile on
    `c10/core/StorageImpl.h`.
    """
    partial_torch(fast=fast)
    with pytest.raises(UnsupportedKernel, match=r"needs torch's C\+\+ headers"):
        make_launcher(store, no_gpu=True).__self__.check()
    with pytest.raises(UnsupportedKernel, match=r"needs torch's C\+\+ headers"):
        make_launcher(store, no_gpu=True)(0, 0, 1, 0, 4)
