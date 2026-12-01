# pyright: standard
"""Kernel views and compile identity: hints, callees codegen selects, module reads,
and which Triton disk-cache entry a compile may use.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import types

import pytest
import torch
import triton
import triton.language as tl

from intj import make_launcher
from intj.launcher import UnsupportedKernel
from test_launcher import (
    _gpu_controls,
    _module_from_source,
    axpy,
    axpy_optional,
    axpy_tensor,
    launch,
)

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

    The hinted helper `scale` compiles from its view, which is its source.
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
    """A JIT function passed as a value is the user's object, as in Triton: each
    stores 1, in either order on one cache.

    A JIT function used as data leaves Triton's identity, whose key holds its
    source, not which object it is: intj compiles under its own.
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
    assert compiled["intj"].hash != compiled["triton"].hash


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
def test_a_module_qualified_helper_compiles_from_its_view(tmp_path, default):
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
    Hinted, it meets Triton's own walk, not check()'s typing-hint refusal.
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
def helper(v: tl.tensor | None):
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
def hinted_helper(v: tl.tensor | None):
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
def tuple_helper(v: tl.tensor | None):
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


def test_only_a_default_triton_s_key_misses_gets_intj_s_identity(tmp_path, monkeypatch):
    """`dt=tl.int32` is keyed by Triton's version: Triton's identity and binary.

    `dt=cfg.DT` was bound from another module when the `def` ran, which
    Triton's key, reading the text, misses: intj's own identity.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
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


def test_a_constexpr_callee_s_noinline_is_in_the_launcher_key(tmp_path, monkeypatch):
    """One launcher, the same helper source inlined then `noinline`: two specializations.

    The inlined one keeps Triton's identity, and so its binary.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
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
    """A helper only codegen selects: check()'s walk never reaches it.

    Its check is Triton's, on a copy: refused as Triton refuses it, every time,
    with the user's helper untouched.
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
def gluon_scale(v: torch.Tensor | None, s):
    return v * s

@gluon.jit
def gluon_scaled_copy(x, o, n, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WARP], [4], [0])
    )
    gl.store(o + off, gluon_scale(gl.load(x + off, mask=off < n, other=0), 2.0), mask=off < n)
"""


def test_a_gluon_kernel_compiles_a_hinted_helper_from_its_view(tmp_path):
    """A Gluon helper hinted `torch.Tensor | None` compiles from its view, as written."""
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
