# pyright: standard
"""Makes the Task 7 render oracle: Task 6's renders of Task 7's added configurations.

Each added Task 7 render gets a test with the same node id and kernel name that
asks the Task 6 product for the equivalent configuration with the old API:

- spec_default=NEVER -> Argument(specialize=NEVER) on every parameter;
- {DIV16: ASSUME} -> Assume(Aligned(16)); {ONE: ASSUME} -> Assume(EqualTo(1));
- a tensor-hinted kernel -> the same kernel unhinted (Task 6 read hints as tensor-only);
- the random seeds -> Task 7's recorded draws (`INTJ_ORACLE_DRAWS`, from
  record_draws.py), spec entries injected as Task 6's per-fact modes
  (RUNTIME "auto", ASSUME "assume", NEVER "never", unlisted unset).

Usage, from a Task 7 checkout (`$O` a scratch directory):

    git worktree add --detach $O c479d88
    cp tests/render_dump.py $O/tests/; cp -r tests/render_dump_site/. $O/tests/render_dump_site/
    python tests/render_expect/task_7_oracle/make_oracle.py tree $O
    (cd $O && INTJ_RENDER_DUMP=<oracle> \\
      INTJ_ORACLE_DRAWS=<checkout>/tests/render_expect/task_7_oracle/draws.json \\
      PYTHONPATH=$O:$O/tests gpu-lock.sh python -m pytest -p render_dump -p no:cacheprovider \\
      tests/test_invariant_host.py tests/test_annotation.py tests/test_launcher.py \\
      tests/test_launcher_object.py -k "$(
        python <checkout>/tests/render_expect/task_7_oracle/make_oracle.py select)")
    python tests/render_expect/task_7_oracle/make_oracle.py manifest <oracle> \\
      > tests/render_expect/task_7.oracle

`manifest` hashes each render as `render_dump.lines` reads it, so the
`intj_dlopen` path does not count; `task_7.py` refuses an oracle render whose
hash differs.
"""

import hashlib
import sys
from pathlib import Path

#: the oracle tests, as one `pytest -k` expression
SELECT = (
    "(test_axpy_keys_as_triton_compiles and plain) or test_random_annotations_key_as_triton_compiles"
    " or (test_keys_and_compiles_as_tritons_binder_specializes and (untyped or spec_default_never))"
    " or test_one_assumed or test_spec_default_never_keys_no_fact or test_tensor_hints"
    " or test_verify_annotation_checks_an_assumed_fact or test_optional_and_union"
    " or test_a_hinted_helper or (test_spec_key_is_never_coarser_than_triton and plain)"
    " or test_a_constexpr_function_sees or test_a_module_qualified_hinted_helper"
    " or test_a_callee_the_check_never_walked or test_a_callee_selected_by_codegen"
    " or test_a_module_attribute_a_walked or test_callees_selected_by_codegen"
    " or test_a_gluon_kernel_compiles_a_hinted_helper"
    " or test_a_tensor_hint_through_a_closure or test_each_callee_codegen_binds"
    " or test_a_late_callee_s_noinline or test_each_global_value_codegen_reads"
    " or test_a_module_read_the_check_cannot_see or test_a_late_callee_meets"
    " or test_only_a_default_triton_s_key_misses"
    " or test_an_imported_getattr_is_a_read or test_hasattr_on_a_module_is_a_read"
    " or test_a_selector_codegen_reads or test_each_module_owner_meets"
    " or test_a_constexpr_callee_s_noinline or test_a_default_reads_globals_as_triton"
    " or test_each_value_a_getattr_default_binds or test_the_layout_flag_reaches"
    " or test_a_constexpr_callee_s_noinline_is_keyed or test_a_jit_function_getattr_selects"
    " or test_a_constexpr_function_s_dynamic_read or test_one_launcher_tells_same_source"
    " or test_dot_builtin_and_default_reads_agree or test_a_supported_tuple_read"
    " or test_a_presence_test_does_not_hide or test_starred_builtin_arguments"
    " or test_a_cached_binary_is_used_only"
    " or test_a_kernel_sees_the_real_builtins or test_every_invocation_of_getattr"
    " or test_ir_that_differs_only_inside_a_string or test_the_same_kernel_from_another_path"
    " or test_competing_writers_never_mix or test_a_retry_lowers_the_ir"
    " or test_jit_data_from_any_origin or test_two_intj_writers_never_mix"
    " or test_a_pure_constexpr_method or test_a_plain_string_constexpr"
    " or test_native_triton_s_group_at_another or test_a_native_key_override"
    " or test_a_rebound_lookup_alias"
)


def manifest(directory: Path) -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import render_dump

    return "".join(
        f"{hashlib.sha256(chr(10).join(render_dump.lines(path)).encode()).hexdigest()}  {path.name}\n"
        for path in sorted(directory.glob("*.c"))
    )


def edit(tree, rel, *subs, append=""):
    path = Path(tree) / rel
    text = path.read_text()
    for old, new in subs:
        assert text.count(old) == 1, (rel, old[:60], text.count(old))
        text = text.replace(old, new)
    path.write_text(text + append)


def make(tree: Path) -> None:
    _host(tree)
    _annotation(tree)
    _launcher(tree)
    _launcher_object(tree)
    print("oracle tests written under", tree)


def _host(tree):
    edit(
        tree,
        "tests/test_invariant_host.py",
        (
            '        "plain",\n        "tensor_annotated",\n',
            '        "plain",\n        "plain_generic",\n        "tensor_annotated",\n',
        ),
        (
            '@triton.jit\ndef typed_float(f: float):\n    pass\n"""',
            "@triton.jit\ndef typed_float(f: float):\n    pass\n\n"
            '@triton.jit(do_not_specialize=["n"])\ndef untyped_dns(n):\n    pass\n\n'
            '@triton.jit(do_not_specialize=["p"])\ndef pointer_dns(p):\n    pass\n\n'
            '@triton.jit(do_not_specialize_on_alignment=["n"])\ndef untyped_dnsa(n):\n    pass\n"""',
        ),
        (
            '    if case == "untyped":\n        return one_pointer, None, one_pointer\n',
            '    if case == "untyped":\n        return one_pointer, None, one_pointer\n'
            '    if case == "spec_default_never":  # Task 7: spec_default=NEVER\n'
            '        return one_pointer, {"p": Argument(specialize=NEVER)}, typed.pointer_dns\n',
        ),
        (
            '    "typed_float",\n    "untyped",\n)',
            '    "typed_float",\n    "untyped",\n    "untyped_dns",\n    "spec_default_never",\n)',
        ),
        (
            "def test_random_annotations_key_as_triton_compiles(seed, tensors, truth):\n"
            '    """Random annotations x random values: every accepted call keys as Triton compiles."""\n'
            "    rng = random.Random(seed)\n"
            "    extra = random_annotations(rng)\n",
            "def test_random_annotations_key_as_triton_compiles(seed, tensors, truth, monkeypatch):\n"
            '    """Task 7\'s recorded draw for `seed`, as Task 6 annotations."""\n'
            "    rng = random.Random(seed)\n"
            "    extra = _injected(seed, monkeypatch)\n",
        ),
        append='''

# Task 7 render oracle (Round 9) ------------------------------------------------
import json as _json
import os as _os
from pathlib import Path as _Path

from intj import annotation as _annotation
from intj.annotation import UNSET as _UNSET
from intj.annotation import SpecializationPolicy as _Policy


@dataclasses.dataclass(frozen=True)
class _Modes(_Policy):
    """Task 7 spec entries as Task 6 per-fact modes."""

    modes: tuple


_MODE = {"RUNTIME": "auto", "ASSUME": "assume", "NEVER": "never"}
_FACT = {"ONE": 0, "DIV16": 1, "RANGE32": 2}


def _decode_type(value):
    if value is None:
        return None
    if isinstance(value, list):
        return tuple(_decode_type(v) for v in value)
    if isinstance(value, dict):
        return tl.pointer_type(_decode_type(value["ptr"]))
    return tl.dtype(value)


def _injected(seed, monkeypatch):
    modes = _annotation._specialization_modes
    monkeypatch.setattr(
        _annotation,
        "_specialization_modes",
        lambda value: value.modes if type(value) is _Modes else modes(value),
    )
    draws = _json.loads(_Path(_os.environ["INTJ_ORACLE_DRAWS"]).read_text())[str(seed)]
    extra = {}
    for name, draw in draws.items():
        fields = {k: v for k, v in draw.items() if k not in ("kind", "spec")}
        if "type" in fields:
            fields["type"] = _decode_type(fields["type"])
        if draw["kind"] == "constexpr":
            assert not draw["spec"]
            extra[name] = Constexpr(**fields)
            continue
        if draw["spec"]:
            entries = [_UNSET] * 3
            for fact, spec in draw["spec"]:
                entries[_FACT[fact]] = _MODE[spec]
            fields["specialize"] = _Modes(tuple(entries))
        extra[name] = Argument(**fields)
    return extra


def test_one_assumed_under_do_not_specialize_on_alignment(typed, truth):
    """Task 7's {ONE: ASSUME} on a do_not_specialize_on_alignment parameter."""
    jit = typed.untyped_dnsa
    extra = {"n": Argument(specialize=Assume(EqualTo(1)))}
    launch = make_launcher(jit, extra_annotation=extra, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, 7)
    assert nparams == 0
''',
    )


def _annotation(tree):
    edit(
        tree,
        "tests/test_annotation.py",
        append='''

# Task 7 render oracle (Round 9) ------------------------------------------------
from intj.annotation import Aligned as _Aligned


def test_spec_default_never_keys_no_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    never = intj.make_launcher(
        kernel, extra_annotation={"x": intj.Argument(specialize=intj.NEVER)}, no_gpu=True
    )
    assert len({never.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 1
    default = intj.make_launcher(kernel, no_gpu=True)
    assert len({default.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 3


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\\n"],
    ids=["evaluated", "postponed"],
)
def test_tensor_hints_are_ignored(tmp_path, future):
    """The eight hinted parameters, unhinted."""
    params = ", ".join(f"p{i}" for i in range(8))
    kernel = kernel_from_source(
        tmp_path,
        future + "import triton\\nimport triton.language as tl\\n\\n"
        f"@triton.jit\\ndef kernel({params}, z):\\n    pass\\n",
    )
    launch = intj.make_launcher(kernel, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, *([7] * 8), None)
    assert nparams == 8


def test_verify_annotation_checks_an_assumed_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    launch = intj.make_launcher(
        kernel,
        extra_annotation={
            "x": intj.Argument(type=tl.int32, specialize=intj.Assume(_Aligned(16)))
        },
        verify_annotation=True,
        no_gpu=True,
    )
    launch.__self__.spec_key(0, 32)
    with pytest.raises(ValueError, match="'x' violates aligned_16"):
        launch.__self__.spec_key(0, 17)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint",
    range(13),
    ids=[
        "optional",
        "typing-optional",
        "union",
        "typing-union",
        "quoted-optional",
        "quoted-tensor",
        "aliased-optional",
        "aliased-union",
        "inner-quoted",
        "constexpr-tensor",
        "whole-alias",
        "string-alias",
        "none-alias",
    ],
)
def test_tensor_hints_launch_as_the_unhinted_kernel(tmp_path, future, hint):
    """Both kernels unhinted, in the hinted test's order."""
    import torch

    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    source = "import triton\\n\\n@triton.jit\\ndef kernel(x, n):\\n    pass\\n"
    hinted = kernel_from_source(tmp_path / "hinted", future + source)
    plain = kernel_from_source(tmp_path / "plain", source)
    intj.make_launcher(hinted, no_gpu=True).__self__.check()
    launch = intj.make_launcher(hinted, no_gpu=True)
    unhinted = intj.make_launcher(plain, no_gpu=True)
    for args in ((torch.empty(4), 3), (None, 16), (7, 1)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(0, *args)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\\n"],
    ids=["evaluated", "postponed"],
)
def test_a_hinted_helper_launches_as_the_unhinted_one(tmp_path, future):
    """Root and helper unhinted, in the hinted test's order."""
    import torch

    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    source = (
        "import triton\\nimport triton.language as tl\\n\\n"
        "@triton.jit\\ndef helper(v):\\n    return v + 1\\n\\n"
        "@triton.jit\\ndef kernel(x, o):\\n    tl.store(o, helper(tl.load(x)))\\n"
    )
    hinted = kernel_from_source(tmp_path / "hinted", future + source)
    plain = kernel_from_source(tmp_path / "plain", source)
    intj.make_launcher(hinted, no_gpu=True).__self__.check()
    launch = intj.make_launcher(hinted, no_gpu=True)
    unhinted = intj.make_launcher(plain, no_gpu=True)
    for args in ((torch.empty(4), torch.empty(4)), (7, 16)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(0, *args)


# Task 7 render oracle (Round 14) -----------------------------------------------
_CLOSURE_HOLDER = """
import types
import triton
import triton.language as tl


def make():
    holder = types.ModuleType("holder")

    @triton.jit
    def kernel(x, y):
        holder

    return kernel


tensor_kernel = make()


@triton.jit
def plain(x, y):
    pass
"""


def test_a_tensor_hint_through_a_closure_keys_as_unhinted(tmp_path):
    """The closure-hinted kernel unhinted, in the hinted test's order."""
    import torch

    path = tmp_path / "closure_holder.py"
    path.write_text(_CLOSURE_HOLDER)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    launch = intj.make_launcher(module.tensor_kernel, no_gpu=True)
    unhinted = intj.make_launcher(module.plain, no_gpu=True)
    for args in ((torch.empty(4), torch.empty(4)), (7, 16)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(0, *args)
''',
    )


def _launcher_object(tree):
    edit(
        tree,
        "tests/test_launcher_object.py",
        append='''

# Task 7 render oracle (Round 15) -----------------------------------------------
@pytest.mark.parametrize("cxx", ["g++", "clang++"])
def test_the_layout_flag_reaches_only_a_compiler_that_takes_it(tmp_path, cxx):
    """The Task 7 test's subprocess host build under each compiler, on Task 6."""
    import os
    import shutil

    path = shutil.which(cxx)
    if path is None:
        pytest.skip(f"no {cxx}")
    (tmp_path / "kern.py").write_text(
        "import triton\\n\\n@triton.jit\\ndef k(x, n):\\n    pass\\n"
    )
    probe = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import kern
from intj import make_launcher
assert make_launcher(kern.k, no_gpu=True)(0, 0, 1, 7, 8) is None
"""
    env = {**os.environ, "CXX": path, "TRITON_HOME": str(tmp_path / "home")}
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env
    )
    assert run.returncode == 0, run.stderr[-3000:]
''',
    )


def _launcher(tree):
    edit(
        tree,
        "tests/test_launcher.py",
        (
            '        "plain",\n        "tensor_annotated",\n        "tensor_generic",\n        "optional_annotated",\n        "optional_generic",\n    ],\n)\ndef test_spec_key_is_never_coarser_than_triton(',
            '        "plain",\n        "plain_generic",\n        "tensor_annotated",\n        "tensor_generic",\n        "optional_annotated",\n        "optional_generic",\n    ],\n)\ndef test_spec_key_is_never_coarser_than_triton(',
        ),
        (
            '    launch = (\n        axpy_launcher\n        if kernel == "plain"\n        else make_launcher(jit, extra_annotation=extra)\n    )\n',
            "    launch = make_launcher(jit, extra_annotation=extra)  # Task 7: plain too\n",
        ),
        append='''

# Task 7 render oracle (Round 9) ------------------------------------------------
@pytest.mark.parametrize("kernel", [axpy_tensor, axpy_optional])
def test_tensor_hints_are_ignored_at_launch(kernel):
    """The unhinted twin's launcher, keyed as the hinted test keys it."""
    plain = make_launcher(axpy)
    x = torch.randn(64, device="cuda")
    y = torch.nn.Parameter(torch.randn(64, device="cuda"))
    o = torch.empty(64, device="cuda")
    plain(0, 0, 1, x, y, o, 64, 2.0, True, None, 64)
    torch.testing.assert_close(o, 2.0 * x + y.detach())
    device = torch.cuda.current_device()
    for args in (
        (x, y, o, 64, 2.0, True, None, 64),
        (x, 16, o, 64, 2.0, False, None, 64),
    ):
        plain.__self__.spec_key(device, *args)


_PLAIN_STORE = """
import triton
import triton.language as tl

@triton.jit
def scale(v, n):
    return v * n


@triton.jit
def hinted_store(o, x, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(o + i, scale(tl.load(x + i), n))
"""


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\\n"],
    ids=["evaluated", "postponed"],
)
def test_optional_and_union_hints_compile_and_launch(tmp_path, future):
    """The hinted store kernel, unhinted, under its module and name."""
    path = tmp_path / "hinted_store.py"
    path.write_text(future + _PLAIN_STORE)
    spec = importlib.util.spec_from_file_location("hinted_store", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch = make_launcher(module.hinted_store)
    launch(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)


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


def _oracle_module(path, source):
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("first", ["triton", "intj"])
def test_a_constexpr_function_sees_the_jit_function_itself(tmp_path, monkeypatch, first):
    """Task 6 compiles the user's objects: both orders store 1."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernel = _oracle_module(tmp_path / "identity_store.py", _IDENTITY_STORE).identity_store
    theirs = torch.zeros(1, dtype=torch.int32, device="cuda")
    ours = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch = make_launcher(kernel, return_compiled=True)
    runs = [lambda: kernel[(1,)](theirs), lambda: launch(*_gpu_controls(), ours)]
    for run in runs if first == "triton" else runs[::-1]:
        run()
    torch.cuda.synchronize()
    assert (theirs.item(), ours.item()) == (1, 1)


_QUALIFIED_STORE = """
import types
import triton
import triton.language as tl

@triton.jit
def _scale(v, n{default}):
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
    """The helper unhinted, under its module and name."""
    source = _QUALIFIED_STORE.format(
        default="=3" if default else "", n="" if default else ", n"
    )
    module = _oracle_module(tmp_path / "qualified_store.py", source)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    make_launcher(module.qualified_store)(*_gpu_controls(), o, x, 3.0, 16)
    torch.testing.assert_close(o, x * 3.0)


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
    """The same launchers on Task 6, which compiles every callee as Triton does."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    hinted = _oracle_module(
        tmp_path / "hinted" / "late_store.py",
        _LATE_STORE.format(hint=": Optional[tl.tensor]", factor=2),
    )
    with pytest.raises(Exception):
        make_launcher(hinted.late_store)(*_gpu_controls(), torch.empty_like(x), x, 16)
    plain = _oracle_module(
        tmp_path / "plain" / "late_store.py", _LATE_STORE.format(hint="", factor=5)
    )
    ours = torch.empty_like(x)
    make_launcher(plain.late_store, return_compiled=True)(*_gpu_controls(), ours, x, 16)
    torch.testing.assert_close(ours, x * 5)


def _first_call(call):
    try:
        call()
    except Exception:  # only the render matters: Task 6 compiles as it did
        pass


_LATE_RETURN = """
import types
import triton
import triton.language as tl

@triton.jit
def hidden(v):
    return v + 7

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
    """The Task 7 test's two launchers, rendered by Task 6 in the same order."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "h").mkdir()
    (tmp_path / "p").mkdir()
    hidden = _oracle_module(
        tmp_path / "h" / "late_return_store.py", _LATE_RETURN.format(helper="hidden")
    )
    plain = _oracle_module(
        tmp_path / "p" / "late_return_store.py", _LATE_RETURN.format(helper="plain")
    )
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(lambda: make_launcher(hidden.late_return_store)(*_gpu_controls(), out))
    _first_call(
        lambda: make_launcher(plain.late_return_store, return_compiled=True)(
            *_gpu_controls(), out
        )
    )


_ATTRIBUTE_STORE = """
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = tl.constexpr({value})

@triton.jit
def helper(v):
    return v + cfg.G

@triton.jit
def attribute_store(out):
    tl.store(out, helper(3))
"""


def test_a_module_attribute_a_walked_helper_reads_is_in_its_identity(
    tmp_path, monkeypatch
):
    """The Task 7 test's two assume_constant_globals launchers, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    for value in (7, 29):
        (tmp_path / str(value)).mkdir()
        module = _oracle_module(
            tmp_path / str(value) / "attribute_store.py",
            _ATTRIBUTE_STORE.format(value=value),
        )
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        _first_call(
            lambda: make_launcher(module.attribute_store, assume_constant_globals=True)(
                *_gpu_controls(), out
            )
        )


_SELECTED = """
import types
import triton
import triton.language as tl

@triton.jit
def _scale(v):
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
    """The Task 7 test's hinted, then plain launcher, on Task 6 (both unhinted)."""
    for name in ("h", "p"):
        (tmp_path / name).mkdir()
        module = _oracle_module(tmp_path / name / "selected.py", _SELECTED)
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        if form == "local-alias":
            _first_call(lambda: make_launcher(module.aliased_store)(*_gpu_controls(), out))
        else:
            _first_call(
                lambda: make_launcher(module.passed_store)(
                    *_gpu_controls(), out, module._scale
                )
            )


_GLUON_SCALED = """
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def gluon_scale(v, s):
    return v * s

@gluon.jit
def gluon_scaled_copy(x, o, n, BLOCK: gl.constexpr, WARP: gl.constexpr):
    off = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WARP], [4], [0])
    )
    gl.store(o + off, gluon_scale(gl.load(x + off, mask=off < n, other=0), 2.0), mask=off < n)
"""


def test_a_gluon_kernel_compiles_a_hinted_helper_from_its_view(tmp_path):
    """The Gluon kernel with its helper unhinted, on Task 6."""
    module = _oracle_module(tmp_path / "gluon_scaled.py", _GLUON_SCALED)
    target = triton.runtime.driver.active.get_current_target()
    n, block = 257, 256
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    launch(
        make_launcher(module.gluon_scaled_copy),
        (triton.cdiv(n, block),),
        x, o, n, block, target.warp_size,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(o, x * 2.0)


# Task 7 render oracle (Round 14): each test's launches, helpers unhinted ------
_R14_BINDINGS = """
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

_R14_GLOBAL_READS = """
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))

@triton.jit
def hinted_helper(v):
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

_R14_TUPLE_READ = """
import triton
import triton.language as tl

TABLE = (0,)

@triton.constexpr_function
def pick(i):
    return TABLE[i]

@triton.jit
def tuple_helper(v):
    return v + pick(0)

@triton.jit
def tuple_store(out):
    tl.store(out, tuple_helper(3))
"""

_R14_LATE_OPTIONAL = """
import types
import triton
import triton.language as tl

@triton.jit
def helper(v):
    return v + 7

cfg = types.ModuleType("cfg")
cfg.helper = helper

@triton.jit
def late_optional_store(out):
    tl.store(out, getattr(cfg, "helper")(3))
"""


def _r14_four(tmp_path, monkeypatch, source, kernel, bind, **keywords):
    """Two imports of one file, each launched in a shared cache, then a cold one."""
    modules = [_oracle_module(tmp_path / "same_source.py", source) for _ in range(2)]
    bind(modules)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for cache, module in zip(("shared", "shared", "cold0", "cold1"), modules * 2):
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / cache))
        _first_call(
            lambda: make_launcher(
                getattr(module, kernel), return_compiled=True, **keywords
            )(*_gpu_controls(), out)
        )


@pytest.mark.parametrize("first", [0, 1])
def test_each_callee_codegen_binds_is_in_the_identity(tmp_path, monkeypatch, first):
    """The Task 7 test's four launches, on Task 6."""

    def bind(modules):
        for module, (one, two) in zip(modules, (("add1", "mul5"), ("mul5", "add1"))):
            module.cfg.FIRST = getattr(module, one)
            module.cfg.SECOND = getattr(module, two)

    _r14_four(tmp_path, monkeypatch, _R14_BINDINGS, "bound_store", bind)


@pytest.mark.parametrize("first", [0, 1])
def test_a_late_callee_s_noinline_is_in_the_identity(tmp_path, monkeypatch, first):
    """The Task 7 test's four launches, on Task 6."""

    def bind(modules):
        for module, noinline in zip(modules, (False, True)):
            module.cfg.helper = module.make(noinline)

    _r14_four(tmp_path, monkeypatch, _R14_BINDINGS, "late_store", bind)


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
    """The Task 7 test's four launches, on Task 6 (helpers unhinted)."""
    tuple_read = store == "tuple_store"

    def bind(modules):
        for module, value in zip(modules, (1, 3) if tuple_read else (7, 29)):
            if tuple_read:
                module.TABLE = (value,)
            else:
                module.cfg.G = value

    source = _R14_TUPLE_READ if tuple_read else _R14_GLOBAL_READS
    _r14_four(
        tmp_path, monkeypatch, source, store, bind, assume_constant_globals=promise
    )


@pytest.mark.parametrize("store", ["getattr_store", "alias_store"])
def test_a_module_read_the_check_cannot_see_is_refused_when_codegen_makes_it(
    tmp_path, store
):
    """The Task 7 test's one launcher, checked, then called twice, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R14_GLOBAL_READS)
    module.cfg.G = 7
    launch = make_launcher(getattr(module, store))
    launch.__self__.check()
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for _ in range(2):
        _first_call(lambda: launch(*_gpu_controls(), out))


_R14_DEFAULTS = """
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
    """The Task 7 test's two launchers, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R14_DEFAULTS)
    for store in ("triton_default_store", "user_default_store"):
        out = torch.zeros(1, dtype=torch.int32, device="cuda")
        _first_call(
            lambda: make_launcher(getattr(module, store), return_compiled=True)(
                *_gpu_controls(), out
            )
        )


_R15_READ_FORMS = """
import os
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = int(os.environ.get("INTJ_TEST_G", "0"))
twin = types.ModuleType("cfg")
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

_R15_IMPORTED_GETATTR = """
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

_R15_CONSTEXPR_CALLEE = """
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

_R15_GETATTR_DEFAULTS = """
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


def _r15_imports(tmp_path, monkeypatch, source, values):
    modules = []
    for value in values:
        monkeypatch.setenv("INTJ_TEST_G", str(value))
        modules.append(_oracle_module(tmp_path / "same_source.py", source))
    return modules


def _r15_launches(tmp_path, monkeypatch, calls):
    """Each call once, in its own cache directory: one module resolution each."""
    for i, call in enumerate(calls):
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / f"cache{i}"))
        _first_call(call)


def test_an_imported_getattr_is_a_read_like_the_builtin(tmp_path, monkeypatch):
    """The Task 7 test's nine launches, on Task 6."""
    modules = _r15_imports(tmp_path, monkeypatch, _R15_IMPORTED_GETATTR, (4, 5))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [lambda: make_launcher(modules[0].imported_getattr_store)(*_gpu_controls(), out)]
    calls += [
        lambda m=m: make_launcher(
            m.imported_getattr_store, assume_constant_globals=True, return_compiled=True
        )(*_gpu_controls(), out)
        for m in modules * 4
    ]
    _r15_launches(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("first", [0, 1])
def test_hasattr_on_a_module_is_a_read(tmp_path, monkeypatch, first):
    """The Task 7 test's five launches, on Task 6."""
    modules = [_oracle_module(tmp_path / "same_source.py", _R15_READ_FORMS) for _ in range(2)]
    modules[0].cfg.FLAG = True
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [lambda: make_launcher(modules[0].hasattr_store)(*_gpu_controls(), out)]
    calls += [
        lambda m=m: make_launcher(
            m.hasattr_store, assume_constant_globals=True, return_compiled=True
        )(*_gpu_controls(), out)
        for m in modules * 2
    ]
    _r15_launches(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("store", ["selected_callable_store", "builtin_selector_store"])
def test_a_selector_codegen_reads_is_in_the_identity(tmp_path, monkeypatch, store, first):
    """The Task 7 test's four launches, on Task 6."""
    modules = [_oracle_module(tmp_path / "same_source.py", _R15_READ_FORMS) for _ in range(2)]
    if store == "selected_callable_store":
        modules[0].cfg.FN, modules[1].cfg.FN = (lambda v: v + 1), (lambda v: v * 5)
        dtype = torch.int32
    else:
        modules[0].cfg.OP, modules[1].cfg.OP = tl.exp, tl.log
        dtype = torch.float32
    out = torch.zeros(1, dtype=dtype, device="cuda")
    calls = [
        lambda m=m: make_launcher(getattr(m, store), return_compiled=True)(
            *_gpu_controls(), out
        )
        for m in modules * 2
    ]
    _r15_launches(tmp_path, monkeypatch, calls)


def test_each_module_owner_meets_the_policy_on_its_own(tmp_path):
    """The Task 7 test's one launcher, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R15_READ_FORMS)
    module.cfg.G, module.twin.G = 1, [1, 2]
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(
        lambda: make_launcher(module.two_owners_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )
    )


def test_a_constexpr_callee_s_noinline_is_in_the_launcher_key(tmp_path):
    """The Task 7 test's one launcher with both helpers, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R15_CONSTEXPR_CALLEE)
    launch = make_launcher(module.passed_store, return_compiled=True)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for fn in (module.inlined, module.outlined):
        _first_call(lambda fn=fn: launch(*_gpu_controls(), out, fn))


@pytest.mark.parametrize("first", [0, 1])
def test_a_constexpr_callee_s_noinline_is_in_the_identity(tmp_path, monkeypatch, first):
    """The Task 7 test's four launches, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R15_CONSTEXPR_CALLEE)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda fn=fn: make_launcher(module.passed_store, return_compiled=True)(
            *_gpu_controls(), out, fn
        )
        for fn in (module.inlined, module.outlined) * 2
    ]
    _r15_launches(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("override", [False, True], ids=["default", "override"])
@pytest.mark.parametrize("form", ["literal", "dot", "builtin"])
def test_a_default_reads_globals_as_triton_lets_it(tmp_path, monkeypatch, form, override):
    """The Task 7 test's one launch, on Task 6."""
    (module,) = _r15_imports(tmp_path, monkeypatch, _R15_GETATTR_DEFAULTS, (7,))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _r15_launches(
        tmp_path,
        monkeypatch,
        [lambda: make_launcher(getattr(module, f"{form}_store"))(*_gpu_controls(), out, override)],
    )


@pytest.mark.parametrize("first", [0, 1])
def test_each_value_a_getattr_default_binds_gets_its_binary(tmp_path, monkeypatch, first):
    """The Task 7 test's four launches, on Task 6."""
    modules = _r15_imports(tmp_path, monkeypatch, _R15_GETATTR_DEFAULTS, (7, 4))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda m=m: make_launcher(m.builtin_store, return_compiled=True)(
            *_gpu_controls(), out, False
        )
        for m in modules * 2
    ]
    _r15_launches(tmp_path, monkeypatch, calls)



# Task 7 render oracle (Round 16) -----------------------------------------------
_R16_CONSTEXPR_VALUES = """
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

_R16_CONSTEXPR_FUNCTION_READ = """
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

_R16_DEFAULTED_HELPER = """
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

_R16_PASSING_ROOT = """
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

_R16_READ_POLICY = """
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


def _r16_launch_all(tmp_path, monkeypatch, calls):
    """Each call once, in its own cache directory: one module resolution each."""
    for i, call in enumerate(calls):
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / f"r16cache{i}"))
        _first_call(call)


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize(
    "store,expected",
    [("noinline_value_store", [7, 19]), ("walked_and_passed_store", [15, 15])],
    ids=["read-not-called", "walked-and-passed"],
)
def test_a_constexpr_callee_s_noinline_is_keyed_however_codegen_uses_it(
    tmp_path, monkeypatch, store, expected, first
):
    """The Task 7 test's four launches, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R16_CONSTEXPR_VALUES)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda fn=fn: make_launcher(getattr(module, store), return_compiled=True)(
            *_gpu_controls(), out, fn
        )
        for fn in (module.inlined, module.outlined) * 2
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("first", [0, 1])
def test_a_jit_function_getattr_selects_is_in_the_identity(tmp_path, monkeypatch, first):
    """The Task 7 test's four launches, on Task 6."""
    modules = [_oracle_module(tmp_path / "same_source.py", _R16_CONSTEXPR_VALUES) for _ in range(2)]
    modules[0].cfg.F, modules[1].cfg.F = modules[0].inlined, modules[1].outlined
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda m=m: make_launcher(m.selector_is_store, return_compiled=True)(
            *_gpu_controls(), out, m.inlined
        )
        for m in modules * 2
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("first", [0, 1])
def test_a_constexpr_function_s_dynamic_read_meets_the_policy(
    tmp_path, monkeypatch, first
):
    """The Task 7 test's four promise launches, on Task 6 (its check builds nothing)."""
    modules = [_oracle_module(tmp_path / "same_source.py", _R16_CONSTEXPR_FUNCTION_READ) for _ in range(2)]
    for module, value in zip(modules, (7, 19)):
        module.cfg.G = value
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda m=m: make_launcher(
            m.constexpr_read_store, assume_constant_globals=True, return_compiled=True
        )(*_gpu_controls(), out)
        for m in modules * 2
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


def test_one_launcher_tells_same_source_helpers_apart(tmp_path, monkeypatch):
    """The Task 7 test's two launchers, each given both helpers, on Task 6."""
    helpers = []
    for value in (4, 9):
        monkeypatch.setenv("INTJ_TEST_G", str(value))
        helpers.append(_oracle_module(tmp_path / "same_source.py", _R16_DEFAULTED_HELPER).helper)
    (tmp_path / "root").mkdir()
    root = _oracle_module(tmp_path / "root" / "root.py", _R16_PASSING_ROOT)
    root.first = helpers[0]
    for store in ("passed_default_store", "identity_store"):
        launch = make_launcher(getattr(root, store))
        for helper in helpers:
            out = torch.zeros(1, dtype=torch.int32, device="cuda")
            _first_call(lambda: launch(*_gpu_controls(), out, helper))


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
    """The Task 7 test's one launch (none at a refusing check), on Task 6; Task 6's
    walk refuses a class global, so its launch makes the promise."""
    if outcome == "refused at check":
        return
    module = _oracle_module(tmp_path / "same_source.py", _R16_READ_POLICY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    promise = store == "class_dot_store"
    _first_call(
        lambda: make_launcher(getattr(module, store), assume_constant_globals=promise)(
            *_gpu_controls(), out
        )
    )


def test_a_supported_tuple_read_through_getattr_is_admitted(tmp_path):
    """The Task 7 test's one launch, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R16_READ_POLICY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(
        lambda: make_launcher(module.nested_tuple_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )
    )


def test_a_presence_test_does_not_hide_a_value_read(tmp_path):
    """The Task 7 test's one launch, on Task 6."""
    module = _oracle_module(tmp_path / "same_source.py", _R16_READ_POLICY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(
        lambda: make_launcher(module.presence_then_value_store, assume_constant_globals=True)(
            *_gpu_controls(), out
        )
    )


def test_starred_builtin_arguments_expand_as_triton_expands_them(tmp_path, monkeypatch):
    """The Task 7 test's one launch, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _oracle_module(tmp_path / "same_source.py", _R16_READ_POLICY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(lambda: make_launcher(module.starred_getattr_store)(*_gpu_controls(), out))


@pytest.mark.parametrize("first", [0, 1])
def test_a_cached_binary_is_used_only_for_the_ir_it_was_built_from(
    tmp_path, monkeypatch, first
):
    """The Task 7 test's two promise launches, on Task 6."""
    modules = _r15_imports(tmp_path, monkeypatch, _R15_IMPORTED_GETATTR, (4, 5))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda m=m: make_launcher(
            m.imported_getattr_store, assume_constant_globals=True, return_compiled=True
        )(*_gpu_controls(), out)
        for m in modules
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


def test_a_late_callee_meets_triton_s_own_check(tmp_path, monkeypatch):
    """The Task 7 test's one launcher, called twice, on Task 6 (helper unhinted)."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _oracle_module(tmp_path / "same_source.py", _R14_LATE_OPTIONAL)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch = make_launcher(module.late_optional_store)
    for _ in range(2):
        _first_call(lambda: launch(*_gpu_controls(), out))


# Task 7 render oracle (Round 17) -----------------------------------------------
_R17_NATIVE_BUILTINS = """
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

_R17_ASSEMBLY = """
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
            '.set " loc(first)", 7\\\\n.set " loc(other)", 19\\\\nv_mov_b32 $0, " loc(first)"',
            constraints="=v", args=(), dtype=tl.int32, is_pure=True, pack=1)
    else:
        val = tl.inline_asm_elementwise(
            '.set " loc(first)", 7\\\\n.set " loc(other)", 19\\\\nv_mov_b32 $0, " loc(other)"',
            constraints="=v", args=(), dtype=tl.int32, is_pure=True, pack=1)
    tl.store(out, val)

@triton.jit
def identity_store(out, FN: tl.constexpr):
    tl.store(out, 19 if FN is first else 7)
"""

_R17_RETRIED = """
import triton
import triton.language as tl

@triton.jit
def read_store(out):
    tl.store(out, getattr(cfg, "G"))
"""


@pytest.mark.parametrize("first", ["intj", "native"])
@pytest.mark.parametrize("store", ["module_name_store", "identity_store"])
def test_a_kernel_sees_the_real_builtins(tmp_path, monkeypatch, store, first):
    """The Task 7 test's one intj launch, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _oracle_module(tmp_path / "same_source.py", _R17_NATIVE_BUILTINS)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(
        lambda: make_launcher(getattr(module, store), return_compiled=True)(
            *_gpu_controls(), out
        )
    )


@pytest.mark.parametrize("store", ["held_store", "qualified_store", "string_key_store"])
def test_every_invocation_of_getattr_meets_the_policy(tmp_path, monkeypatch, store):
    """The Task 7 test's refused launch, then its eight promise launches in the
    order `_one_cache_then_cold` makes them for first=0 and first=1, on Task 6."""
    modules = _r15_imports(tmp_path, monkeypatch, _R17_NATIVE_BUILTINS, (4, 5))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(lambda: make_launcher(getattr(modules[0], store))(*_gpu_controls(), out))
    calls = [
        lambda m=modules[i]: make_launcher(
            getattr(m, store), assume_constant_globals=True, return_compiled=True
        )(*_gpu_controls(), out)
        for i in (0, 1, 0, 1, 1, 0, 0, 1)
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("native", [False, True], ids=["classified", "forced-native"])
@pytest.mark.parametrize("first", [0, 1])
def test_ir_that_differs_only_inside_a_string_is_other_ir(
    tmp_path, monkeypatch, first, native
):
    """The Task 7 test's launches, two warm then (classified) two cold, on Task 6."""
    if not torch.version.hip:
        pytest.skip("the inline assembly is AMDGPU's")
    module = _oracle_module(tmp_path / "same_source.py", _R17_ASSEMBLY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    fns = (module.first, module.other)
    order = (first, 1 - first) + (() if native else (0, 1))
    calls = [
        lambda fn=fns[i]: make_launcher(module.say_store, return_compiled=True)(
            *_gpu_controls(), out, fn
        )
        for i in order
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


def test_the_same_kernel_from_another_path_reuses_triton_s_binary(tmp_path, monkeypatch):
    """The Task 7 test's two launches, one per path, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for directory in ("a", "b"):
        (tmp_path / directory).mkdir()
        module = _oracle_module(tmp_path / directory / "k.py", _R15_CONSTEXPR_CALLEE)
        _first_call(
            lambda: make_launcher(module.passed_store, return_compiled=True)(
                *_gpu_controls(), out, module.inlined
            )
        )


def test_competing_writers_never_mix_one_group(tmp_path, monkeypatch):
    """The Task 7 test's three launches (writer A, writer B inside A's compile, a
    third), in the order their modules resolve, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    module = _oracle_module(tmp_path / "same_source.py", _R17_ASSEMBLY)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for fn in (module.first, module.other, module.other):
        _first_call(lambda: make_launcher(module.identity_store)(*_gpu_controls(), out, fn))


def test_a_retry_lowers_the_ir_its_identity_fingerprints(tmp_path, monkeypatch):
    """The Task 7 test's two promise launches, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for value in (10, 19):
        module = _oracle_module(tmp_path / "same_source.py", _R17_RETRIED)
        module.cfg = types.ModuleType("cfg")
        module.cfg.G = value
        _first_call(
            lambda: make_launcher(module.read_store, assume_constant_globals=True)(
                *_gpu_controls(), out
            )
        )


# Task 7 render oracle (Round 18) -----------------------------------------------
_R18_CAPTURED = """
import types
import triton
import triton.language as tl

def make_helper():
    @triton.jit
    def helper(v):
        return v + 1
    return helper

first = make_helper()
other = first

def make_root(a, b):
    @triton.jit
    def closure_store(out):
        tl.store(out, 7 if a is b else 19)
    return closure_store

closure_same = make_root(first, first)
closure_distinct = make_root(first, make_helper())

cfg = types.ModuleType("cfg")
cfg.A = cfg.B = first

@triton.jit
def global_store(out):
    tl.store(out, 7 if first is other else 19)

@triton.jit
def attribute_store(out):
    tl.store(out, 7 if cfg.A is cfg.B else 19)
"""

def _r18_captured(tmp_path, origin):
    modules = [_oracle_module(tmp_path / "same_source.py", _R18_CAPTURED) for _ in range(2)]
    if origin == "closure":
        return [modules[0].closure_same, modules[0].closure_distinct]
    if origin == "global":
        modules[1].other = modules[1].make_helper()
        return [modules[0].global_store, modules[1].global_store]
    modules[1].cfg.B = modules[1].make_helper()
    return [modules[0].attribute_store, modules[1].attribute_store]


#: the launch order `_one_cache_then_cold` makes for first=0, then first=1
_R18_TWICE = (0, 1, 0, 1, 1, 0, 0, 1)


@pytest.mark.parametrize("origin", ["closure", "global", "attribute"])
def test_jit_data_from_any_origin_leaves_triton_s_identity(tmp_path, monkeypatch, origin):
    """The Task 7 test's eight launches, on Task 6."""
    kernels = _r18_captured(tmp_path, origin)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    calls = [
        lambda k=kernels[i]: make_launcher(k, return_compiled=True)(*_gpu_controls(), out)
        for i in _R18_TWICE
    ]
    _r16_launch_all(tmp_path, monkeypatch, calls)


@pytest.mark.parametrize("reader", [0, 1])
@pytest.mark.parametrize("origin", ["closure", "global", "attribute"])
def test_two_intj_writers_never_mix_one_group(tmp_path, monkeypatch, origin, reader):
    """The Task 7 test's writer A, writer B and reader, in the order their modules
    resolve, on Task 6."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    kernels = _r18_captured(tmp_path, origin)
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    for i in (1 - reader, reader, reader):
        _first_call(lambda k=kernels[i]: make_launcher(k)(*_gpu_controls(), out))


# Task 7 render oracle (Round 19) -----------------------------------------------
_R19_ORDINARY = """
import triton
import triton.language as tl

@triton.constexpr_function
def width(n):
    return n.bit_length()

@triton.constexpr_function
def literal():
    return (123).bit_length()

@triton.jit
def width_store(out, N: tl.constexpr):
    tl.store(out, width(N))

@triton.jit
def literal_store(out):
    tl.store(out, literal())

@triton.jit
def activation_store(out, ACTIVATION: tl.constexpr):
    tl.store(out, 3 if ACTIVATION == "relu" else 5)

@triton.jit
def int_store(out, V: tl.constexpr):
    tl.store(out, V + 1)

@triton.jit
def store(out):
    tl.store(out, 7)
"""


def _r19_ordinary(tmp_path, monkeypatch, where="k.py"):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / where
    path.parent.mkdir(parents=True, exist_ok=True)
    return _oracle_module(path, _R19_ORDINARY)


def _r19_launch(kernel, *args):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _first_call(lambda: make_launcher(kernel, return_compiled=True)(*_gpu_controls(), out, *args))


@pytest.mark.parametrize(
    "store,args,expected",
    [("width_store", (33,), 6), ("literal_store", (), 7)],
    ids=["parameter", "literal"],
)
def test_a_pure_constexpr_method_needs_no_promise(tmp_path, monkeypatch, store, args, expected):
    """The Task 7 test's one intj launch, on Task 6 (its check renders nothing)."""
    module = _r19_ordinary(tmp_path, monkeypatch)
    _r19_launch(getattr(module, store), *args)


@pytest.mark.parametrize("first", ["intj", "native"])
def test_a_plain_string_constexpr_keeps_triton_s_identity(tmp_path, monkeypatch, first):
    """The Task 7 test's one intj launch, on Task 6."""
    module = _r19_ordinary(tmp_path, monkeypatch)
    _r19_launch(module.activation_store, "relu")


def test_native_triton_s_group_at_another_path_is_reused(tmp_path, monkeypatch):
    """The Task 7 test's one intj launch, at path B, on Task 6."""
    module = _r19_ordinary(tmp_path, monkeypatch, where="b/k.py")
    _r19_launch(module.int_store, 6)


def test_a_native_key_override_reaches_intj_s_compile(tmp_path, monkeypatch):
    """The Task 7 test's one intj launch, on Task 6."""
    module = _r19_ordinary(tmp_path, monkeypatch)
    _r19_launch(module.store)


# Task 7 render oracle (Round 20) -----------------------------------------------
_R20_REBOUND = """
import triton
import triton.language as tl

@triton.constexpr_function
def select_type():
    reader = getattr
    dtype = reader(tl, "int32")
    reader = min
    return dtype

@triton.jit
def rebound_store(out):
    tl.store(out, tl.full((), 7, select_type()))
"""


def test_a_rebound_lookup_alias_needs_no_promise(tmp_path, monkeypatch):
    """The Task 7 test's one intj launch, on Task 6 (its check renders nothing)."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "intj"))
    _r19_launch(_oracle_module(tmp_path / "k.py", _R20_REBOUND).rebound_store)
''',
    )


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "tree":
        make(Path(rest[0]))
    elif command == "select":
        print(SELECT)
    elif command == "manifest":
        sys.stdout.write(manifest(Path(rest[0])))
    else:
        sys.exit("usage: make_oracle.py tree TREE | select | manifest DIR")
