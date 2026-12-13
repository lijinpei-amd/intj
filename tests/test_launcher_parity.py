# pyright: standard
"""Spec keys and compile hashes never coarser than Triton's: parity, baked values,
object constexprs and annotated launchers.

Kernels and shared helpers live in `test_launcher.py`.
"""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import itertools
import types
import weakref

import pytest
import torch
import triton
import triton.compiler as triton_compiler
import triton.language as tl

from intj import compiler, launcher, make_launcher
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
from intj.launcher import module_of
from knob_helpers import (
    needs_pointer_range,
    triton_specialization,
)
from test_launcher import (
    _OnConstexpr,
    _gpu_controls,
    _thrice,
    _twice,
    _unwrap,
    act_apply_store,
    act_store,
    annotated_baked,
    annotated_null,
    annotated_store,
    apply_store,
    axpy,
    axpy_optional,
    axpy_tensor,
    cast_store,
    check_matches_triton,
    check_same_ast_source,
    launch,
    parity_dns,
    parity_dnsa,
    parity_gluon,
    parity_i64,
    parity_typed,
    parity_u8,
    parity_untyped,
    python_annotated,
    scale,
    store_one,
    typed_f32,
    typed_f64,
    typed_i1,
    typed_i32,
    typed_u64,
    untyped_store,
)

# the fixtures this file's tests take as parameters
from test_launcher import (
    pointer_kernel,  # noqa: F401
    power_kernel,  # noqa: F401
    scalar_kernel,  # noqa: F401
)

#: tests moved out of test_launcher.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_launcher.py"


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
        {"n": Param(type=(tl.int32, tl.int64, tl.uint64))}
        if kernel.endswith("_generic")
        else None
    )
    # its own launcher, plain too: a hinted case renders as its plain twin
    launch = make_launcher(jit, annotations=extra)
    module = module_of(launch)
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.compiler import make_backend

    params, _, _ = _launcher_params(resolve_annotations(jit, extra))
    plain_params, _, _ = _launcher_params(resolve_annotations(axpy, extra))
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


def test_python_annotated_params_compile_like_triton():
    """Type-annotated parameters get triton's `(annotation,) + specialize[1:]`.

    An `int` or `tl.int64` parameter equal to 1 stays a runtime integer (only
    divisibility survives), `float`/`bool` are never specialized, and the
    unannotated `m` still folds 1 -- intj must hand the compiler exactly that.
    """
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.compiler import make_backend

    launch = make_launcher(python_annotated)
    module = module_of(launch)
    params, _, _ = _launcher_params(resolve_annotations(python_annotated, None))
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
        assert dict(source.constexpr_values) == {
            (i,): args[i] for i, (ty, _) in enumerate(spec) if ty == "constexpr"
        }, args
        # `n` lists no attrs for 1 or a bool, and an empty one for 17
        check_same_ast_source(python_annotated, source, args)
        # ... under one key: an empty entry changes the hash, not the binary
        key, _ = launch.__self__.spec_key(0, *args)
        assert seen.setdefault(key, source) == source, args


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
    """`Param` assuming `held` and NEVER for every other fact the parameter's type holds."""
    from intj.scalar_types import fact_applies, inferred_type

    param = jit_func.params[jit_func.arg_names.index(name)]
    ty = param.annotation_type or (
        inferred_type(fields["value"]) if "value" in fields else None
    )
    holds = [
        f for f in (ONE, DIV16, RANGE32) if ty is None or fact_applies(ty, f.value)
    ]
    return Param(
        param_spec={f: ASSUME if f in held else NEVER for f in holds}, **fields
    )


def _parity_annotations(jit_func, facts):
    # RUNTIME, then the facts Triton gives x and s: assumed, assumed with every
    # other fact NEVER, or NEVER where it gives none
    yield None
    yield {
        name: Param(param_spec=dict.fromkeys(held, ASSUME))
        for name, held in facts.items()
    }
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
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params

    jit = PARITY_KERNELS[kernel]
    backend = make_backend(current_target())
    for args in _parity_calls():
        for extra in _parity_annotations(jit, _triton_facts(jit, args)):
            params, _, _ = _launcher_params(resolve_annotations(jit, extra))
            source = compiler_input(jit, params, args, backend)
            check_same_ast_source(jit, source, args)


@pytest.mark.parametrize("kernel", PARITY_KERNELS)
def test_compiled_kernel_hash_matches_triton_launch(kernel, tmp_path, monkeypatch):
    """A launcher compiles the kernel Triton's launch does, under its cache key.

    So a process using both compiles each kernel once. A Triton-typed `s` of
    1 and of 3 share an intj key (only an empty attrs entry tells them
    apart), so the call that misses decides which of Triton's hashes it gets.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))  # its own groups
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
        annotations={
            n: Param(param_spec=dict.fromkeys(f, ASSUME)) for n, f in facts.items()
        },
        return_compiled=True,
    )
    assert annotated(*_gpu_controls(), *args).hash == jit[(1,)](*args).hash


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
    yield Param(value=value)
    yield Param(value=value, param_spec=dict.fromkeys(facts, ASSUME))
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
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params

    jit = {**PARITY_KERNELS, "i64": parity_i64, "u8": parity_u8}[kernel]
    backend = make_backend(current_target())
    o, x = torch.zeros(64, device="cuda"), torch.ones(64, device="cuda")
    for value in BAKED_VALUES[kernel]:
        args = (o, x, value, 1.5, 4)
        for annotation in _baked_annotations(jit, args):
            variable_args, _, baked_params = _launcher_params(
                resolve_annotations(jit, {"s": annotation})
            )
            source = compiler_input(
                jit,
                variable_args,
                (o, x, 1.5, 4),
                backend,
                baked_params=baked_params,
            )
            check_same_ast_source(jit, source, args)


@pytest.mark.parametrize("kernel", ["untyped", "typed", "dns", "dnsa"])
def test_baked_int_launches_like_triton(kernel, tmp_path, monkeypatch):
    """A baked RUNTIME `s` launches Triton's binary for its value, hash and result."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))  # its own groups
    jit = PARITY_KERNELS[kernel]
    x = torch.ones(64, device="cuda")
    for value in (0, 1, 3):
        expected = torch.zeros(64, device="cuda")
        actual = torch.zeros_like(expected)
        reference = jit[(1,)](expected, x, value, 1.5, 4)
        launch = make_launcher(
            jit, annotations={"s": Param(value=value)}, return_compiled=True
        )
        compiled = launch(*_gpu_controls(), actual, x, 1.5, 4)
        torch.cuda.synchronize()
        assert compiled.hash == reference.hash, value
        torch.testing.assert_close(actual, expected)
        assert actual[value] == 5.5


@needs_pointer_range
def test_exactly_compiles_only_its_facts(tmp_path, monkeypatch):
    """Every fact fixed states what a hand-written ASTSource attrs entry does.

    `{RANGE32: ASSUME}` alone still measures divisibility and finds it on an
    aligned tensor; `{DIV16: NEVER, RANGE32: ASSUME}` compiles pointer_range
    alone, for any tensor, under the hand-written source's hash.
    """
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))  # its own groups
    from triton.compiler import ASTSource

    x = torch.zeros(4, dtype=torch.int32, device="cuda")
    extra = {"p": Param(type=tl.pointer_type(tl.int32))}

    def compiled(spec, tensor):
        annotation = {"p": dataclasses.replace(extra["p"], param_spec=spec)}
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
    """`Param(param_spec={PTR_RANGE: RUNTIME})` compiles the range `ptr_range()` reports.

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
            annotations={
                "p": Param(param_spec={PTR_RANGE if on else RANGE32: RUNTIME})
            },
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
        annotations={"p": Param(param_spec={PTR_RANGE: RUNTIME})},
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


def test_object_constexpr_key_is_never_coarser_than_triton():
    """Interned object constexprs get equal ids only for equal canonical values.

    This is the invariant for interned values, whichever object carries them.
    """
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.compiler import make_backend

    launch = make_launcher(act_store)
    module = module_of(launch)
    params, _, _ = _launcher_params(resolve_annotations(act_store, None))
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
    assert len(keys) == len(values) - 3  # "neg", tl.int32 and _twice each twice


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
    assert again is not _twice and apply(*_gpu_controls(), o, 3.0, again) is twice
    apply(*_gpu_controls(), o, 3.0, _thrice)
    torch.cuda.synchronize()
    assert o.item() == 9.0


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

    module_ref, launch_ref = weakref.ref(module), weakref.ref(launch)
    del launch, module, neg, same_neg, pos, neg_lines
    gc.collect()
    assert module_ref() is None and launch_ref() is None


def test_sibling_launchers_intern_independently(monkeypatch):
    """Sibling launchers of one binary intern object constexprs independently.

    Id 0 is "neg" in one launcher and "pos" in the other; each launches right,
    and each launcher's compiler cache compiles each variant once.
    """
    real, compiles = triton_compiler.compile, []

    def counted(*args, **kwargs):
        compiles.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(triton_compiler, "compile", counted)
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
    assert module_of(first).__file__ == module_of(second).__file__
    assert len(compiles) == 4  # One per variant in each launcher.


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


def test_object_table_references_die_with_the_launcher():
    """An object the table holds is released when the launcher is collected.

    The memo no longer holds it.  The object is a fresh tl.dtype, not a JIT
    function: triton keeps every JITFunction in a registry of its own.
    """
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
    del launch, module
    gc.collect()
    assert launch_ref() is None and dt_ref() is None


def test_annotated_cuda_compile_only():
    from intj.annotation import resolve_annotations
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile as triton_compile, make_backend

    target = GPUTarget("cuda", 80, 32)
    resolved = resolve_annotations(
        annotated_baked,
        {
            "x": Param(type=tl.float64, value=2.5),
            "BLOCK": Param(type=tl.int16, value=128),
            "o": Param(type=tl.pointer_type(tl.float64), param_spec={DIV16: ASSUME}),
            "bias": Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
        },
    )
    variable_args, _, baked_params = _launcher_params(resolved)
    source = compiler_input(
        annotated_baked,
        variable_args,
        (None, 7),
        make_backend(target),
        baked_params=baked_params,
    )
    compiled = triton_compile(source.ast_source(annotated_baked), target=target)
    assert compiled.asm["ptx"]


@pytest.mark.parametrize(
    "annotation,values,signature,output_dtype",
    [
        (
            Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
            (1, 17, -31),
            "i32",
            torch.int64,
        ),
        (Param(type=tl.float64), (1.0 + 2**-40, -0.5), "fp64", torch.float64),
        (
            Param(param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            (1, 17),
            "i32",
            torch.int64,
        ),
        (Param(), (1,), "constexpr", torch.int64),
        (
            Param(type=tl.int32, param_spec={ONE: ASSUME}),
            (1,),
            "constexpr",
            torch.int64,
        ),
        (
            Param(type=tl.int32, param_spec={DIV16: ASSUME}),
            (16, 32),
            "i32",
            torch.int64,
        ),
        (_OnConstexpr(Param(type=tl.int8)), (-128, 127), "constexpr", torch.int64),
        (_OnConstexpr(Param(type=tl.uint16)), (0, 2**16 - 1), "constexpr", torch.int64),
        (
            _OnConstexpr(Param(type=tl.int32)),
            (-(2**31), 2**31 - 1),
            "constexpr",
            torch.int64,
        ),
        (
            _OnConstexpr(Param(type=tl.int64)),
            (-(2**63), 2**63 - 1),
            "constexpr",
            torch.int64,
        ),
        (
            _OnConstexpr(Param(type=tl.float64)),
            (1.0 + 2**-40, -1.5),
            "constexpr",
            torch.float64,
        ),
        (
            _OnConstexpr(
                Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME})
            ),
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
            "x": Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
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
            "x": Param(type=tl.pointer_type(tl.float64), param_spec=specialize),
            "o": Param(type=tl.pointer_type(tl.float64), param_spec=specialize),
            "s": Param(type=tl.float64),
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
            "x": Param(type=tl.float64, value=2.5),
            "BLOCK": Param(type=tl.int16, value=128),
            "bias": Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
        },
        verify_annotation=True,
    )
    launch(launcher, (1,), actual, 7)
    torch.testing.assert_close(actual, expected_out)
    assert dict(annotated_baked.device_caches) == caches


@pytest.mark.parametrize(
    "annotation,values",
    [
        (Param(), (None, False, True, 0, 1, 16, 17, 2**31, 2**63, 1.0)),
        (
            Param(
                type=(tl.int32, tl.int64, tl.uint64),
                param_spec={ONE: NEVER, DIV16: NEVER},
            ),
            (1, 2**31, 2**63),
        ),
        (Param(type=tl.int32), (1, 16, 17)),
        (Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}), (1, 16, 17)),
        (Param(type=tl.int32, param_spec={DIV16: ASSUME}), (16, 32)),
        (Param(type=tl.int32, param_spec={ONE: ASSUME}), (1,)),
        (Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: ASSUME}), (16, 32)),
        (Param(param_spec={ONE: ASSUME, DIV16: NEVER, RANGE32: NEVER}), (1, 1.0, None)),
        (
            Param(param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            (None, False, True, 0, 1, 16, 17, 2**63),
        ),
        (
            _OnConstexpr(Param()),
            (None, False, True, 0, 1, 0.0, -0.0, 1.0, 2**31, 2**63),
        ),
        (_OnConstexpr(Param(type=(tl.int8, tl.int64))), (-128, 127, 128, 2**32)),
        (_OnConstexpr(Param(type=(tl.int8, tl.uint8))), (-128, 0, 127, 128, 255)),
        (
            _OnConstexpr(Param(type=(tl.int1, tl.int32, tl.float64))),
            (False, 0, 0.0, True, 1, 1.0),
        ),
        (
            _OnConstexpr(
                Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME})
            ),
            (0, 1, -1, 2, -2, 2**32, -(2**32)),
        ),
    ],
)
def test_annotated_spec_key_is_never_coarser_than_triton(
    tmp_path, scalar_kernel, annotation, values
):
    from intj.annotation import resolve_annotations
    from intj.backend import current_target
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.compiler import make_backend

    scalar_kernel, annotation = _unwrap(scalar_kernel, annotation, tmp_path)
    extra = {"x": annotation}
    params, _, _ = _launcher_params(resolve_annotations(scalar_kernel, extra))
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
    from intj.compiler import compiler_input
    from intj.render.plan import _launcher_params
    from triton.compiler import make_backend

    base = torch.empty(16, device="cuda")
    large = torch.empty(2**29 + 8, device="cuda")
    extra = {"x": Param(type=tl.pointer_type(tl.float32), param_spec=specialize)}
    params, _, _ = _launcher_params(resolve_annotations(pointer_kernel, extra))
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
def test_annotated_cold_invariant_checks_final_compiler_input(
    power_kernel, key, monkeypatch
):
    from intj import MakeLauncherOptions
    from intj.annotation import resolve_annotations
    from intj.compiler import KernelCompiler
    from intj.render.plan import _launcher_params

    def fake_compile(source, *, target, options):
        # stands in for Triton: this test checks identities, not binaries
        md = types.SimpleNamespace(
            num_ctas=1,
            launch_cooperative_grid=False,
            profile_scratch_size=0,
            warp_size=64,
            num_warps=4,
            shared=0,
        )
        return types.SimpleNamespace(
            metadata=md, src=source, function=0, _init_handles=lambda: None
        )

    monkeypatch.setattr(triton_compiler, "compile", fake_compile)
    variable_args, _, _ = _launcher_params(
        resolve_annotations(power_kernel, {"N": Param()})
    )
    state = KernelCompiler(
        power_kernel,
        compiler.build_compile_options(MakeLauncherOptions(power_kernel)),
        variable_args=variable_args,
    )
    device = torch.cuda.current_device()
    state.compile_miss(key, 0, device, 1)
    state.compile_miss(key, 0, device, 1)
    with pytest.raises(RuntimeError, match="two annotated ASTSource inputs"):
        state.compile_miss(key, 0, device, True)
    state.identity_by_spec_key.clear()
    state.compile_miss(key, 0, device, True)
    state.identity_by_spec_key.clear()
    state.compile_miss(key, 0, device, "a")  # Object values enter the identity too.
    state.compile_miss(key, 0, device, "a")
    with pytest.raises(RuntimeError, match="two annotated ASTSource inputs"):
        state.compile_miss(key, 0, device, "b")
