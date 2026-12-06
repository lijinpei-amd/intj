# pyright: standard

import dataclasses
import importlib.util
import json
from typing import Any, cast

import pytest
import triton
import triton.language as tl

import intj
from intj import (
    ASSUME,
    DIV16,
    NEVER,
    ONE,
    RANGE32,
    RUNTIME,
    Param,
    POWER_OF_TWO_OR_ZERO,
    PTR_RANGE,
)
from intj.annotation import UNSET, Fact, Spec, resolve_annotations
from intj.errors import UnsupportedKernel
from intj.render.plan import _launcher_params


def kernel_from_source(tmp_path, source):
    path = tmp_path / "annotated_kernel.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def kernel_with_params(tmp_path, params, decorator="@triton.jit"):
    return kernel_from_source(
        tmp_path,
        f"import intj\nimport triton\nimport triton.language as tl\n\n"
        f"{decorator}\ndef kernel({params}):\n    pass\n",
    )


def _modes(annotation):
    return (annotation.equal_to_one, annotation.aligned_16, annotation.pointer_range_32)


def _check(kernel, **keywords: Any):
    """Runs every check the first call of `kernel`'s host launcher would."""
    intj.make_launcher(kernel, no_gpu=True, **keywords).__self__.check()


@triton.jit(do_not_specialize=["base"])
def large_pointer_offset(base, out, first, second):
    first_offset = tl.cast(first, tl.int32) * (2**30 - 512)
    second_offset = tl.cast(second, tl.int32) * 512
    ptr = base + first_offset + second_offset
    tl.store(out, ptr.to(tl.int64) - base.to(tl.int64))


def test_public_annotation_names():
    for name in (
        "Param",
        "RUNTIME",
        "ASSUME",
        "NEVER",
        "ONE",
        "DIV16",
        "RANGE32",
        "PTR_RANGE",
        "POWER_OF_TWO_OR_ZERO",
    ):
        assert name in intj.__all__
    for name in (
        "Arg",
        "Argument",
        "Constexpr",
        "Annotation",
        "SpecializationPolicy",
        "AUTO",
        "Assume",
        "Exactly",
        "Fact",
        "EqualTo",
        "Aligned",
        "PointerRange",
    ):
        assert name not in intj.__all__ and not hasattr(intj, name)
    assert (RUNTIME, ASSUME, NEVER) == tuple(Spec)
    assert [s.value for s in Spec] == ["runtime", "assume", "never"]
    assert all(isinstance(s, str) for s in Spec)
    assert (ONE, DIV16, RANGE32, PTR_RANGE, POWER_OF_TWO_OR_ZERO) == tuple(Fact)
    assert intj.INT_TYPES == (tl.int32, tl.int64, tl.uint64)
    assert intj.FLOAT_TYPES == (tl.float32,)
    assert "UNSET" not in intj.__all__
    assert Param().type is UNSET and Param(type=None).type is None


def test_arg_is_an_immutable_keyword_only_value():
    arg = Param(type=[tl.int64, tl.int32], param_spec={DIV16: ASSUME, ONE: NEVER})
    same = Param(type=(tl.int64, tl.int32), param_spec={ONE: NEVER, DIV16: ASSUME})
    assert arg.type == (tl.int64, tl.int32)
    assert arg.param_spec == ((ONE, NEVER), (DIV16, ASSUME))
    assert arg == same and hash(arg) == hash(same)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(arg, "value", 1)
    with pytest.raises(TypeError):
        Param(tl.int32)  # pyright: ignore[reportCallIssue]  # keyword-only


@pytest.mark.parametrize(
    "build,error,match",
    [
        (lambda: Param(type=[]), ValueError, "type sequence must not be empty"),
        (lambda: Param(value=[1]), TypeError, "unhashable"),
        (
            lambda: Param(param_spec=cast(Any, [DIV16])),
            TypeError,
            "param_spec must map",
        ),
        (lambda: Param(param_spec=cast(Any, None)), TypeError, "param_spec must map"),
    ],
    ids=["empty-type", "unhashable", "list", "none"],
)
def test_arg_constructor_errors(build, error, match):
    with pytest.raises(error, match=match):
        build()


@pytest.mark.parametrize(
    "spec",
    [{DIV16: "assume"}, {"aligned_16": ASSUME}, {"aligned_16": "assume"}],
    ids=["str-behavior", "str-fact", "str-both"],
)
def test_arg_spec_refuses_plain_strings_equal_to_members(spec):
    """A str-enum member equals its string, and hashes like it, but only members count."""
    assert DIV16 == "aligned_16" and hash(DIV16) == hash("aligned_16")
    assert ASSUME == "assume"
    with pytest.raises(TypeError, match="param_spec must map Fact members"):
        Param(param_spec=cast(Any, spec))


@pytest.mark.parametrize(
    "params,fact,kind",
    [
        ("x: tl.constexpr", DIV16, "runtime"),
        ("x: tl.constexpr", PTR_RANGE, "runtime"),
        ("x", POWER_OF_TWO_OR_ZERO, "tl.constexpr"),
    ],
)
def test_a_fact_for_the_other_kind_is_refused(tmp_path, params, fact, kind):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=rf"{fact.name} applies to {kind} parameters"):
        _check(kernel, annotations={"x": Param(param_spec={fact: ASSUME})})


def test_arg_type_declares_a_runtime_type_or_allowlist(tmp_path):
    kernel = kernel_with_params(tmp_path, "p, n, f, z, B: tl.constexpr")
    p, n, f, z, b = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {
                "p": Param(type=tl.pointer_type(tl.float16)),
                "n": Param(type=intj.INT_TYPES),
                "f": Param(type=intj.FLOAT_TYPES),
                "z": Param(type=None),
                "B": Param(type=[tl.int32, tl.int16]),
            },
        )
    )
    assert (p.kind, p.types, p.triton_typed) == ("argument", ("*fp16",), False)
    assert n.types == ("i32", "i64", "u64")
    assert f.types == ("fp32",)
    assert z.types == (None,)
    assert (b.kind, b.types) == ("constexpr", ("i16", "i32"))


@pytest.mark.parametrize("default", [RUNTIME, NEVER])
def test_the_default_fills_only_facts_the_type_can_hold(tmp_path, default):
    """A fact the declared, baked or Triton type cannot hold is NEVER, whatever the default."""
    kernel = kernel_with_params(
        tmp_path,
        "u, t: tl.int64, q: tl.pointer_type(tl.float32), r: float, s: bool, "
        "i, p, f, z, m, pn, b, C: tl.constexpr",
    )
    modes = {
        r.name: _modes(r.annotation)
        for r in resolve_annotations(
            kernel,
            {
                "i": Param(type=intj.INT_TYPES),
                "p": Param(type=tl.pointer_type(tl.float16)),
                "f": Param(type=tl.float32),
                "z": Param(type=None),
                "m": Param(type=(tl.int32, tl.pointer_type(tl.float32))),
                "pn": Param(type=(tl.pointer_type(tl.float32), None)),
                "b": Param(value=16),
            },
            default,
        )
    }
    d = default
    assert modes == {
        "u": (d, d, d),  # untyped: an integer or a pointer
        "t": (NEVER, d, NEVER),  # Triton int: ONE by the typed rule, no RANGE32
        "q": (NEVER, d, d),  # Triton pointer
        "r": (NEVER, NEVER, NEVER),  # Triton float
        "s": (NEVER, NEVER, NEVER),  # Triton bool
        "i": (d, d, NEVER),
        "p": (NEVER, d, d),
        "f": (NEVER, NEVER, NEVER),
        "z": (NEVER, NEVER, NEVER),
        "m": (d, d, d),  # an allowlist holds what one of its types holds
        "pn": (NEVER, d, d),
        "b": (NEVER, ASSUME if d is RUNTIME else NEVER, NEVER),  # baked i32 16
        "C": (NEVER, NEVER, NEVER),  # no fact applies to a constexpr
    }


def test_spec_entries_set_their_facts_and_the_default_fills_the_rest(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n")
    x, n = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {
                "x": Param(param_spec={DIV16: ASSUME}),
                "n": Param(param_spec={ONE: NEVER}),
            },
        )
    )
    assert _modes(x) == (RUNTIME, ASSUME, RUNTIME)
    assert _modes(n) == (NEVER, RUNTIME, RUNTIME)


def test_explicit_runtime_entries_are_the_default(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    every = {ONE: RUNTIME, DIV16: RUNTIME, RANGE32: RUNTIME}
    assert resolve_annotations(
        kernel, {"x": Param(param_spec=every)}
    ) == resolve_annotations(kernel, None)


def test_arg_value_bakes_runtime_and_constexpr_parameters(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, BLOCK: tl.constexpr")
    resolved = resolve_annotations(
        kernel, {"n": Param(value=16), "BLOCK": Param(value=128)}
    )
    _, n, block = resolved
    assert (n.baked, n.annotation.types) == (16, ("i32",))
    assert n.annotation.baked_value == ("int", "16")
    # resolved from the value, as Triton specializes a passed 16; an i32
    # holds no RANGE32
    assert _modes(n.annotation) == (NEVER, ASSUME, NEVER)
    assert (block.baked, block.annotation.baked_value) == (128, ("int", "128"))
    variable_args, _, baked_params = _launcher_params(resolved)
    assert [(p.index, p.call_index) for p in variable_args] == [(0, 0)]
    assert [p.index for p in baked_params] == [1, 2]


@pytest.mark.parametrize(
    "spec,default,expected",
    [
        ({}, RUNTIME, (RUNTIME, False)),
        ({}, NEVER, (NEVER, False)),
        ({PTR_RANGE: NEVER}, RUNTIME, (RUNTIME, False)),
        ({PTR_RANGE: RUNTIME}, NEVER, (RUNTIME, True)),
        ({RANGE32: NEVER, PTR_RANGE: ASSUME}, RUNTIME, (ASSUME, True)),
    ],
)
def test_range_facts_resolve_one_measurement(tmp_path, spec, default, expected):
    kernel = kernel_with_params(tmp_path, "x")
    (x,) = resolve_annotations(kernel, {"x": Param(param_spec=spec)}, default)
    assert (x.annotation.pointer_range_32, x.annotation.ptr_range) == expected


@pytest.mark.parametrize("mode,width", [(ASSUME, 1), (NEVER, 8)])
def test_power_of_two_or_zero_selects_the_constexpr_payload_width(
    tmp_path, mode, width
):
    from intj.render.plan import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "N: tl.constexpr")
    annotations = {"N": Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: mode})}
    (n,) = resolve_annotations(kernel, annotations)
    assert n.annotation.power_of_two_or_zero is (mode is ASSUME)
    assert [(f.kind, f.width) for f in _cache_key_fields(n.annotation)] == [
        ("payload", width)
    ]
    launch = intj.make_launcher(kernel, annotations=annotations, no_gpu=True)
    key, nparams = launch.__self__.spec_key(0, 128)
    assert nparams == 0
    assert int.from_bytes(key[:width], "little") == (8 if mode is ASSUME else 128)


def test_spec_default_never_fixes_every_open_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, f, BLOCK: tl.constexpr")
    x, n, f, block = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {"n": Param(param_spec={DIV16: RUNTIME}), "f": Param(type=tl.float32)},
            Spec.NEVER,
        )
    )
    assert _modes(x) == (NEVER, NEVER, NEVER)
    assert _modes(n) == (NEVER, RUNTIME, NEVER)
    assert _modes(f) == (NEVER, NEVER, NEVER)  # no fact applies, and no error
    assert _modes(block) == (NEVER, NEVER, NEVER)  # no fact applies to a constexpr


def test_spec_default_never_keys_no_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    never = intj.make_launcher(kernel, spec_default=NEVER, no_gpu=True)
    assert len({never.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 1
    default = intj.make_launcher(kernel, no_gpu=True)
    assert len({default.__self__.spec_key(0, value) for value in (1, 16, 17)}) == 3


def test_spec_default_must_be_runtime_or_never(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(ValueError, match="spec_default=ASSUME"):
        _check(kernel, spec_default=ASSUME)
    with pytest.raises(TypeError, match="spec_default must be RUNTIME or NEVER"):
        _check(kernel, spec_default=cast(Any, "never"))


@pytest.mark.parametrize(
    "decorator,spec",
    [
        ("do_not_specialize=['x']", {ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
        ("do_not_specialize=['x']", {DIV16: NEVER}),
        ("do_not_specialize_on_alignment=['x']", {DIV16: NEVER}),
    ],
)
def test_a_never_entry_agrees_with_do_not_specialize(tmp_path, decorator, spec):
    kernel = kernel_with_params(tmp_path, "x", f"@triton.jit({decorator})")
    assert resolve_annotations(
        kernel, {"x": Param(param_spec=spec)}
    ) == resolve_annotations(kernel, None)


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize(
    "decorator,fact",
    [
        ("do_not_specialize=['x']", ONE),
        ("do_not_specialize=['x']", DIV16),
        ("do_not_specialize=['x']", RANGE32),
        ("do_not_specialize=['x']", PTR_RANGE),
        ("do_not_specialize_on_alignment=['x']", DIV16),
    ],
)
def test_do_not_specialize_refuses_a_runtime_or_assume_entry(
    tmp_path, decorator, fact, behavior
):
    kernel = kernel_with_params(tmp_path, "x", f"@triton.jit({decorator})")
    flag = decorator.split("=")[0]
    with pytest.raises(ValueError, match=rf"{flag} fixes {fact.name} at NEVER"):
        _check(kernel, annotations={"x": Param(param_spec={fact: behavior})})


def test_do_not_specialize_on_alignment_leaves_one_and_range32_open(tmp_path):
    kernel = kernel_with_params(
        tmp_path, "x", "@triton.jit(do_not_specialize_on_alignment=['x'])"
    )
    (x,) = resolve_annotations(
        kernel, {"x": Param(param_spec={ONE: ASSUME, RANGE32: NEVER})}
    )
    assert _modes(x.annotation) == (ASSUME, NEVER, NEVER)


@pytest.mark.parametrize("names", ["[1]", "['n']"], ids=["index", "name"])
def test_do_not_specialize_by_index_refuses_as_by_name(tmp_path, names):
    """Triton takes `do_not_specialize` by position too; intj reads its resolved flag."""
    kernel = kernel_with_params(
        tmp_path, "x, n", f"@triton.jit(do_not_specialize={names})"
    )
    with pytest.raises(
        ValueError,
        match=r"parameter 'n': do_not_specialize fixes DIV16 at NEVER; RUNTIME is refused",
    ):
        _check(kernel, annotations={"n": Param(param_spec={DIV16: RUNTIME})})
    x, n = resolve_annotations(kernel, None)
    assert _modes(x.annotation) == (RUNTIME, RUNTIME, RUNTIME)
    assert _modes(n.annotation) == (NEVER, NEVER, NEVER)


@pytest.mark.parametrize(
    "params",
    ["x: tl.int64", "x: int", "x: 'tl.int64'", "x: tl.pointer_type(tl.float32)"],
)
def test_arg_type_on_a_triton_typed_parameter_is_refused(tmp_path, params):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"'x' has the Triton type \S+; Param\(type="):
        _check(kernel, annotations={"x": Param(type=tl.int64)})


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize("params", ["x: tl.int64", "x: int", "x: tl.uint8"])
def test_triton_typed_integer_refuses_one_other_than_never(tmp_path, params, behavior):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"Triton type \w+ fixes ONE at NEVER"):
        _check(kernel, annotations={"x": Param(param_spec={ONE: behavior})})
    (x,) = resolve_annotations(
        kernel, {"x": Param(param_spec={ONE: NEVER, DIV16: ASSUME})}
    )
    assert _modes(x.annotation) == (NEVER, ASSUME, NEVER)
    assert x.annotation.triton_typed


@pytest.mark.parametrize(
    "params,arg",
    [
        ("x", Param(type=tl.float32, param_spec={DIV16: NEVER})),
        ("x", Param(type=tl.int32, param_spec={RANGE32: NEVER})),
        ("x", Param(type=intj.INT_TYPES, param_spec={RANGE32: ASSUME})),
        ("x", Param(type=tl.pointer_type(tl.float32), param_spec={ONE: NEVER})),
        ("x", Param(type=None, param_spec={ONE: ASSUME})),
        ("x", Param(type=tl.int1, param_spec={DIV16: RUNTIME})),
        ("x: float", Param(param_spec={DIV16: NEVER})),
        ("x: bool", Param(param_spec={ONE: NEVER})),
        ("x: tl.pointer_type(tl.float32)", Param(param_spec={ONE: NEVER})),
        ("x", Param(value=1.5, param_spec={DIV16: NEVER})),
    ],
)
def test_a_fact_listed_for_a_type_it_does_not_apply_to_is_refused(
    tmp_path, params, arg
):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"'x': \w+ does not apply"):
        _check(kernel, annotations={"x": arg})


def test_an_untyped_or_mixed_parameter_may_list_any_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    every = {ONE: NEVER, DIV16: ASSUME, RANGE32: NEVER}
    mixed = (tl.int32, tl.pointer_type(tl.float32))
    x, y = resolve_annotations(
        kernel, {"x": Param(param_spec=every), "y": Param(type=mixed, param_spec=every)}
    )
    assert _modes(x.annotation) == _modes(y.annotation) == (NEVER, ASSUME, NEVER)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_tensor_hints_are_ignored(tmp_path, future):
    """`torch.Tensor`, `tl.tensor`, their `| None` forms and quoted typing forms
    mean nothing, as in Triton."""
    forms = (
        "torch.Tensor",
        "tl.tensor",
        "torch.Tensor | None",
        "None | tl.tensor",
        "'Optional[torch.Tensor]'",
        "'typing.Union[torch.Tensor, None]'",
    )
    params = ", ".join(f"p{i}: {form}" for i, form in enumerate(forms))
    kernel = kernel_from_source(
        tmp_path,
        future + "import typing\nfrom typing import Optional, Union\n"
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel({params}, z):\n    pass\n",
    )
    *hinted, z = (p.annotation for p in resolve_annotations(kernel, None))
    assert hinted == [z] * len(forms)
    p0 = resolve_annotations(kernel, {"p0": Param(type=intj.INT_TYPES)})[0]
    assert p0.annotation.types == ("i32", "i64", "u64")
    # a call passes what Triton takes there: here ints, and None
    launch = intj.make_launcher(kernel, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, *([7] * len(forms)), None)
    assert nparams == len(forms)


_HINT_IMPORTS = (
    "import typing\nfrom typing import Optional\nfrom typing import Optional as Opt\n"
    "import torch\nimport triton\nimport triton.language as tl\n"
    "from torch import Tensor\n\n"
)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint",
    [
        "torch.Tensor | None",
        "None | tl.tensor",
        "'Optional[torch.Tensor]'",
        "'typing.Union[None, tl.tensor]'",
        '"torch.Tensor"',
        '"unrecognized_hint"',
        "None",
    ],
    ids=[
        "bar-none",
        "none-bar",
        "quoted-optional",
        "quoted-union",
        "quoted-tensor",
        "unrecognized-text",
        "none",
    ],
)
def test_untyped_triton_annotations_launch_as_unhinted(tmp_path, future, hint):
    """Compare host launches and key bytes for annotations Triton leaves untyped.

    A quoted typing form is text Triton's walk never reads. A fresh check(),
    the first host call and every key match the unhinted kernel's, for
    scalars, None and a tensor.
    """
    import torch

    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    hinted = kernel_from_source(
        tmp_path / "hinted",
        future + _HINT_IMPORTS + f"@triton.jit\ndef kernel(x: {hint}, n):\n    pass\n",
    )
    plain = kernel_from_source(
        tmp_path / "plain",
        "import triton\n\n@triton.jit\ndef kernel(x, n):\n    pass\n",
    )
    _check(hinted)
    launch = intj.make_launcher(hinted, no_gpu=True)
    unhinted = intj.make_launcher(plain, no_gpu=True)
    for args in ((torch.empty(4), 3), (None, 16), (7, 1)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(
            0, *args
        )


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize("hint", ["typing.Optional[tl.tensor]", "Opt[torch.Tensor]"])
def test_triton_annotation_errors_refuse_retries(tmp_path, future, hint):
    """A failed dependency walk leaves the kernel unusable at the next check."""
    kernel = kernel_from_source(
        tmp_path,
        future + _HINT_IMPORTS + "G = 3\n\n@triton.jit\n"
        f"def kernel(x: {hint}, n):\n    tl.store(x, n + G)\n",
    )
    with pytest.raises(
        RuntimeError, match=r"Unsupported function referenced: typing\.Optional"
    ):
        _check(kernel)
    with pytest.raises(
        RuntimeError,
        match=r"Unsupported function referenced: typing\.Optional|dependency walk did not complete",
    ):
        _check(kernel)


@pytest.mark.parametrize("where", ["parameter", "return"])
def test_a_helper_s_typing_hint_is_refused_at_check(tmp_path, where):
    """A dependency walk through a helper reports Triton's annotation error."""
    signature = (
        "(v: Optional[tl.tensor])"
        if where == "parameter"
        else "(v) -> typing.Optional[tl.tensor]"
    )
    kernel = kernel_from_source(
        tmp_path,
        _HINT_IMPORTS + f"@triton.jit\ndef helper{signature}:\n    return v + 1\n\n"
        "@triton.jit\ndef kernel(x, o):\n    tl.store(o, helper(tl.load(x)))\n",
    )
    with pytest.raises(
        RuntimeError, match=r"Unsupported function referenced: typing\.Optional"
    ):
        _check(kernel)
    with pytest.raises(
        RuntimeError,
        match=r"Unsupported function referenced: typing\.Optional|dependency walk did not complete",
    ):
        _check(kernel)


def test_a_hint_written_through_a_global_name_is_a_global(tmp_path):
    """Triton's walk records `Tensor`, and its code generator cannot read it."""
    kernel = kernel_from_source(
        tmp_path, _HINT_IMPORTS + "@triton.jit\ndef kernel(x: Tensor, n):\n    pass\n"
    )
    with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['Tensor'\]"):
        _check(kernel)


def test_second_launcher_rejects_a_changed_global(tmp_path, monkeypatch):
    kernel = kernel_from_source(
        tmp_path,
        _HINT_IMPORTS + "G = tl.constexpr(7)\n\n"
        "@triton.jit\ndef kernel(out):\n    tl.store(out, G)\n",
    )
    first = intj.make_launcher(kernel, no_gpu=True, assume_constant_globals=True)
    first.__self__.build()
    monkeypatch.setitem(kernel.fn.__globals__, "G", tl.constexpr(9))
    second = intj.make_launcher(kernel, no_gpu=True, assume_constant_globals=True)

    for check in (second.__self__.check, second.__self__.build):
        with pytest.raises(RuntimeError, match=r"Global variable G has changed"):
            check()


_HELPER = (
    "G = 3\n\n@triton.jit\ndef helper(v{hint}):\n    return v + {value}\n\n"
    "@triton.jit\ndef kernel(x{root}, o):\n    tl.store(o, helper(tl.load(x)))\n"
)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint", [": tl.tensor | None", ""], ids=["hinted-helper", "plain-helper"]
)
def test_a_helper_reading_a_global_is_refused_every_time(tmp_path, future, hint):
    """A recorded global in a callee requires the constant globals promise."""
    root = ": torch.Tensor | None"
    kernel = kernel_from_source(
        tmp_path,
        future + _HINT_IMPORTS + _HELPER.format(hint=hint, value="G", root=root),
    )
    helper = kernel.fn.__globals__["helper"]
    helper.cache_key  # Triton 3.7 merges the callee's snapshot before hashing it.
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 7, 8)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_a_hinted_helper_launches_as_the_unhinted_one(tmp_path, future):
    """A hinted helper with no global: a check, a first call and keys as unhinted."""
    import torch

    (tmp_path / "hinted").mkdir()
    (tmp_path / "plain").mkdir()
    hinted = kernel_from_source(
        tmp_path / "hinted",
        future
        + _HINT_IMPORTS
        + _HELPER.format(
            hint=": tl.tensor | None", value="1", root=": 'Opt[torch.Tensor]'"
        ),
    )
    plain = kernel_from_source(
        tmp_path / "plain",
        "import triton\nimport triton.language as tl\n\n"
        + _HELPER.format(hint="", value="1", root=""),
    )
    _check(hinted)
    launch = intj.make_launcher(hinted, no_gpu=True)
    unhinted = intj.make_launcher(plain, no_gpu=True)
    for args in ((torch.empty(4), torch.empty(4)), (7, 16)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(
            0, *args
        )


_CLOSURE = """
import triton
import triton.language as tl

G = 3

@triton.jit
def helper(v):
    return v


def make():
    @triton.jit
    def helper(v):
        return v + G

    @triton.jit
    def kernel(x, o):
        tl.store(o, helper(tl.load(x)))

    return kernel


kernel = make()
"""

_QUALIFIED_READER = """
import types
import triton
import triton.language as tl

G = 3

@triton.jit
def _helper(v):
    return v + G

cfg = types.ModuleType("cfg")
cfg.helper = _helper

@triton.jit
def kernel(x, o):
    tl.store(o, cfg.helper(tl.load(x)))
"""


@pytest.mark.parametrize(
    "source",
    [
        _CLOSURE,
        _QUALIFIED_READER,
        _HINT_IMPORTS
        + "import types\ncfg = types.ModuleType('cfg')\ncfg.G = tl.constexpr(7)\n\n"
        "@triton.jit\ndef helper(v: tl.tensor | None):\n    return v + cfg.G\n\n"
        "@triton.jit\ndef kernel(x, o):\n    tl.store(o, helper(tl.load(x)))\n",
    ],
    ids=["closure-shadows-global", "module-member", "module-attribute"],
)
def test_check_uses_tritons_global_discovery(tmp_path, source):
    kernel = kernel_from_source(tmp_path, source)
    kernel.cache_key  # Populates the snapshot this Triton version discovers.
    if kernel.used_global_vals:
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
    else:
        _check(kernel)


def test_a_keyword_only_hinted_parameter_is_refused_as_keyword_only(tmp_path):
    """The hint is ignored on every parameter kind; the kind is then refused."""
    kernel = kernel_from_source(
        tmp_path,
        _HINT_IMPORTS
        + "@triton.jit\ndef kernel(x, *, y: torch.Tensor | None = None):\n    pass\n",
    )
    with pytest.raises(
        UnsupportedKernel, match="only positional parameters are supported"
    ):
        _check(kernel)


def test_annotations_name_parameters_and_hold_args(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n")
    with pytest.raises(
        ValueError, match=r"unknown annotations parameter\(s\) \['nn'\]"
    ):
        _check(kernel, annotations={"nn": Param()})
    for value in (tl.int32, None, tl.constexpr):
        with pytest.raises(TypeError, match=r"annotations\['x'\] must be a Param"):
            _check(kernel, annotations={"x": cast(Any, value)})


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("extra_annotation", {}),
        ("bind_args", {}),
        ("kernel_cache", None),
        ("torch_access_mode", None),
        ("bind_device", 0),
    ],
)
def test_removed_make_launcher_keywords_are_refused(tmp_path, keyword, value):
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(
        TypeError, match=rf"unexpected keyword argument\(s\) \['{keyword}'\]"
    ):
        intj.make_launcher(kernel, **cast(Any, {keyword: value}))


def test_verify_annotation_checks_an_assumed_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    launch = intj.make_launcher(
        kernel,
        annotations={"x": Param(type=tl.int32, param_spec={DIV16: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    launch.__self__.spec_key(0, 32)
    with pytest.raises(ValueError, match="'x' violates aligned_16"):
        launch.__self__.spec_key(0, 17)


def test_none_and_unset_remain_distinct(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    params = resolve_annotations(kernel, {"x": Param(type=None), "y": Param()})
    assert params[0].annotation.types == (None,)
    assert params[1].annotation.types is None


def test_triton_annotations_and_decorator_modes(tmp_path):
    kernel = kernel_with_params(
        tmp_path,
        "x: tl.int32, y: tl.constexpr, z",
        "@triton.jit(do_not_specialize=['x'], do_not_specialize_on_alignment=['z'])",
    )
    x, y, z = (param.annotation for param in resolve_annotations(kernel, None))
    assert (x.kind, x.types) == ("argument", ("i32",))
    assert _modes(x) == (NEVER, NEVER, NEVER)
    assert (y.kind, y.types) == ("constexpr", None)
    assert (z.types, *_modes(z)) == (None, RUNTIME, NEVER, RUNTIME)


@pytest.mark.gpu
def test_do_not_specialize_pointer_keeps_large_offset():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU required for pointer-offset regression")
    base = torch.empty(1, dtype=torch.uint8, device="cuda")
    out = torch.empty((), dtype=torch.int64, device="cuda")

    large_pointer_offset[(1,)](base, out, 2, 2)
    assert out.item() == 2**31

    out.zero_()
    launcher = intj.make_launcher(large_pointer_offset)
    launcher(
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        (1,),
        base,
        out,
        2,
        2,
    )
    assert out.item() == 2**31


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_make_launcher_accepts_legacy_constexpr_annotations(tmp_path, future):
    kernel = kernel_from_source(
        tmp_path,
        future + "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef kernel(x, BLOCK: tl.constexpr):\n    pass\n",
    )
    assert kernel.params[1].is_constexpr
    params = resolve_annotations(kernel, None)
    assert params[0].annotation.kind == "argument"
    assert params[1].annotation.kind == "constexpr"
    assert params[1].annotation.types is None
    assert callable(intj.make_launcher(kernel))


def test_assumptions_and_types_sort(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    types = [tl.pointer_type(tl.float32), None, tl.pointer_type(tl.int32)]
    annotation = resolve_annotations(
        kernel, {"x": Param(type=types, param_spec={RANGE32: ASSUME, DIV16: ASSUME})}
    )[0].annotation
    assert annotation.types == (None, "*fp32", "*i32")
    assert _modes(annotation) == (NEVER, ASSUME, ASSUME)  # no type holds ONE


def test_equivalent_inputs_have_one_canonical_form(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    one = resolve_annotations(
        kernel,
        {
            "x": Param(
                type=[
                    tl.pointer_type(tl.float64),
                    tl.pointer_type(tl.int32),
                    tl.pointer_type(tl.float64),
                ],
                param_spec={DIV16: ASSUME, RANGE32: ASSUME},
            )
        },
    )
    two = resolve_annotations(
        kernel,
        {
            "x": Param(
                type=[tl.pointer_type(tl.int32), tl.pointer_type(tl.float64)],
                param_spec={RANGE32: ASSUME, DIV16: ASSUME},
            )
        },
    )
    assert one == two
    assert hash(one) == hash(two)
    blob = json.dumps(dataclasses.asdict(one[0].annotation), sort_keys=True)
    assert '"aligned_16": "assume"' in blob and '"equal_to_one": "never"' in blob


def test_canonical_baked_values_preserve_python_kind_and_bits(tmp_path):
    from intj.annotation import canonical_value

    assert canonical_value(None) == ("none",)
    assert canonical_value(False) == ("bool", False)
    assert canonical_value(0) == ("int", "0")
    assert canonical_value(-0.0) == ("float64", "8000000000000000")
    assert canonical_value(0.0) == ("float64", "0000000000000000")
    kernel = kernel_with_params(tmp_path, "x: tl.constexpr")
    no_value = resolve_annotations(kernel, None)[0].annotation
    baked_none = resolve_annotations(kernel, {"x": Param(value=None)})[0]
    assert no_value.baked_value == ()
    assert baked_none.annotation.baked_value == ("none",)
    assert baked_none.baked is None


@pytest.mark.parametrize(
    "params,arg,match",
    [
        ("x", Param(type=tl.float16), "unsupported"),
        ("x: tl.constexpr", Param(type=tl.float32), "unsupported"),
        ("x", Param(type=None, param_spec={ONE: ASSUME}), "ONE does not apply"),
        (
            "x",
            Param(type=tl.int32, param_spec={ONE: ASSUME, DIV16: ASSUME}),
            "impossible i32",
        ),
        ("x", Param(value=object()), "baked values"),
        ("x", Param(type=tl.pointer_type(tl.int32), value=0), "pointer"),
        (
            "x: tl.constexpr",
            Param(
                type=[tl.int32, tl.float64], param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}
            ),
            "power_of_two_or_zero",
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={PTR_RANGE: RUNTIME}),
            "PTR_RANGE does not apply",
        ),
        (
            "x",
            Param(param_spec={RANGE32: RUNTIME, PTR_RANGE: ASSUME}),
            "choose either RANGE32 or PTR_RANGE",
        ),
        (
            "x",
            Param(value=16, param_spec={PTR_RANGE: RUNTIME}),
            "PTR_RANGE does not apply",
        ),
        pytest.param(
            "x",
            Param(value=16, param_spec={ONE: ASSUME, PTR_RANGE: RUNTIME}),
            "PTR_RANGE does not apply",
            id="spec-before-baked-value",
        ),
        (
            "x: tl.constexpr",
            Param(param_spec={POWER_OF_TWO_OR_ZERO: RUNTIME}),
            "requires ASSUME or NEVER",
        ),
    ],
)
def test_annotations_reject_invalid_inputs(tmp_path, params, arg, match):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=match):
        resolve_annotations(kernel, {"x": arg})


def test_baked_values_resolve_exact_types_and_reject_bad_facts(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y: tl.constexpr")
    x, y = resolve_annotations(
        kernel,
        {
            "x": Param(
                type=[tl.int64, tl.int32],
                value=17,
                param_spec={ONE: NEVER, DIV16: NEVER},
            ),
            "y": Param(type=tl.int64, value=17),
        },
    )
    assert (x.annotation.types, x.annotation.baked_value) == (("i32",), ("int", "17"))
    assert (y.annotation.types, y.annotation.baked_value) == (("i64",), ("int", "17"))
    with pytest.raises(ValueError, match="violates aligned_16"):
        resolve_annotations(
            kernel, {"x": Param(type=tl.int32, value=17, param_spec={DIV16: ASSUME})}
        )


@pytest.mark.parametrize(
    "params,decorator,spec,value,expected",
    [
        # (types, equal_to_one, aligned_16), as Triton specializes the value
        ("x", "", {}, 0, (("i32",), NEVER, ASSUME)),
        ("x", "", {}, 1, (("i32",), ASSUME, NEVER)),
        ("x", "", {}, 3, (("i32",), NEVER, NEVER)),
        ("x", "", {}, 32, (("i32",), NEVER, ASSUME)),
        ("x", "", {}, -16, (("i32",), NEVER, ASSUME)),
        ("x", "", {}, -1, (("i32",), NEVER, NEVER)),
        ("x", "", {}, 2**32, (("i64",), NEVER, ASSUME)),
        ("x", "", {}, 2**32 + 1, (("i64",), NEVER, NEVER)),
        ("x", "", {}, -(2**63), (("i64",), NEVER, ASSUME)),
        ("x", "", {}, 2**63, (("u64",), NEVER, ASSUME)),
        ("x", "", {}, 2**64 - 1, (("u64",), NEVER, NEVER)),
        ("x", "", {}, True, (("u1",), NEVER, NEVER)),
        ("x", "", {}, 1.0, (("fp32",), NEVER, NEVER)),
        ("x", "", {}, None, ((None,), NEVER, NEVER)),
        # a Triton type annotation keeps 1 a runtime integer
        ("x: tl.int32", "", {}, 1, (("i32",), NEVER, NEVER)),
        ("x: tl.int32", "", {}, 0, (("i32",), NEVER, ASSUME)),
        ("x: tl.int64", "", {}, 2**40, (("i64",), NEVER, ASSUME)),
        ("x: tl.uint8", "", {}, 255, (("u8",), NEVER, NEVER)),
        ("x: tl.uint8", "", {}, 16, (("u8",), NEVER, ASSUME)),
        ("x: int", "", {}, 16, (("i32",), NEVER, ASSUME)),
        # so do the decorator flags, an empty spec included
        ("x", "do_not_specialize=['x']", {}, 1, (("i32",), NEVER, NEVER)),
        ("x", "do_not_specialize=['x']", {}, 0, (("i32",), NEVER, NEVER)),
        (
            "x",
            "do_not_specialize_on_alignment=['x']",
            {},
            1,
            (("i32",), ASSUME, NEVER),
        ),
        (
            "x",
            "do_not_specialize_on_alignment=['x']",
            {},
            0,
            (("i32",), NEVER, NEVER),
        ),
        # an explicit fact stays; the RUNTIME one left resolves
        ("x", "", {DIV16: ASSUME}, 0, (("i32",), NEVER, ASSUME)),
        ("x", "", {ONE: ASSUME}, 1, (("i32",), ASSUME, NEVER)),
        ("x", "", {ONE: NEVER, DIV16: NEVER}, 0, (("i32",), NEVER, NEVER)),
    ],
)
def test_baked_ints_resolve_runtime_facts_from_their_value(
    tmp_path, params, decorator, spec, value, expected
):
    kernel = kernel_with_params(tmp_path, params, f"@triton.jit({decorator})")
    annotation = resolve_annotations(
        kernel, {"x": Param(value=value, param_spec=spec)}
    )[0].annotation
    types, equal_to_one, aligned_16 = expected
    assert (annotation.types, annotation.equal_to_one, annotation.aligned_16) == (
        types,
        equal_to_one,
        aligned_16,
    )


@pytest.mark.parametrize("type_", [UNSET, (tl.float32, tl.int32)])
def test_baked_float_takes_what_triton_passes_as_fp32(tmp_path, type_):
    """Inferred, any float is an fp32, as Triton's launcher converts it."""
    kernel = kernel_with_params(tmp_path, "x")
    baked = Param(type=type_, value=1e39)
    assert resolve_annotations(kernel, {"x": baked})[0].annotation.types == ("fp32",)


def test_baked_float_beyond_a_declared_fp32_is_refused(tmp_path):
    """One declared type checks its range, as verify_annotation does a passed value."""
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(ValueError, match="does not fit type"):
        resolve_annotations(kernel, {"x": Param(type=tl.float32, value=1e39)})


@pytest.mark.parametrize(
    "spec,value,match",
    [
        ({DIV16: ASSUME}, 1, "violates aligned_16"),
        ({ONE: ASSUME}, 16, "violates equal_to_one"),
    ],
)
def test_baked_ints_refuse_facts_their_value_breaks(tmp_path, spec, value, match):
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(ValueError, match=match):
        resolve_annotations(kernel, {"x": Param(value=value, param_spec=spec)})


@pytest.mark.parametrize(
    "ty,fixed,assumed",
    [
        (tl.int32, {ONE: NEVER, DIV16: ASSUME}, {DIV16: ASSUME}),
        (
            tl.pointer_type(tl.float32),
            {DIV16: NEVER, RANGE32: ASSUME},
            {RANGE32: ASSUME},
        ),
    ],
)
def test_fixed_facts_add_no_key_bytes(tmp_path, ty, fixed, assumed):
    """With every fact the type holds fixed, nothing is keyed.

    Assuming the same fact alone measures the others, in one descriptor byte.
    """
    from intj.render.plan import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "x")

    def key_fields(spec):
        resolved = resolve_annotations(kernel, {"x": Param(type=ty, param_spec=spec)})
        return _cache_key_fields(resolved[0].annotation)

    assert key_fields(fixed) == ()
    assert [field.kind for field in key_fields(assumed)] == ["descriptor"]


def test_baked_constexpr_chooses_narrowest_matching_type(tmp_path):
    kernel = kernel_with_params(tmp_path, "x: tl.constexpr")
    resolved = resolve_annotations(
        kernel, {"x": Param(type=[tl.int64, tl.int32], value=17)}
    )[0]
    assert resolved.annotation.types == ("i32",)
    assert resolved.annotation.baked_value == ("int", "17")


def test_make_launcher_resolves_before_target_discovery(tmp_path, monkeypatch):
    kernel = kernel_with_params(tmp_path, "x")
    monkeypatch.setattr(
        "intj.backend.current_target", lambda: pytest.fail("target discovered")
    )
    with pytest.raises(ValueError, match="unsupported"):
        intj.make_launcher(
            kernel, annotations={"x": Param(type=tl.float16)}
        ).__self__.check()


@pytest.mark.parametrize(
    "widths,expected_offsets,device_offset,nwords",
    [
        ((8, 4, 2, 1), (0, 8, 12, 14), 15, 2),
        ((1, 8, 1, 4, 2), (14, 0, 15, 8, 12), 16, 3),
        ((2, 2, 1), (0, 2, 4), 5, 1),
        ((), (), 0, 1),
    ],
)
def test_layout_key_fields_are_grouped_by_descending_alignment(
    widths, expected_offsets, device_offset, nwords
):
    from intj.render.key import CacheKeyField
    from intj.render.plan import _layout_fields

    layout = _layout_fields(
        tuple(
            (index, CacheKeyField("payload", width))
            for index, width in enumerate(widths)
        )
    )
    assert tuple(field.offset for _, field in layout.fields) == expected_offsets
    assert layout.device_offset == device_offset
    assert layout.nwords == nwords


def test_layout_canonical_key_fields_cover_dynamic_and_fixed_parameters(tmp_path):
    from intj.render.plan import _launcher_params, _spec_key

    kernel = kernel_with_params(
        tmp_path,
        "raw: tl.constexpr, typed: tl.constexpr, power: tl.constexpr, "
        "nothing: tl.constexpr, fixed: tl.int32, changing: tl.int32, baked",
    )
    resolved = resolve_annotations(
        kernel,
        {
            "typed": Param(type=[tl.int16, tl.int32]),
            "power": Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
            "nothing": Param(type=None),
            "fixed": Param(param_spec={DIV16: NEVER}),
            "baked": Param(
                type=tl.int32, value=4, param_spec={ONE: NEVER, DIV16: NEVER}
            ),
        },
    )
    variable_args, _, baked_params = _launcher_params(resolved)
    spec_key = _spec_key(variable_args)
    fields = [
        tuple((f.kind, f.width, f.offset) for f in spec_key.fields_of(i))
        for i in range(len(resolved))
    ]
    assert fields == [
        (("payload", 8, 0), ("descriptor", 1, 12)),
        (("payload", 4, 8), ("descriptor", 1, 13)),
        (("payload", 1, 14),),
        (),
        (),
        (("descriptor", 1, 15),),
        (),
    ]
    assert (spec_key.device_offset, spec_key.nwords) == (16, 3)
    assert tuple(p.call_index for p in variable_args) == (0, 1, 2, 3, 4, 5)
    assert [p.index for p in baked_params] == [6]
    assert hash(variable_args) and hash(spec_key)
    assert json.dumps(dataclasses.asdict(variable_args[0]), sort_keys=True)
    assert json.dumps(dataclasses.asdict(spec_key), sort_keys=True)


class CompilerBackendStub:
    """A Triton compiler backend reduced to `parse_attr`."""

    @staticmethod
    def parse_attr(desc):
        attrs = []
        if "D" in desc:
            attrs.append(["tt.divisibility", 16])
        if "S" in desc:
            attrs.append(["tt.pointer_range", 32])
        return attrs


def test_compiler_input_applies_fixed_and_automatic_fields(monkeypatch, tmp_path):
    from intj.compiler import compiler_input

    kernel = kernel_with_params(tmp_path, "x, n, BLOCK: tl.constexpr")
    resolved = resolve_annotations(
        kernel,
        {
            "x": Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: ASSUME, RANGE32: ASSUME},
            ),
            "n": Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
            "BLOCK": Param(type=tl.int32),
        },
    )
    params, _, _ = _launcher_params(resolved)
    monkeypatch.setattr(
        "intj.compiler._triton_specialize",
        lambda *args, **kwargs: pytest.fail("fixed input was specialized"),
    )
    source = compiler_input(kernel, params, (object(), 7, 128), CompilerBackendStub())
    assert source.signature == (("x", "*fp32"), ("n", "i32"), ("BLOCK", "constexpr"))
    assert source.constants == (((2,), ("int", "128")),)
    assert source.attrs == (
        ((0,), (("tt.divisibility", 16), ("tt.pointer_range", 32))),
    )


def test_global_pointer_annotation_accepts_both_triton_address_space_abis():
    from intj.annotation import _type_name

    for address_space in (1, "global"):
        pointer_type = tl.pointer_type(tl.int32, address_space=cast(Any, address_space))
        assert _type_name(pointer_type, "argument") == "*i32"
    with pytest.raises(ValueError, match="unsupported pointer type"):
        _type_name(tl.pointer_type(tl.int32, address_space=0), "argument")


@pytest.mark.parametrize(
    "params,annotation,value,inferred,signature,constant,attrs",
    [
        ("x", Param(), 1, ("constexpr", 1), "constexpr", ("int", "1"), ()),
        (
            "x",
            Param(param_spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            1,
            ("i32", None),
            "i32",
            (),
            (),
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
            1,
            None,
            "i32",
            (),
            (),
        ),
        (
            "x",
            Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
            ),
            None,
            None,
            "*fp32",
            (),
            (),
        ),
        (
            "x",
            Param(
                type=tl.pointer_type(tl.float32),
                param_spec={DIV16: NEVER, RANGE32: NEVER},
            ),
            0,
            None,
            "*fp32",
            (),
            (),
        ),
        ("x", Param(type=tl.float64), 1.25, None, "fp64", (), ()),
        (
            "x",
            Param(type=(tl.int32, tl.int64), param_spec={ONE: NEVER, DIV16: NEVER}),
            2**31,
            ("i64", None),
            "i64",
            (),
            (),
        ),
        (
            "x",
            Param(type=(tl.int32, tl.int64)),
            1,
            ("constexpr", 1),
            "constexpr",
            ("int", "1"),
            (),
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={ONE: ASSUME}),
            7,
            None,
            "constexpr",
            ("int", "1"),
            (),
        ),
        (
            "x",
            Param(type=tl.int32, param_spec={DIV16: ASSUME}),
            16,
            ("i32", "D"),
            "i32",
            (),
            (("tt.divisibility", 16),),
        ),
        (
            "x",
            Param(type=tl.int32),
            16,
            ("i32", "D"),
            "i32",
            (),
            (("tt.divisibility", 16),),
        ),
        ("x", Param(type=None), None, None, "constexpr", ("none",), ()),
        (
            "x: tl.constexpr",
            Param(type=tl.int8),
            -128,
            None,
            "constexpr",
            ("int", "-128"),
            (),
        ),
        (
            "x: tl.constexpr",
            Param(type=tl.int64, param_spec={POWER_OF_TWO_OR_ZERO: ASSUME}),
            -(2**32),
            None,
            "constexpr",
            ("int", "-4294967296"),
            (),
        ),
        (
            "x: tl.constexpr",
            Param(),
            -0.0,
            None,
            "constexpr",
            ("float64", "8000000000000000"),
            (),
        ),
    ],
)
def test_compiler_input_canonical_overrides(
    monkeypatch,
    tmp_path,
    params,
    annotation,
    value,
    inferred,
    signature,
    constant,
    attrs,
):
    from intj.compiler import compiler_input

    kernel = kernel_with_params(tmp_path, params)
    params_, _, _ = _launcher_params(resolve_annotations(kernel, {"x": annotation}))

    def specialize(value, **kwargs):
        assert inferred is not None, "fixed input was specialized"
        return inferred

    monkeypatch.setattr("intj.compiler._triton_specialize", specialize)
    source = compiler_input(kernel, params_, (value,), CompilerBackendStub())
    assert source.signature == (("x", signature),)
    assert source.constants == ((((0,), constant),) if constant else ())
    assert source.attrs == ((((0,), attrs),) if attrs else ())
    if annotation != Param(type=tl.int32, param_spec={ONE: ASSUME}) and constant:
        assert source.ast_source(kernel).constants[(0,)] is value


def test_compiler_input_baked_values_follow_declaration_order(monkeypatch, tmp_path):
    from intj.compiler import compiler_input

    kernel = kernel_with_params(tmp_path, "a, b: tl.constexpr, c, d: tl.constexpr")
    original = float("-0.0")
    resolved = resolve_annotations(
        kernel,
        {
            "a": Param(type=tl.int32, param_spec={ONE: NEVER, DIV16: NEVER}),
            "b": Param(value=original),
            "c": Param(type=tl.float64, value=2.5),
            "d": Param(type=tl.int16),
        },
    )
    variable_args, _, baked_params = _launcher_params(resolved)
    monkeypatch.setattr(
        "intj.compiler._triton_specialize",
        lambda *args, **kwargs: pytest.fail("fixed input was specialized"),
    )
    source = compiler_input(
        kernel,
        variable_args,
        (3, 1024),
        CompilerBackendStub(),
        baked_params=baked_params,
    )
    assert source.signature == (
        ("a", "i32"),
        ("b", "constexpr"),
        ("c", "fp64"),
        ("d", "constexpr"),
    )
    assert source.constants == (
        ((1,), ("float64", "8000000000000000")),
        ((3,), ("int", "1024")),
    )
    assert source.ast_source(kernel).constants[(1,)] is original


def test_compiler_input_compares_tagged_constants_not_python_equality(tmp_path):
    from intj.compiler import compiler_input

    kernel = kernel_with_params(tmp_path, "x: tl.constexpr")
    params, _, _ = _launcher_params(resolve_annotations(kernel, None))
    values = (None, False, 0, 0.0, -0.0, float("nan"), float("nan"))
    sources = [
        compiler_input(kernel, params, (value,), CompilerBackendStub())
        for value in values
    ]
    assert len(set(sources)) == 6
    assert sources[-1] == sources[-2]
    assert sources[-1].ast_source(kernel).constants[(0,)] is values[-1]
    assert "values=" not in repr(sources[-1])
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(sources[0], "signature", ())
