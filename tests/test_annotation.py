# pyright: standard

import collections
import dataclasses
import importlib.util
import json
from collections.abc import Mapping
from typing import Any, cast

import pytest
import triton
import triton.language as tl

import intj
from intj import ASSUME, DIV16, NEVER, ONE, RANGE32, RUNTIME, Arg
from intj.annotation import UNSET, Fact, Spec, resolve_annotations
from intj.errors import UnsupportedKernel
from intj.specialization import call_layout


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
    for name in ("Arg", "RUNTIME", "ASSUME", "NEVER", "ONE", "DIV16", "RANGE32"):
        assert name in intj.__all__
    for name in (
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
    assert (ONE, DIV16, RANGE32) == tuple(Fact)
    assert intj.INT_TYPES == (tl.int32, tl.int64, tl.uint64)
    assert intj.FLOAT_TYPES == (tl.float32,)
    assert "UNSET" not in intj.__all__
    assert Arg().type is UNSET and Arg(type=None).type is None


def test_arg_is_an_immutable_keyword_only_value():
    arg = Arg(type=[tl.int64, tl.int32], spec={DIV16: ASSUME, ONE: NEVER})
    same = Arg(type=(tl.int64, tl.int32), spec={ONE: NEVER, DIV16: ASSUME})
    assert arg.type == (tl.int64, tl.int32)
    assert arg.spec == ((ONE, NEVER), (DIV16, ASSUME))
    assert arg == same and hash(arg) == hash(same)
    assert dataclasses.replace(arg, ptr_range=True).spec == arg.spec
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(arg, "value", 1)
    with pytest.raises(TypeError):
        Arg(tl.int32)  # pyright: ignore[reportCallIssue]  # keyword-only


@pytest.mark.parametrize(
    "build,error,match",
    [
        (lambda: Arg(type=[]), ValueError, "type sequence must not be empty"),
        (lambda: Arg(value=[1]), TypeError, "unhashable"),
        (lambda: Arg(ptr_range=cast(Any, 1)), TypeError, "ptr_range must be bool"),
        (
            lambda: Arg(power_of_two_or_zero=cast(Any, 1)),
            TypeError,
            "power_of_two_or_zero must be bool",
        ),
        (lambda: Arg(spec=cast(Any, [DIV16])), TypeError, "spec must map"),
        (lambda: Arg(spec=cast(Any, None)), TypeError, "spec must map"),
    ],
    ids=["empty-type", "unhashable", "ptr-range", "power", "list", "none"],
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
    with pytest.raises(TypeError, match="spec must map ONE, DIV16 or RANGE32"):
        Arg(spec=cast(Any, spec))


@pytest.mark.parametrize(
    "params,arg,field",
    [
        ("x: tl.constexpr", Arg(spec={DIV16: NEVER}), "spec"),
        ("x: tl.constexpr", Arg(ptr_range=True), "ptr_range"),
        ("x", Arg(power_of_two_or_zero=True), "power_of_two_or_zero"),
    ],
)
def test_a_field_for_the_other_kind_is_refused(tmp_path, params, arg, field):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=rf"'x' is a .*; Arg\({field}="):
        _check(kernel, annotations={"x": arg})


def test_arg_type_declares_a_runtime_type_or_allowlist(tmp_path):
    kernel = kernel_with_params(tmp_path, "p, n, f, z, B: tl.constexpr")
    p, n, f, z, b = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {
                "p": Arg(type=tl.pointer_type(tl.float16)),
                "n": Arg(type=intj.INT_TYPES),
                "f": Arg(type=intj.FLOAT_TYPES),
                "z": Arg(type=None),
                "B": Arg(type=[tl.int32, tl.int16]),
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
                "i": Arg(type=intj.INT_TYPES),
                "p": Arg(type=tl.pointer_type(tl.float16)),
                "f": Arg(type=tl.float32),
                "z": Arg(type=None),
                "m": Arg(type=(tl.int32, tl.pointer_type(tl.float32))),
                "pn": Arg(type=(tl.pointer_type(tl.float32), None)),
                "b": Arg(value=16),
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
            kernel, {"x": Arg(spec={DIV16: ASSUME}), "n": Arg(spec={ONE: NEVER})}
        )
    )
    assert _modes(x) == (RUNTIME, ASSUME, RUNTIME)
    assert x.facts == (("aligned_16", 16),)
    assert _modes(n) == (NEVER, RUNTIME, RUNTIME)
    assert n.facts == ()


def test_explicit_runtime_entries_are_the_default(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    every = {ONE: RUNTIME, DIV16: RUNTIME, RANGE32: RUNTIME}
    assert resolve_annotations(kernel, {"x": Arg(spec=every)}) == resolve_annotations(
        kernel, None
    )


def test_arg_value_bakes_runtime_and_constexpr_parameters(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, BLOCK: tl.constexpr")
    resolved = resolve_annotations(
        kernel, {"n": Arg(value=16), "BLOCK": Arg(value=128)}
    )
    _, n, block = resolved
    assert (n.baked, n.annotation.types) == (16, ("i32",))
    assert n.annotation.baked_value == ("int", "16")
    # resolved from the value, as Triton specializes a passed 16; an i32
    # holds no RANGE32
    assert _modes(n.annotation) == (NEVER, ASSUME, NEVER)
    assert (block.baked, block.annotation.baked_value) == (128, ("int", "128"))
    assert [p.call_index for p in call_layout(resolved)] == [0, None, None]


def test_ptr_range_is_off_unless_annotated(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    x, y = (
        r.annotation.ptr_range
        for r in resolve_annotations(kernel, {"x": Arg(ptr_range=True)})
    )
    assert (x, y) == (True, False)
    # Triton's do_not_specialize leaves no pointer range to measure
    kernel = kernel_with_params(tmp_path, "x", "@triton.jit(do_not_specialize=['x'])")
    with pytest.raises(ValueError, match="dead ptr_range"):
        resolve_annotations(kernel, {"x": Arg(ptr_range=True)})


def test_power_of_two_or_zero_keys_a_constexpr_integer_in_one_byte(tmp_path):
    from intj.specialization import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "N: tl.constexpr")
    (n,) = resolve_annotations(
        kernel, {"N": Arg(type=tl.int64, power_of_two_or_zero=True)}
    )
    assert n.annotation.power_of_two_or_zero
    assert [(f.kind, f.width) for f in _cache_key_fields(n.annotation)] == [
        ("payload", 1)
    ]


def test_spec_default_never_fixes_every_open_fact(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n, f, BLOCK: tl.constexpr")
    x, n, f, block = (
        r.annotation
        for r in resolve_annotations(
            kernel,
            {"n": Arg(spec={DIV16: RUNTIME}), "f": Arg(type=tl.float32)},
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
    assert resolve_annotations(kernel, {"x": Arg(spec=spec)}) == resolve_annotations(
        kernel, None
    )


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize(
    "decorator,fact",
    [
        ("do_not_specialize=['x']", ONE),
        ("do_not_specialize=['x']", DIV16),
        ("do_not_specialize=['x']", RANGE32),
        ("do_not_specialize_on_alignment=['x']", DIV16),
    ],
)
def test_do_not_specialize_refuses_a_runtime_or_assume_entry(
    tmp_path, decorator, fact, behavior
):
    kernel = kernel_with_params(tmp_path, "x", f"@triton.jit({decorator})")
    flag = decorator.split("=")[0]
    with pytest.raises(ValueError, match=rf"{flag} fixes {fact.name} at NEVER"):
        _check(kernel, annotations={"x": Arg(spec={fact: behavior})})


def test_do_not_specialize_on_alignment_leaves_one_and_range32_open(tmp_path):
    kernel = kernel_with_params(
        tmp_path, "x", "@triton.jit(do_not_specialize_on_alignment=['x'])"
    )
    (x,) = resolve_annotations(kernel, {"x": Arg(spec={ONE: ASSUME, RANGE32: NEVER})})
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
        _check(kernel, annotations={"n": Arg(spec={DIV16: RUNTIME})})
    x, n = resolve_annotations(kernel, None)
    assert _modes(x.annotation) == (RUNTIME, RUNTIME, RUNTIME)
    assert _modes(n.annotation) == (NEVER, NEVER, NEVER)


@pytest.mark.parametrize(
    "params",
    ["x: tl.int64", "x: int", "x: 'tl.int64'", "x: tl.pointer_type(tl.float32)"],
)
def test_arg_type_on_a_triton_typed_parameter_is_refused(tmp_path, params):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"'x' has the Triton type \S+; Arg\(type="):
        _check(kernel, annotations={"x": Arg(type=tl.int64)})


@pytest.mark.parametrize("behavior", [RUNTIME, ASSUME])
@pytest.mark.parametrize("params", ["x: tl.int64", "x: int", "x: tl.uint8"])
def test_triton_typed_integer_refuses_one_other_than_never(tmp_path, params, behavior):
    kernel = kernel_with_params(tmp_path, params)
    with pytest.raises(ValueError, match=r"Triton type \w+ fixes ONE at NEVER"):
        _check(kernel, annotations={"x": Arg(spec={ONE: behavior})})
    (x,) = resolve_annotations(kernel, {"x": Arg(spec={ONE: NEVER, DIV16: ASSUME})})
    assert _modes(x.annotation) == (NEVER, ASSUME, NEVER)
    assert x.annotation.triton_typed


@pytest.mark.parametrize(
    "params,arg",
    [
        ("x", Arg(type=tl.float32, spec={DIV16: NEVER})),
        ("x", Arg(type=tl.int32, spec={RANGE32: NEVER})),
        ("x", Arg(type=intj.INT_TYPES, spec={RANGE32: ASSUME})),
        ("x", Arg(type=tl.pointer_type(tl.float32), spec={ONE: NEVER})),
        ("x", Arg(type=None, spec={ONE: ASSUME})),
        ("x", Arg(type=tl.int1, spec={DIV16: RUNTIME})),
        ("x: float", Arg(spec={DIV16: NEVER})),
        ("x: bool", Arg(spec={ONE: NEVER})),
        ("x: tl.pointer_type(tl.float32)", Arg(spec={ONE: NEVER})),
        ("x", Arg(value=1.5, spec={DIV16: NEVER})),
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
        kernel, {"x": Arg(spec=every), "y": Arg(type=mixed, spec=every)}
    )
    assert _modes(x.annotation) == _modes(y.annotation) == (NEVER, ASSUME, NEVER)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize("hint", ["intj.Arg(type=tl.int32)", "None"])
def test_an_intj_annotation_in_the_kernel_signature_is_refused(tmp_path, future, hint):
    kernel = kernel_from_source(
        tmp_path,
        future + "import intj\nimport triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "imports,hint",
    [
        ("import intj\n", "intj.Arg(value='constexpr')"),
        ("from intj import Arg as A\n", "A(type=tl.int32)"),
        ("from intj import Arg as A\n", "A(value='constexpr')"),
        ("", "None"),
    ],
    ids=["constexpr-text", "alias", "alias-constexpr-text", "none"],
)
def test_inline_arg_or_none_is_refused_before_triton_reads_it(
    tmp_path, future, imports, hint
):
    """Triton takes any annotation whose text holds 'constexpr' for tl.constexpr.

    intj looks at the raw annotation first, at check() and at the first call
    alike, and recognizes an `Arg` call through the kernel's globals, an
    imported alias included, without evaluating it.
    """
    kernel = kernel_from_source(
        tmp_path,
        future + imports + "import triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_inline_arg_is_refused_before_options_and_annotations_are_read(
    tmp_path, future
):
    """A constexpr-looking inline Arg named like a compile option still refuses as inline."""
    kernel = kernel_from_source(
        tmp_path,
        future + "import intj\nimport triton\n\n@triton.jit\n"
        "def kernel(x, num_warps: intj.Arg(value='constexpr')):\n    pass\n",
    )
    keywords: dict[str, Any] = {
        "options": {"num_warps": 4},
        "annotations": {"num_warps": Arg(value=8)},
    }
    # GPU mode, since no_gpu=True takes no options; the refusal comes first
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'num_warps': Arg"):
        intj.make_launcher(kernel, **keywords).__self__.check()
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'num_warps': Arg"):
        intj.make_launcher(kernel, **keywords)(0, 0, 1, 1)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "imports,hint",
    [
        ("from intj import Arg as A\n", "\"A(value='constexpr')\""),
        ("import intj\n", '"intj.Arg(type=tl.int32)"'),
        ("", '"None"'),
    ],
    ids=["quoted-alias-constexpr-text", "quoted-arg", "quoted-none"],
)
def test_a_quoted_inline_annotation_is_refused(tmp_path, future, imports, hint):
    """A string annotation is unquoted before it is read, at check() and first call."""
    kernel = kernel_from_source(
        tmp_path,
        future + imports + "import triton\nimport triton.language as tl\n\n"
        f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


_ALIASES = (
    "import types\nimport intj\nimport triton\nimport triton.language as tl\n"
    "from intj import Arg as A\n\n"
    "constexpr_annotation = A(value='constexpr')\n"
    "NO_HINT = None\n"
    "cfg = types.ModuleType('cfg')\n"
    "cfg.constexpr_arg = A(value='constexpr')\n\n"
    "class Holder:\n    constexpr_arg = A(value='constexpr')\n"
    "    constexpr_text = \"A(value='constexpr')\"\n\n"
)


def _quoted(text, levels):
    for _ in range(levels):
        text = repr(text)
    return text


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint",
    [
        "constexpr_annotation",
        "'constexpr_annotation'",
        "cfg.constexpr_arg",
        "NO_HINT",
        "'NO_HINT'",
        _quoted("A(value='constexpr')", 4),
        "Holder.constexpr_arg",
        "'Holder.constexpr_arg'",
        "Holder.constexpr_text",
        "'Holder.constexpr_text'",
    ],
    ids=[
        "name",
        "quoted-name",
        "module-member",
        "none-name",
        "quoted-none-name",
        "nested-4",
        "class-member",
        "quoted-class-member",
        "class-string",
        "quoted-class-string",
    ],
)
def test_an_alias_of_an_arg_or_none_is_refused(tmp_path, future, hint):
    """A name bound to an `Arg` or to None, quoted or not, at any quoting depth.

    The name is looked up in the kernel's globals and module members, nothing
    called or evaluated; Triton would take `constexpr_annotation` for a
    tl.constexpr by its text.
    """
    kernel = kernel_from_source(
        tmp_path,
        future + _ALIASES + f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


_HOOKED = (
    "import types\nimport triton\n\nCALLS = []\n\n"
    "def _hook(name):\n    CALLS.append(name)\n    raise AttributeError(name)\n\n"
    "hooked = types.ModuleType('hooked')\nhooked.__getattr__ = _hook\n\n"
    "class _Disguised:\n    @property\n    def __class__(self):\n"
    "        CALLS.append('__class__')\n        return object\n\n"
    "class Holder:\n    @property\n    def prop(self):\n        CALLS.append('prop')\n\n"
    "    disguised = _Disguised()\n\n"
    "class _Meta(type):\n    def __getattribute__(cls, name):\n"
    "        CALLS.append(name)\n        raise RuntimeError(name)\n\n"
    "class _Unusual(metaclass=_Meta):\n    pass\n\n"
    "Holder.unusual = object.__new__(_Unusual)\n\n"
)


@pytest.mark.parametrize(
    "hint",
    ["'hooked.anything'", "'Holder.prop'", "'Holder.disguised'", "'Holder.unusual'"],
    ids=["module-hook", "property", "disguised-class", "metaclass-hook"],
)
def test_a_name_lookup_runs_no_hook_or_descriptor(tmp_path, hint):
    """Names are read from dictionaries, and what they name is classified by its exact
    type: a module `__getattr__`, a property, or an instance's `__class__` never runs."""
    kernel = kernel_from_source(
        tmp_path, _HOOKED + f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n"
    )
    with pytest.raises(ValueError, match="unsupported annotation"):
        _check(kernel)
    assert kernel.fn.__globals__["CALLS"] == []


@pytest.mark.parametrize(
    "keywords",
    [
        {"options": {"num_warps": 4}},
        {"options": {"num_warps": 4}, "annotations": {"num_warps": Arg(value=8)}},
    ],
    ids=["options", "options-and-annotations"],
)
def test_a_quoted_inline_arg_is_refused_before_options_are_read(tmp_path, keywords):
    """Quoted, the constexpr-looking Arg must not let `options=` bake the parameter."""
    kernel = kernel_from_source(
        tmp_path,
        "from __future__ import annotations\nimport intj\nimport triton\n\n"
        "@triton.jit\ndef kernel(x, num_warps: \"intj.Arg(value='constexpr')\"):\n"
        "    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'num_warps': Arg"):
        intj.make_launcher(kernel, **keywords).__self__.check()
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'num_warps': Arg"):
        intj.make_launcher(kernel, **keywords)(0, 0, 1, 1)


def test_a_quoted_triton_constexpr_hint_still_resolves(tmp_path):
    kernel = kernel_from_source(
        tmp_path,
        "from __future__ import annotations\nimport triton\nimport triton.language as tl\n\n"
        '@triton.jit\ndef kernel(x: "tl.constexpr", y):\n    pass\n',
    )
    x, y = resolve_annotations(kernel, None)
    assert (x.annotation.kind, y.annotation.kind) == ("constexpr", "argument")
    _check(kernel, annotations={"x": Arg(value=4)})


def test_pointer_and_allowlist_args_are_hashable_values(tmp_path):
    """A Triton pointer type is unhashable; equal Args still hash equally."""
    one, two = (
        Arg(type=tl.pointer_type(tl.float32), spec={DIV16: ASSUME}) for _ in "ab"
    )
    assert one == two and hash(one) == hash(two)
    mixed = [Arg(type=(tl.pointer_type(tl.float32), None)) for _ in "ab"]
    assert mixed[0] == mixed[1] and hash(mixed[0]) == hash(mixed[1])
    assert Arg(type=tl.pointer_type(tl.float32)) != Arg(type=tl.pointer_type(tl.int32))
    kernel = kernel_with_params(tmp_path, "p, q")
    p, q = resolve_annotations(kernel, {"p": one, "q": mixed[0]})
    assert (p.annotation.types, q.annotation.types) == (("*fp32",), (None, "*fp32"))


@pytest.mark.parametrize(
    "spec",
    [
        ((DIV16, ASSUME), ("aligned_16", NEVER)),
        ((DIV16, "assume"), (DIV16, ASSUME)),
    ],
    ids=["string-fact-after-member", "string-behavior-before-member"],
)
def test_arg_spec_pairs_are_each_checked(spec):
    """Each pair is checked before any merge could hide a string equal to a member."""
    with pytest.raises(TypeError, match="spec must map ONE, DIV16 or RANGE32"):
        Arg(spec=cast(Any, spec))


_Pair = collections.namedtuple("_Pair", "fact spec")


class _PairItems(Mapping):
    """A mapping whose items are `_Pair`s."""

    def __len__(self):
        return 1

    def __iter__(self):
        return iter((DIV16,))

    def __getitem__(self, key):
        return {DIV16: ASSUME}[key]

    def items(self) -> Any:  # pairs as a caller's mapping may yield them
        return (_Pair(DIV16, ASSUME),)


def test_arg_spec_takes_tuple_subclass_pairs():
    """A pair is any 2-tuple of a `Fact` and a `Spec`, a named tuple too."""
    want = Arg(spec={DIV16: ASSUME})
    assert Arg(spec=(_Pair(DIV16, ASSUME),)) == want
    assert Arg(spec=cast(Any, _PairItems())) == want
    assert dataclasses.replace(Arg(), spec=(_Pair(DIV16, ASSUME),)) == want
    with pytest.raises(TypeError, match="spec must map ONE, DIV16 or RANGE32"):
        Arg(spec=cast(Any, (_Pair("aligned_16", ASSUME),)))


class _IterLies(tuple):
    def __iter__(self):
        return iter(("aligned_16", "assume"))


class _IndexLies(tuple):
    def __getitem__(self, index):
        return ("aligned_16", "assume")[index]

    def __len__(self):
        return 3


@pytest.mark.parametrize("pair", [_IterLies, _IndexLies], ids=["iter", "index"])
def test_arg_spec_reads_a_pair_from_its_tuple_storage(pair):
    """What is checked is what is stored: the two values the tuple holds."""
    arg = Arg(spec=cast(Any, (pair((DIV16, ASSUME)),)))
    assert arg.spec == ((DIV16, ASSUME),)
    ((fact, spec),) = arg.spec
    assert type(fact) is Fact and type(spec) is Spec
    with pytest.raises(TypeError, match="spec must map ONE, DIV16 or RANGE32"):
        Arg(spec=cast(Any, (pair(("aligned_16", ASSUME)),)))


def test_arg_spec_pairs_name_each_fact_once():
    assert Arg(spec=((DIV16, ASSUME), (ONE, NEVER))).spec == (
        (ONE, NEVER),
        (DIV16, ASSUME),
    )
    with pytest.raises(ValueError, match="names DIV16 twice"):
        Arg(spec=((DIV16, ASSUME), (DIV16, NEVER)))


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_a_triton_constexpr_hint_still_resolves(tmp_path, future):
    """The signature check leaves Triton's own constexpr spelling alone."""
    kernel = kernel_from_source(
        tmp_path,
        future + "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef kernel(x: tl.constexpr, y):\n    pass\n",
    )
    x, y = resolve_annotations(kernel, None)
    assert (x.annotation.kind, y.annotation.kind) == ("constexpr", "argument")
    _check(kernel, annotations={"x": Arg(value=4)})


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
def test_tensor_hints_are_ignored(tmp_path, future):
    """`torch.Tensor`, `tl.tensor` and their `| None` forms mean nothing, as in Triton."""
    forms = (
        "torch.Tensor",
        "tl.tensor",
        "torch.Tensor | None",
        "None | tl.tensor",
        "Optional[torch.Tensor]",
        "typing.Optional[tl.tensor]",
        "typing.Union[torch.Tensor, None]",
        "Union[None, tl.tensor]",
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
    p0 = resolve_annotations(kernel, {"p0": Arg(type=intj.INT_TYPES)})[0]
    assert p0.annotation.types == ("i32", "i64", "u64")
    # a call passes what Triton takes there: here ints, and None
    launch = intj.make_launcher(kernel, no_gpu=True)
    _, nparams = launch.__self__.spec_key(0, *([7] * len(forms)), None)
    assert nparams == len(forms)


_HINT_IMPORTS = (
    "import typing\nfrom typing import Optional, Union\n"
    "from typing import Optional as Opt, Union as U\n"
    "import torch\nimport triton\nimport triton.language as tl\n"
    "from torch import Tensor as constexpr_tensor\n\n"
    "Hint = Optional[torch.Tensor]\nTensorName = 'torch.Tensor'\nNONE = None\n\n"
)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint",
    [
        "Optional[torch.Tensor]",
        "typing.Optional[tl.tensor]",
        "Union[torch.Tensor, None]",
        "typing.Union[None, tl.tensor]",
        "'Optional[torch.Tensor]'",
        '"torch.Tensor"',
        "Opt[torch.Tensor]",
        "U[None, torch.Tensor]",
        "Optional['tl.tensor']",
        "constexpr_tensor",
        "Hint",
        "TensorName",
        "torch.Tensor | NONE",
    ],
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
    """Triton's own dependency walk refuses Optional and Union; intj ignores the hint.

    Quoted and aliased spellings are read as the hint they name: names are
    looked up in the kernel's globals, nothing evaluated.

    A fresh check(), the first host call and every key match the unhinted
    kernel's, for scalars, None and a tensor.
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
def test_a_hinted_kernel_reading_a_global_is_refused_every_time(tmp_path, future):
    """Triton's failed walk leaves a placeholder hash; intj's view never sees it."""
    kernel = kernel_from_source(
        tmp_path,
        future + _HINT_IMPORTS + "G = 3\n\n@triton.jit\n"
        "def kernel(x: Optional[torch.Tensor], n):\n    tl.store(x, n + G)\n",
    )
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
    assert kernel.hash is None  # the original was never walked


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
    "hint", [": Optional[torch.Tensor]", ""], ids=["hinted-helper", "plain-helper"]
)
def test_a_helper_reading_a_global_is_refused_every_time(tmp_path, future, hint):
    """A callee is walked fresh, through its own hint-free view.

    Triton's walk of a hinted helper fails and leaves a placeholder hash, and
    Triton 3.7 merges a callee's globals before it walks the callee: neither
    may hide `G` from a check or a first call, cold or repeated.
    """
    root = ": Optional[torch.Tensor]"
    kernel = kernel_from_source(
        tmp_path,
        future + _HINT_IMPORTS + _HELPER.format(hint=hint, value="G", root=root),
    )
    helper = kernel.fn.__globals__["helper"]
    if hint:
        with pytest.raises(RuntimeError, match="typing.Optional"):
            helper.cache_key  # Triton's own walk, on the user's object
        assert helper.hash.startswith("recursion:")  # what a failed walk leaves
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 7, 8)
    if not hint:
        assert kernel.hash is None and helper.hash is None  # intj walked its views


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
            hint=": Optional[torch.Tensor]", value="1", root=": Opt[torch.Tensor]"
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
    helper = hinted.fn.__globals__["helper"]
    assert hinted.hash is None and helper.hash is None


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
    [_CLOSURE, _QUALIFIED_READER],
    ids=["closure-shadows-global", "module-member"],
)
def test_the_helper_codegen_compiles_is_the_one_checked(tmp_path, source):
    """A closure's `helper` shadows the global one, as in codegen's capture scope;
    `cfg.helper` is walked as codegen calls it. Either reads `G`: refused, every time."""
    kernel = kernel_from_source(tmp_path, source)
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 7, 8)


_SHARED_GLOBAL = """
import triton
import triton.language as tl

G = tl.constexpr(3)


def make():
    @triton.jit
    def helper(v):
        return v + G

    @triton.jit
    def kernel(x, o):
        tl.store(o, helper(tl.load(x)) + G)

    return kernel


kernel = make()
"""


def test_a_global_a_closure_helper_shares_hashes_as_in_triton(tmp_path):
    """The closure-first lookup records `G` under the module's own dict: once."""
    from intj.kernel_view import kernel_view

    kernel = kernel_from_source(tmp_path, _SHARED_GLOBAL)
    view = kernel_view(kernel)
    assert view.cache_key == kernel.cache_key  # Triton's own, on the user's object
    assert [name for name, _ in view.used_global_vals] == ["G"]


def test_a_module_attribute_a_walked_helper_reads_is_a_global(tmp_path):
    """`cfg.G` is refused by default, as a named global is."""
    kernel = kernel_from_source(
        tmp_path,
        _HINT_IMPORTS
        + "import types\ncfg = types.ModuleType('cfg')\ncfg.G = tl.constexpr(7)\n\n"
        "@triton.jit\ndef helper(v: Optional[tl.tensor]):\n    return v + cfg.G\n\n"
        "@triton.jit\ndef kernel(x, o):\n    tl.store(o, helper(tl.load(x)))\n",
    )
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"global variable\(s\) \['G'\]"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 7, 8)


_UNRESOLVED = (
    "import typing\nimport intj\nimport triton\n\n"
    "fwd_arg = typing.ForwardRef(\"intj.Arg(value='constexpr')\")\n"
    "fwd_none = typing.ForwardRef('None')\n"
    + "".join(f"constexpr_chain{i} = 'constexpr_chain{i + 1}'\n" for i in range(12))
    + "constexpr_chain12 = \"intj.Arg(value='constexpr')\"\n"
    "constexpr_cycle = 'constexpr_cycle'\n\n"
)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint,match",
    [
        ("fwd_arg", r"annotations=\{'x': Arg"),
        ("fwd_none", r"annotations=\{'x': Arg"),
        ("'constexpr_chain0'", "does not resolve"),
        ("'constexpr_cycle'", "does not resolve"),
    ],
    ids=["forward-ref-arg", "forward-ref-none", "long-chain", "cycle"],
)
def test_an_annotation_reference_is_resolved_or_refused(tmp_path, future, hint, match):
    """A ForwardRef is read like the string it holds; a chain that never ends is refused."""
    kernel = kernel_from_source(
        tmp_path,
        future + _UNRESOLVED + f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=match):
        _check(kernel)
    with pytest.raises(UnsupportedKernel, match=match):
        intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


_CLOSURE_HOLDER = """
import types
import torch
import intj
import triton
import triton.language as tl


def make(value):
    holder = types.ModuleType("holder")
    holder.constexpr_value = value

    @triton.jit
    def kernel(x: 'holder.constexpr_value', y):
        holder  # a free variable: codegen's capture scope holds it

    return kernel


arg_kernel = make(intj.Arg(value="constexpr"))
none_kernel = make(None)
tensor_kernel = make(torch.Tensor)


@triton.jit
def plain(x, y):
    pass
"""


def _closure_holder(tmp_path):
    path = tmp_path / "closure_holder.py"
    path.write_text(_CLOSURE_HOLDER)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["arg_kernel", "none_kernel"])
def test_an_inline_annotation_through_a_closure_is_refused(tmp_path, name):
    """`'holder.constexpr_value'` names a closure's module: read there, not as text.

    Triton would take the text, which holds "constexpr", for `tl.constexpr`.
    """
    kernel = getattr(_closure_holder(tmp_path), name)
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


def test_a_tensor_hint_through_a_closure_keys_as_unhinted(tmp_path):
    """The same closure lookup finds `torch.Tensor`: an ignored hint, the unhinted ABI."""
    import torch

    module = _closure_holder(tmp_path)
    launch = intj.make_launcher(module.tensor_kernel, no_gpu=True)
    unhinted = intj.make_launcher(module.plain, no_gpu=True)
    for args in ((torch.empty(4), torch.empty(4)), (7, 16)):
        assert launch(0, 0, 1, *args) is None
        assert launch.__self__.spec_key(0, *args) == unhinted.__self__.spec_key(
            0, *args
        )


_ARG_SUBCLASS = (
    "import intj\nimport triton\n\n"
    "class UserArg(intj.Arg):\n    pass\n\n"
    "Alias = UserArg\n"
    "instance = UserArg(value='constexpr')\n\n"
)


@pytest.mark.parametrize(
    "future",
    ["", "from __future__ import annotations\n"],
    ids=["evaluated", "postponed"],
)
@pytest.mark.parametrize(
    "hint",
    ["instance", "'UserArg(value=\"constexpr\")'", "'Alias(value=\"constexpr\")'"],
    ids=["instance", "quoted-call", "aliased-call"],
)
def test_an_inline_arg_subclass_is_refused(tmp_path, future, hint):
    """A subclass of `Arg` is an `Arg`: refused in the signature, as `annotations=` takes it."""
    kernel = kernel_from_source(
        tmp_path,
        future + _ARG_SUBCLASS + f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    for _ in range(2):
        with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
            _check(kernel)
        with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
            intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


_METACLASS_ARG = (
    "import intj\nimport triton\n\n"
    "class Meta(type):\n"
    "    def __eq__(cls, other):\n"
    "        raise RuntimeError('a metaclass __eq__ ran')\n"
    "    __hash__ = type.__hash__\n\n"
    "class UserArg(intj.Arg, metaclass=Meta):\n    pass\n\n"
)


def test_an_inline_arg_subclass_check_runs_no_metaclass_code(tmp_path):
    """The MRO is compared by identity, so a raising `__eq__` never runs."""
    kernel = kernel_from_source(
        tmp_path,
        _METACLASS_ARG
        + "@triton.jit\ndef kernel(x: 'UserArg(value=\"constexpr\")', y):\n    pass\n",
    )
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        _check(kernel)
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Arg"):
        intj.make_launcher(kernel, no_gpu=True)(0, 0, 1, 1, 2)


def test_a_constexpr_function_s_dynamic_read_is_refused_at_check(tmp_path):
    """`getattr(cfg, "G")` in a constexpr function: refused at `check()`; a read
    of a Triton module (`getattr(tl, "int32")`) is not."""
    source = (
        "import types\nimport triton\nimport triton.language as tl\n\n"
        "cfg = types.ModuleType('cfg')\ncfg.G = 7\n\n"
        "@triton.constexpr_function\ndef read():\n    return getattr(cfg, 'G')\n\n"
        "@triton.constexpr_function\ndef dtype():\n    return getattr(tl, 'int32')\n\n"
        "@triton.jit\ndef kernel(x, o):\n    tl.store(o, read() + x)\n\n"
        "@triton.jit\ndef typed(x, o):\n    tl.store(o, x.to(dtype()))\n"
    )
    kernel = kernel_from_source(tmp_path, source)
    with pytest.raises(UnsupportedKernel, match=r"read.*getattr\(cfg"):
        _check(kernel)
    _check(kernel.fn.__globals__["typed"])


_CONSTEXPR_BINDINGS = """
import builtins
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = 7

def plain():
    return getattr(cfg, "G")

def make():
    get = getattr

    @triton.constexpr_function
    def closed():
        return get(cfg, "G")

    return closed

closed = make()

@triton.constexpr_function
def aliased():
    lookup = getattr
    return lookup(cfg, "G")

@triton.constexpr_function
def shadowed():
    tl = cfg
    return getattr(tl, "G")

@triton.constexpr_function
def parameter(tl):
    return getattr(tl, "G")

@triton.constexpr_function
def unresolved(get):
    return get(cfg, "G")

@triton.constexpr_function
def qualified():
    return builtins.vars(cfg)["G"]

@triton.constexpr_function
def helper():
    return plain()

@triton.constexpr_function
def triton_alias():
    module = tl
    return getattr(module, "int32")

@triton.jit
def k_closed(x, o):
    tl.store(o, closed() + x)

@triton.jit
def k_aliased(x, o):
    tl.store(o, aliased() + x)

@triton.jit
def k_shadowed(x, o):
    tl.store(o, shadowed() + x)

@triton.jit
def k_parameter(x, o):
    tl.store(o, parameter(cfg) + x)

@triton.jit
def k_unresolved(x, o):
    tl.store(o, unresolved(getattr) + x)

@triton.jit
def k_qualified(x, o):
    tl.store(o, qualified() + x)

@triton.jit
def k_helper(x, o):
    tl.store(o, helper() + x)

@triton.jit
def k_triton_alias(x, o):
    tl.store(o, x.to(triton_alias()))

kernel = k_triton_alias
"""


@pytest.mark.parametrize(
    "name,refusal",
    [
        ("aliased", "intj"),
        ("shadowed", "intj"),
        ("parameter", "intj"),
        ("unresolved", "intj"),
        ("closed", "triton"),
        ("qualified", "triton"),
        ("helper", "triton"),
        ("triton_alias", None),
    ],
)
def test_a_constexpr_function_s_reads_resolve_as_python_resolves_them(
    tmp_path, name, refusal
):
    """A local alias of an accessor, a target named `tl` that is a local or a
    parameter, and a callee it cannot resolve each read module state: refused
    at `check()`. Triton's walk refuses an accessor or helper a closure, a module
    attribute or a global holds. A local alias of Triton's own module
    (`module = tl`) reads what Triton's version fixes."""
    kernel = kernel_from_source(tmp_path, _CONSTEXPR_BINDINGS)
    target = kernel.fn.__globals__[f"k_{name}"]
    if refusal is None:
        _check(target)
    elif refusal == "intj":
        with pytest.raises(UnsupportedKernel, match=rf"constexpr function \S*{name}"):
            _check(target)
    else:
        with pytest.raises(RuntimeError, match="Unsupported function referenced"):
            _check(target)


def test_a_keyword_only_hinted_parameter_is_refused_as_keyword_only(tmp_path):
    """The hint is ignored on every parameter kind; the kind is then refused."""
    kernel = kernel_from_source(
        tmp_path,
        _HINT_IMPORTS
        + "@triton.jit\ndef kernel(x, *, y: Optional[torch.Tensor] = None):\n    pass\n",
    )
    with pytest.raises(
        UnsupportedKernel, match="only positional parameters are supported"
    ):
        _check(kernel)


def test_a_union_with_anything_else_is_unsupported(tmp_path):
    kernel = kernel_from_source(
        tmp_path,
        "import typing\nimport torch\nimport triton\n\n"
        "@triton.jit\ndef kernel(x: typing.Union[torch.Tensor, int]):\n    pass\n",
    )
    with pytest.raises(ValueError, match="unsupported annotation"):
        resolve_annotations(kernel, None)


def test_annotations_name_parameters_and_hold_args(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, n")
    with pytest.raises(
        ValueError, match=r"unknown annotations parameter\(s\) \['nn'\]"
    ):
        _check(kernel, annotations={"nn": Arg()})
    for value in (tl.int32, None, tl.constexpr):
        with pytest.raises(TypeError, match=r"annotations\['x'\] must be an Arg"):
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
        annotations={"x": Arg(type=tl.int32, spec={DIV16: ASSUME})},
        verify_annotation=True,
        no_gpu=True,
    )
    launch.__self__.spec_key(0, 32)
    with pytest.raises(ValueError, match="'x' violates aligned_16"):
        launch.__self__.spec_key(0, 17)


def test_none_and_unset_remain_distinct(tmp_path):
    kernel = kernel_with_params(tmp_path, "x, y")
    params = resolve_annotations(kernel, {"x": Arg(type=None), "y": Arg()})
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
        kernel, {"x": Arg(type=types, spec={RANGE32: ASSUME, DIV16: ASSUME})}
    )[0].annotation
    assert annotation.types == (None, "*fp32", "*i32")
    assert annotation.facts == (("aligned_16", 16), ("pointer_range_32", 32))
    assert _modes(annotation) == (NEVER, ASSUME, ASSUME)  # no type holds ONE


def test_equivalent_inputs_have_one_canonical_form(tmp_path):
    kernel = kernel_with_params(tmp_path, "x")
    one = resolve_annotations(
        kernel,
        {
            "x": Arg(
                type=[
                    tl.pointer_type(tl.float64),
                    tl.pointer_type(tl.int32),
                    tl.pointer_type(tl.float64),
                ],
                spec={DIV16: ASSUME, RANGE32: ASSUME},
            )
        },
    )
    two = resolve_annotations(
        kernel,
        {
            "x": Arg(
                type=[tl.pointer_type(tl.int32), tl.pointer_type(tl.float64)],
                spec={RANGE32: ASSUME, DIV16: ASSUME},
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
    baked_none = resolve_annotations(kernel, {"x": Arg(value=None)})[0]
    assert no_value.baked_value == ()
    assert baked_none.annotation.baked_value == ("none",)
    assert baked_none.baked is None


@pytest.mark.parametrize(
    "params,arg,match",
    [
        ("x", Arg(type=tl.float16), "unsupported"),
        ("x: tl.constexpr", Arg(type=tl.float32), "unsupported"),
        ("x", Arg(type=None, spec={ONE: ASSUME}), "ONE does not apply"),
        ("x", Arg(type=tl.int32, spec={ONE: ASSUME, DIV16: ASSUME}), "impossible i32"),
        ("x", Arg(value=object()), "baked values"),
        ("x", Arg(type=tl.pointer_type(tl.int32), value=0), "pointer"),
        (
            "x: tl.constexpr",
            Arg(type=[tl.int32, tl.float64], power_of_two_or_zero=True),
            "power_of_two_or_zero",
        ),
        ("x", Arg(type=tl.int32, ptr_range=True), "dead ptr_range"),
        ("x", Arg(spec={RANGE32: NEVER}, ptr_range=True), "dead ptr_range"),
        ("x", Arg(value=16, ptr_range=True), "dead ptr_range"),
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
            "x": Arg(
                type=[tl.int64, tl.int32], value=17, spec={ONE: NEVER, DIV16: NEVER}
            ),
            "y": Arg(type=tl.int64, value=17),
        },
    )
    assert (x.annotation.types, x.annotation.baked_value) == (("i32",), ("int", "17"))
    assert (y.annotation.types, y.annotation.baked_value) == (("i64",), ("int", "17"))
    with pytest.raises(ValueError, match="violates aligned_16"):
        resolve_annotations(
            kernel, {"x": Arg(type=tl.int32, value=17, spec={DIV16: ASSUME})}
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
    annotation = resolve_annotations(kernel, {"x": Arg(value=value, spec=spec)})[
        0
    ].annotation
    types, equal_to_one, aligned_16 = expected
    assert (annotation.types, annotation.equal_to_one, annotation.aligned_16) == (
        types,
        equal_to_one,
        aligned_16,
    )
    assert annotation.facts == tuple(
        (field, amount)
        for field, amount, mode in (
            ("equal_to_one", 1, equal_to_one),
            ("aligned_16", 16, aligned_16),
        )
        if mode is ASSUME
    )


@pytest.mark.parametrize("type_", [UNSET, (tl.float32, tl.int32)])
def test_baked_float_takes_what_triton_passes_as_fp32(tmp_path, type_):
    """Inferred, any float is an fp32, as Triton's launcher converts it."""
    kernel = kernel_with_params(tmp_path, "x")
    baked = Arg(type=type_, value=1e39)
    assert resolve_annotations(kernel, {"x": baked})[0].annotation.types == ("fp32",)


def test_baked_float_beyond_a_declared_fp32_is_refused(tmp_path):
    """One declared type checks its range, as verify_annotation does a passed value."""
    kernel = kernel_with_params(tmp_path, "x")
    with pytest.raises(ValueError, match="does not fit type"):
        resolve_annotations(kernel, {"x": Arg(type=tl.float32, value=1e39)})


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
        resolve_annotations(kernel, {"x": Arg(value=value, spec=spec)})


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
    from intj.specialization import _cache_key_fields

    kernel = kernel_with_params(tmp_path, "x")

    def key_fields(spec):
        resolved = resolve_annotations(kernel, {"x": Arg(type=ty, spec=spec)})
        return _cache_key_fields(resolved[0].annotation)

    assert key_fields(fixed) == ()
    assert [field.kind for field in key_fields(assumed)] == ["descriptor"]


def test_baked_constexpr_chooses_narrowest_matching_type(tmp_path):
    kernel = kernel_with_params(tmp_path, "x: tl.constexpr")
    resolved = resolve_annotations(
        kernel, {"x": Arg(type=[tl.int64, tl.int32], value=17)}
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
            kernel, annotations={"x": Arg(type=tl.float16)}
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
    from intj.annotation import CacheKeyField
    from intj.specialization import _layout_fields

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
    from intj.specialization import call_layout, key_layout

    kernel = kernel_with_params(
        tmp_path,
        "raw: tl.constexpr, typed: tl.constexpr, power: tl.constexpr, "
        "nothing: tl.constexpr, fixed: tl.int32, changing: tl.int32, baked",
    )
    resolved = resolve_annotations(
        kernel,
        {
            "typed": Arg(type=[tl.int16, tl.int32]),
            "power": Arg(type=tl.int64, power_of_two_or_zero=True),
            "nothing": Arg(type=None),
            "fixed": Arg(spec={DIV16: NEVER}),
            "baked": Arg(type=tl.int32, value=4, spec={ONE: NEVER, DIV16: NEVER}),
        },
    )
    layout = key_layout(call_layout(resolved))
    params, device_offset, nwords = layout.params, layout.device_offset, layout.nwords
    fields = [
        tuple((f.kind, f.width, f.offset) for f in p.annotation.key_fields)
        for p in params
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
    assert (device_offset, nwords) == (16, 3)
    assert tuple(p.call_index for p in params) == (0, 1, 2, 3, 4, 5, None)
    assert hash(params) and json.dumps(dataclasses.asdict(params[0]), sort_keys=True)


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
    from intj.specialization import call_layout, compiler_input

    kernel = kernel_with_params(tmp_path, "x, n, BLOCK: tl.constexpr")
    resolved = resolve_annotations(
        kernel,
        {
            "x": Arg(
                type=tl.pointer_type(tl.float32), spec={DIV16: ASSUME, RANGE32: ASSUME}
            ),
            "n": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
            "BLOCK": Arg(type=tl.int32),
        },
    )
    params = call_layout(resolved)
    monkeypatch.setattr(
        "intj.specialization._triton_specialize",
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
        ("x", Arg(), 1, ("constexpr", 1), "constexpr", ("int", "1"), ()),
        (
            "x",
            Arg(spec={ONE: NEVER, DIV16: NEVER, RANGE32: NEVER}),
            1,
            ("i32", None),
            "i32",
            (),
            (),
        ),
        (
            "x",
            Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
            1,
            None,
            "i32",
            (),
            (),
        ),
        (
            "x",
            Arg(type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}),
            None,
            None,
            "*fp32",
            (),
            (),
        ),
        (
            "x",
            Arg(type=tl.pointer_type(tl.float32), spec={DIV16: NEVER, RANGE32: NEVER}),
            0,
            None,
            "*fp32",
            (),
            (),
        ),
        ("x", Arg(type=tl.float64), 1.25, None, "fp64", (), ()),
        (
            "x",
            Arg(type=(tl.int32, tl.int64), spec={ONE: NEVER, DIV16: NEVER}),
            2**31,
            ("i64", None),
            "i64",
            (),
            (),
        ),
        (
            "x",
            Arg(type=(tl.int32, tl.int64)),
            1,
            ("constexpr", 1),
            "constexpr",
            ("int", "1"),
            (),
        ),
        (
            "x",
            Arg(type=tl.int32, spec={ONE: ASSUME}),
            7,
            None,
            "constexpr",
            ("int", "1"),
            (),
        ),
        (
            "x",
            Arg(type=tl.int32, spec={DIV16: ASSUME}),
            16,
            ("i32", "D"),
            "i32",
            (),
            (("tt.divisibility", 16),),
        ),
        (
            "x",
            Arg(type=tl.int32),
            16,
            ("i32", "D"),
            "i32",
            (),
            (("tt.divisibility", 16),),
        ),
        ("x", Arg(type=None), None, None, "constexpr", ("none",), ()),
        (
            "x: tl.constexpr",
            Arg(type=tl.int8),
            -128,
            None,
            "constexpr",
            ("int", "-128"),
            (),
        ),
        (
            "x: tl.constexpr",
            Arg(type=tl.int64, power_of_two_or_zero=True),
            -(2**32),
            None,
            "constexpr",
            ("int", "-4294967296"),
            (),
        ),
        (
            "x: tl.constexpr",
            Arg(),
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
    from intj.specialization import call_layout, compiler_input

    kernel = kernel_with_params(tmp_path, params)
    params_ = call_layout(resolve_annotations(kernel, {"x": annotation}))

    def specialize(value, **kwargs):
        assert inferred is not None, "fixed input was specialized"
        return inferred

    monkeypatch.setattr("intj.specialization._triton_specialize", specialize)
    source = compiler_input(kernel, params_, (value,), CompilerBackendStub())
    assert source.signature == (("x", signature),)
    assert source.constants == ((((0,), constant),) if constant else ())
    assert source.attrs == ((((0,), attrs),) if attrs else ())
    if annotation != Arg(type=tl.int32, spec={ONE: ASSUME}) and constant:
        assert source.ast_source(kernel).constants[(0,)] is value


def test_compiler_input_baked_values_follow_declaration_order(monkeypatch, tmp_path):
    from intj.specialization import call_layout, compiler_input

    kernel = kernel_with_params(tmp_path, "a, b: tl.constexpr, c, d: tl.constexpr")
    original = float("-0.0")
    resolved = resolve_annotations(
        kernel,
        {
            "a": Arg(type=tl.int32, spec={ONE: NEVER, DIV16: NEVER}),
            "b": Arg(value=original),
            "c": Arg(type=tl.float64, value=2.5),
            "d": Arg(type=tl.int16),
        },
    )
    params = call_layout(resolved)
    monkeypatch.setattr(
        "intj.specialization._triton_specialize",
        lambda *args, **kwargs: pytest.fail("fixed input was specialized"),
    )
    source = compiler_input(
        kernel,
        params,
        (3, 1024),
        CompilerBackendStub(),
        baked_values={p.index: p.baked for p in resolved if p.annotation.baked_value},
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
    from intj.specialization import call_layout, compiler_input

    kernel = kernel_with_params(tmp_path, "x: tl.constexpr")
    params = call_layout(resolve_annotations(kernel, None))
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
