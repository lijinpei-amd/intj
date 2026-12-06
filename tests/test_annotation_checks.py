# pyright: standard
"""Checks for `Param` objects and Triton signature annotations.

Shared helpers live in `test_annotation.py`.
"""

import collections
import dataclasses
from collections.abc import Mapping
from typing import Any, cast

import pytest
import triton.language as tl

import intj
from intj import ASSUME, DIV16, NEVER, ONE, Param
from intj.annotation import Fact, Spec, resolve_annotations
from intj.errors import UnsupportedKernel
from test_annotation import (
    _check,
    kernel_from_source,
    kernel_with_params,
)

#: tests moved out of test_annotation.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_annotation.py"


@pytest.mark.parametrize("factory", ["Param", "UserParam"])
def test_an_inline_param_object_is_refused(tmp_path, factory):
    kernel = kernel_from_source(
        tmp_path,
        "from intj import Param\nimport triton\n\n"
        "class UserParam(Param):\n    pass\n\n"
        f"@triton.jit\ndef kernel(x: {factory}(value='constexpr'), y):\n    pass\n",
    )
    launch = intj.make_launcher(kernel, no_gpu=True)
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Param"):
        launch.__self__.check()
    with pytest.raises(UnsupportedKernel, match=r"annotations=\{'x': Param"):
        launch(0, 0, 1, 1, 2)


@pytest.mark.parametrize("hint", ['"tl.constexpr"', "\"P(value='constexpr')\""])
def test_quoted_constexpr_annotations_follow_triton(tmp_path, hint):
    kernel = kernel_from_source(
        tmp_path,
        "from __future__ import annotations\nimport triton\nimport triton.language as tl\n\n"
        "from intj import Param as P\n\n"
        f"@triton.jit\ndef kernel(x: {hint}, y):\n    pass\n",
    )
    x, y = resolve_annotations(kernel, None)
    assert (x.annotation.kind, y.annotation.kind) == ("constexpr", "argument")
    _check(kernel, annotations={"x": Param(value=4)})
    launch = intj.make_launcher(kernel, no_gpu=True)
    first, nparams = launch.__self__.spec_key(0, 4, 7)
    second, _ = launch.__self__.spec_key(0, 8, 7)
    assert nparams == 1 and first != second


def test_pointer_and_allowlist_args_are_hashable_values(tmp_path):
    """A Triton pointer type is unhashable; equal Params still hash equally."""
    one, two = (
        Param(type=tl.pointer_type(tl.float32), param_spec={DIV16: ASSUME})
        for _ in "ab"
    )
    assert one == two and hash(one) == hash(two)
    mixed = [Param(type=(tl.pointer_type(tl.float32), None)) for _ in "ab"]
    assert mixed[0] == mixed[1] and hash(mixed[0]) == hash(mixed[1])
    assert Param(type=tl.pointer_type(tl.float32)) != Param(
        type=tl.pointer_type(tl.int32)
    )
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
    with pytest.raises(TypeError, match="param_spec must map Fact members"):
        Param(param_spec=cast(Any, spec))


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
    want = Param(param_spec={DIV16: ASSUME})
    assert Param(param_spec=(_Pair(DIV16, ASSUME),)) == want
    assert Param(param_spec=cast(Any, _PairItems())) == want
    assert dataclasses.replace(Param(), param_spec=(_Pair(DIV16, ASSUME),)) == want
    with pytest.raises(TypeError, match="param_spec must map Fact members"):
        Param(param_spec=cast(Any, (_Pair("aligned_16", ASSUME),)))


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
    arg = Param(param_spec=cast(Any, (pair((DIV16, ASSUME)),)))
    assert arg.param_spec == ((DIV16, ASSUME),)
    ((fact, spec),) = arg.param_spec
    assert type(fact) is Fact and type(spec) is Spec
    with pytest.raises(TypeError, match="param_spec must map Fact members"):
        Param(param_spec=cast(Any, (pair(("aligned_16", ASSUME)),)))


def test_arg_spec_pairs_name_each_fact_once():
    assert Param(param_spec=((DIV16, ASSUME), (ONE, NEVER))).param_spec == (
        (ONE, NEVER),
        (DIV16, ASSUME),
    )
    with pytest.raises(ValueError, match="names DIV16 twice"):
        Param(param_spec=((DIV16, ASSUME), (DIV16, NEVER)))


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
    _check(kernel, annotations={"x": Param(value=4)})
