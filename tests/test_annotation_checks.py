# pyright: standard
"""What `check()` refuses before Triton reads a signature: inline and aliased
`Arg` annotations, `Arg.spec` pairs, and module state a constexpr function reads.

Shared helpers live in `test_annotation.py`.
"""

import collections
import dataclasses
from collections.abc import Mapping
from typing import Any, cast

import pytest
import triton.language as tl

import intj
from intj import ASSUME, DIV16, NEVER, ONE, Arg
from intj.annotation import Fact, Spec, resolve_annotations
from intj.errors import UnsupportedKernel
from test_annotation import (
    _check,
    kernel_from_source,
    kernel_with_params,
)

#: tests moved out of test_annotation.py keep their render names (tests/render_dump.py)
RENDER_DUMP_FILE = "test_annotation.py"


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


_CONSTEXPR_SCOPES = """
import builtins
import types
import triton
import triton.language as tl

cfg = types.ModuleType("cfg")
cfg.G = 7
fake = types.ModuleType("triton.language")
fake.G = 7

@triton.constexpr_function
def method():
    owners = (builtins, cfg)
    return owners[0].getattr(owners[1], "G")

@triton.constexpr_function
def mixed(flag):
    get = getattr
    if flag:
        get = flag
    return get(tl, "int32")

@triton.constexpr_function
def accessors(flag):
    get = getattr
    if flag:
        get = vars
    return get(tl, "int32")

@triton.constexpr_function
def rebound():
    reader = getattr
    dtype = reader(tl, "int32")
    reader = min
    return dtype

@triton.constexpr_function
def impostor():
    return getattr(fake, "G")

@triton.constexpr_function
def width(n):
    return n.bit_length()

@triton.constexpr_function
def literal():
    return (123).bit_length()

@triton.constexpr_function
def declared():
    global tl
    return getattr(tl, "int32")

@triton.constexpr_function
def comprehension():
    names = [tl for tl in ("int32",)]
    return getattr(tl, names[0])

@triton.jit
def k_method(x, o):
    tl.store(o, method() + x)

@triton.jit
def k_mixed(x, o):
    tl.store(o, x.to(mixed(0)))

@triton.jit
def k_accessors(x, o):
    tl.store(o, x.to(accessors(0)))

@triton.jit
def k_rebound(x, o):
    tl.store(o, x.to(rebound()))

@triton.jit
def k_impostor(x, o):
    tl.store(o, impostor() + x)

@triton.jit
def k_width(x, o):
    tl.store(o, width(33) + x)

@triton.jit
def k_literal(x, o):
    tl.store(o, literal() + x)

@triton.jit
def k_declared(x, o):
    tl.store(o, x.to(declared()))

@triton.jit
def k_comprehension(x, o):
    tl.store(o, x.to(comprehension()))

kernel = k_declared
"""


@pytest.mark.parametrize(
    "name,refused",
    [
        ("method", False),
        ("width", False),
        ("literal", False),
        ("mixed", True),
        ("accessors", True),
        ("rebound", False),
        ("impostor", True),
        ("declared", False),
        ("comprehension", False),
    ],
)
def test_a_constexpr_function_s_reads_follow_python_s_scopes(tmp_path, name, refused):
    """A callee one of whose bindings is unknown, a callee that may be an
    accessor other than `getattr`/`hasattr`, and a module merely named
    `triton.language`, read module state: refused. A callee that is either
    `getattr` on Triton's module or an ordinary builtin (`reader = min` after
    the lookup) reads nothing else. A `global tl` and a
    comprehension's own `tl` leave Triton's module in place. A method of a
    value it cannot resolve is the value's own: `n.bit_length()` and
    `(123).bit_length()` pass, and so, as a documented limitation, does a
    method through a container (`owners[0].getattr(...)`)."""
    kernel = kernel_from_source(tmp_path, _CONSTEXPR_SCOPES)
    target = kernel.fn.__globals__[f"k_{name}"]
    if refused:
        with pytest.raises(UnsupportedKernel, match=rf"constexpr function \S*{name}"):
            _check(target)
    else:
        _check(target)
