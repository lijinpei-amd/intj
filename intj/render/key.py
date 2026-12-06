"""`RenderKey`: everything a rendered module depends on, and the values it holds."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from typing import Any

from ..annotation import CanonicalAnnotation


@dataclasses.dataclass(frozen=True)
class CacheKeyField:
    """One field of a parameter's spec key.

    Attributes:
        kind: What the field holds (`"descriptor"`, `"payload"`, `"exact_kind"`,
            `"exact"`, ...).
        width: The field size in bytes.
        offset: The byte offset in the key, or -1 until the layout places it.
    """

    kind: str
    width: int
    offset: int = -1


@dataclasses.dataclass(frozen=True)
class Param:
    """One kernel parameter with its resolved annotation and placed key fields."""

    name: str
    index: int
    call_index: int | None
    annotation: CanonicalAnnotation
    memo: int | None = None  # this slot's intj_memo, if it takes objects
    key_fields: tuple[CacheKeyField, ...] = ()


@dataclasses.dataclass(frozen=True)
class Operand:
    """A value a lowered `Step` reads or writes."""

    #: "temp" (a step's result), "int" (a literal), "int64_min", or "arg" (a
    #: call argument)
    kind: str
    index: int = 0  # the temp's number, the literal or the argument


@dataclasses.dataclass(frozen=True)
class Step:
    """One statement of a lowered `grid_cpp`.

    `grid.compile_grid` lowers the grid function to steps; the `lowered` macro
    in entry.c.jinja writes each as C.  `op` says what it does and which
    fields it reads:

    - "declare": `out`, `= a` if set.  "assign": `out = a`.
    - "min": `out`, the smaller of `a` and `b`.
    - "checked": `out = intj_grid_<fn>(a, b)`, Python's integer arithmetic.
    - "grid_input": argument `a`, named `name`, as an `fn` ("int" or "bool").
    - "grid_output": `a` as grid dimension `index`.
    - "if": `then` if `a`, else `orelse` if set.
    """

    op: str
    out: Operand | None = None
    a: Operand | None = None
    b: Operand | None = None
    fn: str = ""
    name: str = ""
    index: int = 0
    then: tuple[Step, ...] = ()
    orelse: tuple[Step, ...] | None = None


@dataclasses.dataclass(frozen=True)
class DynamicSlot:
    """One `dynamic_options` entry, as the render needs it."""

    name: str  # compile option or `knobs.<group>.<name>`
    value_offset: int | None  # None only under an invariant test's mutation
    kind_offset: int | None
    memo: int  # its intj_memo in the launcher's trailing arrays


@dataclasses.dataclass(frozen=True)
class RenderKey:
    """Everything the rendered `.so` depends on, hashed into its digest.

    Anything that changes the generated code, the compiled binary, or which
    kernel its launchers compile has to appear here: two launchers
    whose keys match share one `.so`, so a missing field means a stale module.
    `RenderContext.from_key` derives what `entry.c.jinja` renders from it.
    """

    # What the render does not read: it is a pure function of the template,
    # the runtime headers (hashed into `build_flags`) and the fields after these.
    template: str  # entry.c.jinja bytes, hex
    cache_key: str  # jit_func.cache_key plus AST language: source and callees
    target: tuple[Any, ...]  # backend, arch, warp size
    options: str  # canonicalized compile options, hashed by triton
    triton: tuple[Any, ...]  # triton version and libtriton identity
    compiler: tuple[str, ...]  # the C compiler triton would invoke
    build_flags: tuple[
        str, ...
    ]  # changes to compiler flags invalidate cached .so files
    ext_suffix: str | None
    #: `render.module.intj_sources()`: intj's Python sources, by content.  The
    #: render is written in them, and the version is one of them.
    intj_sources: str
    #: `assume_constant_globals=True`: the globals the kernel reads, by value.
    #: triton's `cache_key` hashes only the `tl.constexpr` ones; a plain global
    #: (a tuple read by a `constexpr_function`) would otherwise let two
    #: different values share a binary despite describing different globals.
    global_values: tuple[tuple[str, str, tuple[object, ...]], ...]

    # What the render reads, through `RenderContext`.
    module_name: str
    kernel_repr: str
    params: tuple[Param, ...]
    nwords: int  # spec-key length, in uint64 words
    device_offset: int  # the device byte's offset in the key
    verify_annotation: bool
    spec_pointer_range: int  # 1 if the backend specializes pointers on a 2 GiB range
    driver_path: str
    launch_symbol: str
    error_symbol: str
    error_style: str  # "return" | "outparam"
    #: What the binary was compiled against: the full `torch.__version__`,
    #: since a nightly or a patch release can move what the headers declare,
    #: and torch's `_GLIBCXX_USE_CXX11_ABI`.
    torch_version: str
    cxx_abi: int
    #: The interpreter the module is built for and loaded into.  The module reads
    #: CPython internals (see runtime/cpython_abi.h), so a module is never shared
    #: across versions, patch releases included; the render refuses to compile
    #: against any other `Python.h`.  ABI flags (`t`, `d`) are also in `ext_suffix`.
    python_version: tuple[int, int, int]
    free_threaded: bool
    # Explicit pointer names -> live torch ScalarType codes; their compact key
    # indices come from the table `_C_set_torch_abi` installs.
    pointer_types: tuple[tuple[str, int], ...] = ()
    grid_arg_num: int | None = None
    grid_py_mode: bool = False
    grid_cpp: tuple[Step, ...] | None = None  # `grid_cpp`, lowered
    grid_extra: tuple[str, ...] = ()
    return_compiled: bool = False
    ndebug: bool = True  # NDEBUG for the whole translation unit
    #: `dynamic_options`, in call order: they shape the call and the key
    dynamic: tuple[DynamicSlot, ...] = ()

    @functools.lru_cache(maxsize=128)
    def digest(self) -> str:
        """Returns the SHA-256 hex digest of every field, independent of field order."""
        # sort_keys so the digest does not depend on field order
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()
