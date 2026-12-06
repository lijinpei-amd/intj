"""`RenderKey`: everything a rendered module depends on, and the values it holds."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from typing import Any, Literal

from ..annotation import CanonicalAnnotation


@dataclasses.dataclass(frozen=True)
class CacheKeyField:
    """One field of the kernel spec key.

    Attributes:
        kind: What the field holds (`"descriptor"`, `"payload"`, `"exact_kind"`,
            `"exact"`).
        width: The field size in bytes.
        offset: The byte offset in the key, or -1 until placed.
    """

    kind: str
    width: int
    offset: int = -1


@dataclasses.dataclass(frozen=True)
class KernelSpecKey:
    """Placed fields of a launcher's kernel spec key (`owner >= 0` param, `< 0` dynamic)."""

    fields: tuple[tuple[int, CacheKeyField], ...]
    device_offset: int
    nwords: int

    def fields_of(self, owner: int) -> tuple[CacheKeyField, ...]:
        return tuple(
            sorted((f for i, f in self.fields if i == owner), key=lambda f: f.offset)
        )

    def field_map(self, owner: int) -> dict[str, CacheKeyField]:
        return {f.kind: f for i, f in self.fields if i == owner}


@dataclasses.dataclass(frozen=True)
class LauncherParamDynamicOption:
    """One `dynamic_options` parameter of a launcher, in call order."""

    name: str  # compile option or `knobs.<group>.<name>`
    memo: int  # its intj_memo in the launcher's trailing arrays
    kernel_param_index: int | None = None


@dataclasses.dataclass(frozen=True)
class LauncherParamVariableArgument:
    """One variable kernel-argument parameter of a launcher, in call order."""

    name: str
    index: int  # position in the @triton.jit kernel signature
    call_index: int  # position among the launcher's variable arguments
    annotation: CanonicalAnnotation
    memo: int | None = None  # this slot's intj_memo, if it takes objects


@dataclasses.dataclass(frozen=True)
class BakedKernelParam:
    """One kernel parameter whose value is baked into the launcher.

    `value` holds the live Python object on `RenderPlan`; `RenderKey` strips it
    to `None` (the canonical JSON-serializable tag lives in `annotation.baked_value`).
    """

    name: str
    index: int
    annotation: CanonicalAnnotation
    value: object = dataclasses.field(default=None, compare=False, hash=False)


@dataclasses.dataclass(frozen=True)
class GridCode:
    """A `grid_cpp` function lowered to C statements for `intj_eval_grid`."""

    extras: tuple[str, ...]
    body: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Grid:
    """How a launcher's calls give the grid.

    `fn` holds the live `grid_py` callable on `RenderPlan`; `RenderKey` strips
    it to `None`.
    """

    mode: Literal["object", "dims", "cpp", "py"] = "object"
    dims: int | None = None
    code: GridCode | None = None
    fn: Any = dataclasses.field(default=None, compare=False, hash=False)

    @property
    def count(self) -> int:
        if self.mode == "cpp":
            return len(self.code.extras) if self.code else 0
        if self.mode == "dims":
            return self.dims or 0
        return 1 if self.mode == "object" else 0


@dataclasses.dataclass(frozen=True)
class RenderKey:
    """Everything the rendered `.so` depends on, hashed into its digest.

    Two launchers whose keys match share one `.so`. Include the inputs that
    determine the generated launcher code and its compiled extension.
    """

    # Build / cache identity.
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

    # Render inputs.
    module_name: str
    kernel_repr: str
    variable_args: tuple[LauncherParamVariableArgument, ...]
    spec_key: KernelSpecKey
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
    baked_params: tuple[BakedKernelParam, ...] = ()
    dynamic_options: tuple[LauncherParamDynamicOption, ...] = ()
    # Explicit pointer names -> live torch ScalarType codes; their compact key
    # indices come from the table `_C_init` installs.
    pointer_types: tuple[tuple[str, int], ...] = ()
    grid: Grid = Grid()
    return_compiled: bool = False
    ndebug: bool = True  # NDEBUG for the whole translation unit

    @functools.lru_cache(maxsize=128)
    def digest(self) -> str:
        """Returns the SHA-256 hex digest of every field, independent of field order."""
        # sort_keys so the digest does not depend on field order
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()
