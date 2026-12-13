from __future__ import annotations

import dataclasses
import types
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from . import _imports
from .errors import UnsupportedKernel

if TYPE_CHECKING:
    from .annotation import ResolvedParam
    from .options import MakeLauncherOptions
    from .render.key import BakedKernelParam, LauncherParamVariableArgument


@dataclasses.dataclass(frozen=True)
class Knob:
    path: str
    option: str
    combine: Literal["or", "overwrite"]
    default: object


KNOBS = (
    Knob("knobs.runtime.debug", "debug", "or", False),
    Knob(
        "knobs.compilation.instrumentation_mode",
        "instrumentation_mode",
        "overwrite",
        "",
    ),
    Knob(
        "knobs.compilation.fpsan_homomorphic_casts",
        "fpsan_homomorphic_casts",
        "overwrite",
        None,
    ),
)

KNOB_OVERWRITES = {k.option: k.path for k in KNOBS if k.combine == "overwrite"}

FORBIDDEN_OPTIONS = ("device", "stream", "device_type", "warp_size")

COMPILE_HOOKS = (
    "add_stages_inspection_hook",
    "jit_cache_hook",
    "jit_post_compile_hook",
)


def refuse_compile_hooks() -> None:
    _imports.ensure_triton_imported()
    runtime = _imports.knobs.runtime
    active = [
        f"knobs.runtime.{n}"
        for n in COMPILE_HOOKS
        if getattr(runtime, n, None) is not None
    ]
    if active:
        raise UnsupportedKernel(
            f"intj: Triton compile hook(s) {', '.join(active)} are not "
            "supported: intj neither keys its kernels on them nor calls them"
        )


def live_knobs() -> dict[str, object]:
    _imports.ensure_triton_imported()
    values: dict[str, object] = {}
    for knob in KNOBS:
        _, group, name = knob.path.split(".")
        values[knob.path] = getattr(getattr(_imports.knobs, group), name, None)
    return values


def knob_options(
    jit_func: Any, options: Mapping[str, Any], knob_values: Mapping[str, object]
) -> dict[str, Any]:
    merged = dict(options)
    for knob in KNOBS:
        value = knob_values.get(knob.path, knob.default)
        if knob.combine == "or":
            passed = options.get(knob.option, getattr(jit_func, knob.option))
            merged[knob.option] = passed or value
        elif value is not None:
            merged[knob.option] = value
    return merged


def canonical_options(target: Any, options: Mapping[str, Any]) -> Any:
    _imports.ensure_triton_imported()
    parsed: Any = _imports.make_backend(target).parse_options(dict(options))
    refuse_unknown_options(parsed, options)
    return parsed


def resolve(
    target: Any,
    jit_func: Any,
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
    knob_values: Mapping[str, object],
) -> Any:
    return canonical_options(
        target, knob_options(jit_func, {**base, **overlay}, knob_values)
    )


def refuse_unknown_options(parsed: Any, names: Iterable[str]) -> None:
    unknown = set(names) - {f.name for f in dataclasses.fields(parsed)}
    if unknown:
        raise UnsupportedKernel(f"intj: unknown compile option(s) {sorted(unknown)}")


@dataclasses.dataclass(frozen=True)
class CompileOptionsPlan:
    base: Mapping[str, Any]
    knobs: Mapping[str, object] | None
    deferred_names: tuple[str, ...] = ()

    def resolve_for_module(self, target: Any, jit_func: Any) -> Any:
        assert self.knobs is not None, "GPU builds read knobs at the first call"
        canonical = resolve(target, jit_func, self.base, {}, self.knobs)
        refuse_unknown_options(canonical, self.deferred_names)
        return canonical

    def resolve_miss(
        self,
        target: Any,
        jit_func: Any,
        overlay: Mapping[str, Any],
        dyn_knobs: Mapping[str, object],
    ) -> Any:
        assert self.knobs is not None, "GPU misses have build-time knobs"
        return resolve(
            target, jit_func, self.base, overlay, {**self.knobs, **dyn_knobs}
        )


def constexpr_parameter_names(jit_func: Any) -> set[str]:
    return {param.name for param in jit_func.params if param.is_constexpr}


def build_compile_options(option: MakeLauncherOptions) -> CompileOptionsPlan:
    options = sorted((option.options or {}).items())
    constexprs = constexpr_parameter_names(option.jit_func)
    dynamic = option.dynamic_options
    return CompileOptionsPlan(
        base=types.MappingProxyType(
            {name: value for name, value in options if name not in constexprs}
        ),
        knobs=None
        if option.no_gpu
        else types.MappingProxyType(
            {name: value for name, value in live_knobs().items() if name not in dynamic}
        ),
        deferred_names=(
            *(name for name in dynamic if not name.startswith("knobs.")),
            *(name for name, _ in options if name in constexprs),
        ),
    )


def parameter_options(
    backend: Any,
    params: Iterable[ResolvedParam | LauncherParamVariableArgument | BakedKernelParam],
) -> tuple[str, ...]:
    fields = {f.name for f in dataclasses.fields(backend.parse_options({}))}
    return tuple(
        p.name
        for p in params
        if p.annotation.kind == "constexpr"
        and p.name in fields
        and p.name not in FORBIDDEN_OPTIONS
    )
