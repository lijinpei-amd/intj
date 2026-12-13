# pyright: standard
"""Compile-option merging and the knob table, against Triton's parser, no GPU."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from triton import knobs
from triton.backends.compiler import GPUTarget

from intj import _imports
from intj.compiler import (
    COMPILE_HOOKS,
    KernelCompiler,
    resolve,
)
from intj.errors import UnsupportedKernel

TARGET = GPUTarget("hip", "gfx942", 64)
DEBUG = "knobs.runtime.debug"
INSTRUMENTATION = "knobs.compilation.instrumentation_mode"
CASTS = "knobs.compilation.fpsan_homomorphic_casts"


def kernel(debug=False):
    return SimpleNamespace(debug=debug)


def test_overlay_wins_over_base():
    resolved = resolve(
        TARGET, kernel(), {"num_warps": 4, "num_stages": 2}, {"num_warps": 8}, {}
    )
    assert (resolved.num_warps, resolved.num_stages) == (8, 2)


@pytest.mark.parametrize(
    "kernel_debug, passed, knob, expected",
    [
        (False, {}, True, True),  # the knob turns it on
        (True, {}, False, True),  # the kernel's own default
        (True, {"debug": False}, False, False),  # a passed value beats the kernel's
        (False, {"debug": False}, True, True),  # the knob still turns it on
    ],
)
def test_debug_is_ored_with_its_knob(kernel_debug, passed, knob, expected):
    resolved = resolve(TARGET, kernel(kernel_debug), passed, {}, {DEBUG: knob})
    assert resolved.debug is expected


@pytest.mark.parametrize(
    "knob_values, expected_casts",
    [({INSTRUMENTATION: "", CASTS: False}, False), ({}, True)],
    ids=["captured", "unread"],
)
def test_overwriting_knobs_use_captured_values_or_defaults(
    monkeypatch, knob_values, expected_casts
):
    # The fpsan field is available on only some Triton builds.
    @dataclass
    class ParsedOptions:
        debug: bool
        instrumentation_mode: str
        fpsan_homomorphic_casts: bool

    _imports.ensure_triton_imported()
    monkeypatch.setattr(
        _imports,
        "make_backend",
        lambda target: SimpleNamespace(
            parse_options=lambda values: ParsedOptions(**values)
        ),
    )
    passed = {"instrumentation_mode": "fpsan", "fpsan_homomorphic_casts": True}
    resolved = resolve(TARGET, kernel(), passed, {}, knob_values)
    assert resolved.debug is False
    assert resolved.instrumentation_mode == ""
    assert resolved.fpsan_homomorphic_casts is expected_casts


def test_unknown_names_are_refused():
    with pytest.raises(UnsupportedKernel, match="num_warpz"):
        resolve(TARGET, kernel(), {}, {"num_warpz": 4}, {})


def test_only_constexpr_parameters_named_like_options_feed_them():
    import triton
    import triton.language as tl

    from intj.annotation import resolve_annotations
    from intj.render.plan import _launcher_params

    @triton.jit
    def k(
        num_warps: tl.constexpr,
        num_stages,
        warp_size: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pass

    params, _, _ = _launcher_params(resolve_annotations(k, None))
    compiler = KernelCompiler(k, variable_args=params, target=GPUTarget("cuda", 89, 32))
    assert compiler._call_index_by_option == {"num_warps": 0}


@pytest.mark.parametrize("hook", COMPILE_HOOKS)
def test_a_compile_hook_is_refused_at_check(monkeypatch, hook):
    import triton
    import triton.language as tl

    from intj import make_launcher

    @triton.jit
    def k(x, BLOCK: tl.constexpr):
        pass

    monkeypatch.setattr(knobs.runtime, hook, lambda *args, **kwargs: None)
    with pytest.raises(UnsupportedKernel, match=f"knobs.runtime.{hook}"):
        make_launcher(k).__self__.check()
    make_launcher(k, no_gpu=True).__self__.check()  # compiles nothing
