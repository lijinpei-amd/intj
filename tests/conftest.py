# pyright: standard
from __future__ import annotations

import pytest

from intj.render.key import RenderKey


@pytest.fixture
def render_keys(monkeypatch: pytest.MonkeyPatch) -> list[RenderKey]:
    """Records the keys resolved through the module loader during a test."""
    from intj.render import module

    keys: list[RenderKey] = []
    load = module.load

    def record(key: RenderKey, kernel_module: str):
        keys.append(key)
        return load(key, kernel_module)

    monkeypatch.setattr(module, "load", record)
    return keys
