from __future__ import annotations

import abc
import types
from typing import Any

from . import _imports
from .errors import UnsupportedKernel


class Backend(abc.ABC):
    name: str
    launch_symbol: str
    error_symbol: str
    error_style: str
    pointer_range: bool

    @abc.abstractmethod
    def library_path(self, stub: types.ModuleType) -> str: ...


class HipBackend(Backend):
    name = "hip"
    launch_symbol = "hipModuleLaunchKernel"
    error_symbol = "hipGetErrorString"
    error_style = "return"
    pointer_range = True

    def library_path(self, stub: types.ModuleType) -> str:
        from triton.backends.amd import driver

        return driver._get_path_to_hip_runtime_dylib()  # pyright: ignore[reportPrivateUsage]


class CudaBackend(Backend):
    name = "cuda"
    launch_symbol = "cuLaunchKernel"
    error_symbol = "cuGetErrorString"
    error_style = "outparam"
    pointer_range = False

    def library_path(self, stub: types.ModuleType) -> str:
        return "libcuda.so.1"


class HostBackend(Backend):
    name = "host"
    launch_symbol = "intj_host_launch"
    error_symbol = "intj_host_error_string"
    error_style = "return"
    pointer_range = False

    def library_path(self, stub: types.ModuleType) -> str:
        path = stub.__file__
        assert path is not None, "_intj_launcher_base is loaded from a file"
        return path


HOST = HostBackend()

BACKENDS: dict[str, Backend] = {}


def register(backend: Backend) -> Backend:
    BACKENDS[backend.name] = backend
    return backend


register(HipBackend())
register(CudaBackend())


def select(no_gpu: bool) -> tuple[Backend, Any]:
    if no_gpu:
        return HOST, None
    target = current_target()
    backend = BACKENDS.get(target.backend)
    if backend is None:
        raise UnsupportedKernel(
            f"intj: backend {target.backend!r} is unknown; subclass intj.backend.Backend and "
            f"register() it (have: {', '.join(sorted(BACKENDS))})"
        )
    return backend, target


def current_target() -> Any:
    _imports.ensure_triton_imported()
    target = _imports.driver.active.get_current_target()
    if target is None:
        raise UnsupportedKernel("intj: no active triton target; is a GPU visible?")
    return target


def current_device() -> int:
    _imports.ensure_triton_imported()
    return _imports.driver.active.get_current_device()
