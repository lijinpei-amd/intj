"""Which Triton disk-cache group a compile uses, and the groups intj writes there.

Triton's own identity covers a compile only if intj's frontend recorded no input
outside Triton's key (`kernel_view`). Even then, a group in Triton's file cache
can mix two compilations: Triton writes each file on its own, so two processes
whose inputs its key conflates, or an interrupted write, can leave one compile's
frontend IR beside another's binary. So:

- Triton compiles only under intj's IR-keyed identity, a key no other input
  shares (`_ir_kernel`), lowering the module the frontend prepared.
- intj writes a group under Triton's key itself (`_publish`). It copies the
  IR-keyed artifacts into one private generation directory, adds a proof (the
  digests of the no-debug frontend IR, the binary and the metadata), and
  publishes the generation with one atomic group record.
- intj uses a group under Triton's key (`load`) only if:
  - its proof matches the IR intj prepared and the bytes and metadata it loads;
  - or, without a proof, intj's own IR-keyed compile yields the same binary and
    metadata.

  Anything else (an inconsistent proof, an unreadable group, a cache Triton is
  configured to keep elsewhere) gets the IR-keyed artifact.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import tempfile
import uuid
from collections.abc import Callable
from typing import Any, cast

from . import _imports

#: the proof format a reader accepts
_PROOF_VERSION = 1


def load(
    src: Any, target: Any, options: dict[str, Any], compile_: Callable[[Any], Any]
) -> Any:
    """Returns the compiled kernel `src` launches.

    `compile_(source)` compiles `source` with Triton's `compile` for `target` and
    `options`.
    """
    src.hash()  # runs the frontend, which prepares the module, once
    prepared = src.__dict__.get("intj_module")
    try:
        if prepared is None or not src.__dict__.get("intj_eligible"):
            return compile_(src)  # no frontend ran, or intj's own identity
        return _native(src, prepared, target, options, compile_)
    finally:
        src.__dict__.pop("intj_module", None)


def _native(
    src: Any,
    prepared: Any,
    target: Any,
    options: dict[str, Any],
    compile_: Callable[[Any], Any],
) -> Any:
    native = _native_group(src, target, options)
    if native is None:
        return _ir_kernel(src, compile_)
    manager, key, name = native
    # printed before anything lowers the module, which Triton's passes change
    text = prepared.str_nodebug()
    ir = _digest(text.encode("utf-8"))
    group = manager.get_group(f"{name}.json")
    kernel = None if not group else _compiled(src, group, key)
    if kernel is None:  # a miss, or a group Triton cannot load
        ir_kernel = _ir_kernel(src, compile_)
        return _publish(src, ir, ir_kernel, manager, key, name) or ir_kernel
    proof = kernel.asm.get("intj")
    if proof is not None and proof != _proof(ir, kernel):
        return _ir_kernel(src, compile_)
    if not _same_ir(src, text, kernel.asm.get("source")):
        return _ir_kernel(src, compile_)
    if proof is not None:
        return kernel
    ir_kernel = _ir_kernel(src, compile_)
    if kernel.kernel == ir_kernel.kernel and _metadata(kernel) == _metadata(ir_kernel):
        return kernel
    return ir_kernel


def _native_group(
    src: Any, target: Any, options: dict[str, Any]
) -> tuple[Any, str, str] | None:
    """Returns Triton's file cache for `src`'s own key, the key and the group name.

    None where Triton would not read that cache as `compile` does: another cache
    manager, no cache directory, always compiling, kernel overrides, a
    compilation listener, a stage inspection hook.
    """
    triton = _imports.triton
    knobs = triton.knobs
    if (
        getattr(knobs.cache, "manager_class", None) is not None
        or not getattr(knobs.cache, "dir", None)
        or getattr(knobs.compilation, "always_compile", False)
        or getattr(knobs.compilation, "override", False)
        or getattr(knobs.compilation, "listener", None) is not None
        or getattr(knobs.runtime, "add_stages_inspection_hook", None) is not None
    ):
        return None
    compiler = triton.compiler.compiler
    backend = compiler.make_backend(target)
    parsed = backend.parse_options(dict(options, **src.parse_options()))
    env_vars = compiler.get_cache_invalidating_env_vars()
    key = hashlib.sha256(
        compiler.get_cache_key(src, backend, parsed, env_vars).encode("utf-8")
    ).hexdigest()
    return compiler.get_cache_manager(key), key, src.name[:150]


def _compiled(src: Any, group: dict[str, str], key: str) -> Any:
    # the kernel Triton's `compile` returns for a hit; it reads every file now
    try:
        return _imports.triton.compiler.compiler.CompiledKernel(src, group, key)
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return None


def _ir_kernel(src: Any, compile_: Callable[[Any], Any]) -> Any:
    """Compiles `src` under intj's IR-keyed identity, lowering its prepared module."""
    twin = copy.copy(src)  # shares the prepared module, which its `make_ir` takes
    twin.intj_identity = src.intj_adapted
    return compile_(twin)


def _publish(
    src: Any, ir: str, ir_kernel: Any, manager: Any, key: str, name: str
) -> Any:
    """Writes `ir_kernel`'s artifacts as Triton's group for `key`, with a proof.

    One private generation directory, then one atomic group record. Returns the
    kernel loaded from it, or None if the cache cannot be written.
    """
    try:
        generation = os.path.join(manager.cache_dir, f"intj.{uuid.uuid4().hex}")
        os.makedirs(generation)
        metadata = dict(ir_kernel.metadata._asdict(), hash=key)
        paths: dict[str, str] = {}
        for filename in ir_kernel.metadata_group:
            if filename.endswith(".json"):
                data: str | bytes = json.dumps(metadata, default=vars)
            else:
                data = ir_kernel.asm[pathlib.Path(filename).suffix[1:]]
            paths[filename] = _write(generation, filename, data)
        proof = _proof(ir, ir_kernel)  # the published metadata differs only in its key
        paths[f"{name}.intj"] = _write(generation, f"{name}.intj", proof)
        _put_group(manager, f"{name}.json", paths)
    except OSError:
        return None
    return _compiled(src, paths, key)


def _write(directory: str, filename: str, data: str | bytes) -> str:
    path = os.path.join(directory, filename)
    if isinstance(data, bytes):
        with open(path, "wb") as file:
            file.write(data)
    else:
        with open(path, "w") as file:
            file.write(data)
    return path


def _put_group(manager: Any, filename: str, paths: dict[str, str]) -> None:
    # Triton's own record: written to a temporary file, then renamed into place
    manager.put_group(filename, paths)


def _proof(ir: str, kernel: Any) -> str:
    # what a generation proves: its frontend IR, binary and metadata belong together
    return json.dumps(
        {
            "version": _PROOF_VERSION,
            "ir": ir,
            "binary": _digest(kernel.kernel),
            "metadata": _metadata(kernel),
        },
        sort_keys=True,
    )


def _metadata(kernel: Any) -> str:
    # the metadata a launch reads, apart from the cache key it was stored under
    metadata = kernel.metadata._asdict()
    rest = {name: value for name, value in metadata.items() if name != "hash"}
    return _digest(json.dumps(rest, sort_keys=True, default=vars).encode("utf-8"))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _same_ir(src: Any, text: str, recorded: object) -> bool:
    """Whether `recorded`, a group's `.source`, is the prepared IR, locations aside.

    `text` is the prepared module's `str_nodebug()`.

    MLIR's parser reads the text in the prepared module's own dialect-loaded
    context, and its printer prints both without debug information: locations,
    which name the source path as Triton's key does not, go; strings and
    attributes stay as they are. A missing or unreadable record is other IR.
    """
    if not isinstance(recorded, str):
        return False
    if recorded == src.intj_ir:  # the same printer's text: the same module
        return True
    with tempfile.TemporaryDirectory(prefix="intj-source-") as directory:
        path = os.path.join(directory, "source.mlir")
        with open(path, "w", encoding="utf-8") as file:
            file.write(recorded)
        try:
            cached = _imports.ir.parse_mlir_module(path, src.intj_context)
        except RuntimeError:  # MLIR has printed its diagnostic
            return False
    return cast(bool, cached.str_nodebug() == text)
