"""Lowering of the supported annotated grid function subset directly to C statements."""

from __future__ import annotations

import ast
import builtins
import inspect
import textwrap
import types
from collections.abc import Mapping
from typing import cast

from . import _imports
from .errors import UnsupportedKernel
from .render.key import GridCode
from .scalar_types import fits

_BUILTIN_MIN = builtins.min
_BIN_OPS: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.FloorDiv: "floor",
}


def compile_grid(
    fn: object,
    arg_offsets: Mapping[str, int],
    baked: Mapping[str, object],
) -> GridCode:
    """Validates `fn` without executing it and emits one checked native evaluator.

    Args:
        fn: The annotated grid function.
        arg_offsets: Non-baked kernel parameter names mapped to their call
            position after `extras` (dynamic options, then variable arguments).
        baked: Baked kernel parameter values by name.

    Raises:
        UnsupportedKernel: `fn` is outside the native subset.
    """
    if type(fn) is not types.FunctionType:
        raise UnsupportedKernel("intj: grid_cpp requires a Python def function")
    if fn.__code__.co_freevars:
        raise UnsupportedKernel(
            f"intj: grid_cpp cannot reference free variables {fn.__code__.co_freevars}"
        )
    try:
        raw, start_line = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(raw)))
    except (OSError, IOError, SyntaxError) as error:
        raise UnsupportedKernel(
            "intj: grid_cpp requires available Python source"
        ) from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedKernel("intj: grid_cpp requires one Python def function")
    body = tree.body[0]

    def fail(node: ast.AST, message: str) -> UnsupportedKernel:
        line = start_line + getattr(node, "lineno", 1) - 1
        return UnsupportedKernel(f"intj: {fn.__code__.co_filename}:{line}: {message}")

    if body.decorator_list or body.name != fn.__name__:
        raise fail(body, "grid_cpp source must be an undecorated def")
    signature = body.args
    ordered_args = (*signature.posonlyargs, *signature.args, *signature.kwonlyargs)
    if (
        signature.vararg
        or signature.kwarg
        or signature.defaults
        or any(default is not None for default in signature.kw_defaults)
        or fn.__defaults__
        or fn.__kwdefaults__
    ):
        raise fail(body, "grid_cpp parameters cannot have defaults, *args or **kwargs")
    if (
        tuple(arg.arg for arg in ordered_args)
        != fn.__code__.co_varnames[: len(ordered_args)]
    ):
        raise fail(body, "grid_cpp source does not match the function parameters")

    kernel_names = set(arg_offsets) | set(baked)
    kinds: dict[str, str] = {}
    extras: list[str] = []
    for arg in ordered_args:
        ann = fn.__annotations__.get(arg.arg)
        kind = (
            "int"
            if ann is int or type(ann) is str and ann == "int"
            else "bool"
            if ann is bool or type(ann) is str and ann == "bool"
            else None
        )
        if arg.annotation is None or kind is None:
            raise fail(
                arg, f"grid_cpp parameter {arg.arg!r} needs an int or bool annotation"
            )
        kinds[arg.arg] = kind
        if arg in signature.kwonlyargs:
            if arg.arg in kernel_names:
                raise fail(
                    arg, f"grid_cpp extra {arg.arg!r} must not name a kernel parameter"
                )
            extras.append(arg.arg)
        elif arg.arg not in kernel_names:
            raise fail(
                arg, f"grid_cpp parameter {arg.arg!r} must name a kernel parameter"
            )
    local_names = set(kinds) | {
        node.id
        for node in ast.walk(body)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    builtin_ns = getattr(fn, "__builtins__", None)  # a dict from 3.10
    builtin_min = builtin_ns.get("min") if isinstance(builtin_ns, dict) else None
    min_is_builtin = fn.__globals__.get("min", builtin_min) is _BUILTIN_MIN
    _imports.ensure_triton_imported()
    triton = _imports.triton
    cdiv_is_triton = (
        fn.__globals__.get("triton") is triton and triton.cdiv is _imports.cdiv
    )

    lines: list[str] = []
    bound: dict[str, tuple[str, str]] = {}
    serial = 0

    def temp() -> str:
        nonlocal serial
        serial += 1
        return f"gv_{serial - 1}"

    def literal(value: int) -> str:
        return "INT64_MIN" if value == -(1 << 63) else str(value)

    extra_index = {name: idx for idx, name in enumerate(extras)}
    for arg in ordered_args:
        name = arg.arg
        kind = kinds[name]
        var = temp()
        bound[name] = var, kind
        if name in extra_index:
            index = extra_index[name]
        elif name in arg_offsets:
            index = len(extras) + arg_offsets[name]
        else:
            value = baked[name]
            if type(value) is not (int if kind == "int" else bool):
                raise fail(arg, f"grid_cpp baked parameter {name!r} has the wrong type")
            scalar = cast(int, value)
            if kind == "int" and not fits(scalar, "i64"):
                raise fail(arg, f"grid_cpp baked parameter {name!r} is outside int64")
            lines.append(f"  int64_t {var} = {literal(int(scalar))};")
            continue
        lines.append(f"  int64_t {var};")
        lines.append(
            f'  if (intj_grid_input_{kind}(args[{index}], "{name}", &{var}) != 0) return -1;'
        )

    def emit(node: ast.AST, out: list[str], pad: str = "  ") -> tuple[str, str]:
        """Appends C statements for `node` to `out`; returns its temp and kind."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
            value = int(cast(int, node.value))
            if type(node.value) is int and not fits(value, "i64"):
                raise fail(node, "grid_cpp integer literal is outside int64")
            var = temp()
            out.append(f"{pad}int64_t {var} = {literal(value)};")
            return var, "bool" if type(node.value) is bool else "int"
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in bound:
                raise fail(node, f"grid_cpp unknown or global name {node.id!r}")
            return bound[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            # Python parses -2**63 as a unary operation on a positive literal.
            if (
                isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int
                and node.operand.value == 1 << 63
            ):
                var = temp()
                out.append(f"{pad}int64_t {var} = INT64_MIN;")
                return var, "int"
            operand, _ = emit(node.operand, out, pad)
            if isinstance(node.op, ast.UAdd):
                return operand, "int"
            var = temp()
            out.append(f"{pad}int64_t {var};")
            out.append(f"{pad}if (intj_grid_sub(0, {operand}, &{var}) != 0) return -1;")
            return var, "int"
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise fail(node, "grid_cpp unsupported arithmetic operator")
            left, _ = emit(node.left, out, pad)
            right, _ = emit(node.right, out, pad)
            var = temp()
            out.append(f"{pad}int64_t {var};")
            out.append(
                f"{pad}if (intj_grid_{op}({left}, {right}, &{var}) != 0) return -1;"
            )
            return var, "int"
        if isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords:
            if isinstance(node.func, ast.Name) and node.func.id == "min":
                if not min_is_builtin or "min" in local_names:
                    raise fail(node, "grid_cpp min must resolve to the builtin")
                op = "min"
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "cdiv"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "triton"
            ):
                if not cdiv_is_triton or "triton" in local_names:
                    raise fail(node, "grid_cpp triton.cdiv must resolve to Triton")
                op = "cdiv"
            else:
                raise fail(node, "grid_cpp unsupported call")
            left, left_kind = emit(node.args[0], out, pad)
            right, right_kind = emit(node.args[1], out, pad)
            if left_kind != "int" or right_kind != "int":
                raise fail(node, f"grid_cpp {op} needs integer operands")
            var = temp()
            if op == "min":
                out.append(f"{pad}int64_t {var} = {left} < {right} ? {left} : {right};")
            else:
                out.append(f"{pad}int64_t {var};")
                out.append(
                    f"{pad}if (intj_grid_cdiv({left}, {right}, &{var}) != 0) return -1;"
                )
            return var, "int"
        if isinstance(node, ast.IfExp):
            test, _ = emit(node.test, out, pad)
            var = temp()
            out.append(f"{pad}int64_t {var};")
            yes_lines: list[str] = []
            yes, yes_kind = emit(node.body, yes_lines, pad + "  ")
            yes_lines.append(f"{pad}  {var} = {yes};")
            no_lines: list[str] = []
            no, no_kind = emit(node.orelse, no_lines, pad + "  ")
            no_lines.append(f"{pad}  {var} = {no};")
            if yes_kind != no_kind:
                raise fail(
                    node, "grid_cpp conditional branches need the same scalar type"
                )
            out.extend(
                [
                    f"{pad}if ({test}) {{",
                    *yes_lines,
                    f"{pad}}} else {{",
                    *no_lines,
                    f"{pad}}}",
                ]
            )
            return var, yes_kind
        raise fail(node, f"grid_cpp unsupported {type(node).__name__}")

    statements = body.body
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and type(statements[0].value.value) is str
    ):
        statements = statements[1:]
    if not statements or not isinstance(statements[-1], ast.Return):
        raise fail(body, "grid_cpp needs a final return")
    for statement in statements[:-1]:
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
        ):
            raise fail(statement, "grid_cpp supports only simple local assignments")
        bound[statement.targets[0].id] = emit(statement.value, lines)
    result = statements[-1].value
    if not isinstance(result, (ast.Tuple, ast.List)) or not 1 <= len(result.elts) <= 3:
        raise fail(statements[-1], "grid_cpp must return a 1-3 element tuple or list")
    dimensions = [emit(element, lines) for element in result.elts]
    for i, (var, kind) in enumerate(dimensions):
        if kind != "int":
            raise fail(result.elts[i], "grid_cpp dimensions must be integers")
        lines.append(f"  if (intj_grid_output({var}, &dims[{i}]) != 0) return -1;")
    return GridCode(tuple(extras), tuple(lines))
