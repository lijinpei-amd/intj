"""Direct C++ source emitter for a rendered launcher module from a `RenderKey`."""

from __future__ import annotations

from collections.abc import Mapping

from ..annotation import CanonicalAnnotation, Spec
from ..scalar_types import SCALARS, is_float, is_integer, is_pointer, narrowness
from .key import (
    BakedKernelParam,
    CacheKeyField,
    LauncherParamVariableArgument,
    RenderKey,
)

_GRID_DEFINE = {
    "dims": "INTJ_GRID_DIMS",
    "cpp": "INTJ_GRID_CPP",
    "py": "INTJ_GRID_PY",
    "object": "INTJ_GRID_OBJECT",
}
_CONTROLS_LABEL = {
    "cpp": ["grid extras"],
    "py": [],
    "object": ["grid"],
    "dims": ["grid dimensions"],
}
_BAKED_KIND = {"none": "NONE", "bool": "BOOL", "int": "I64", "float64": "FP64"}


def _c_str(value: str) -> str:
    """Returns `value` as a quoted C++ string literal."""
    out: list[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\{ord(ch):03o}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _c_comment(value: str) -> str:
    """Sanitizes `value` so it cannot terminate or break a C++ block comment."""
    return value.replace("*/", "* /").replace("\n", " ").replace("\r", " ")


def _key_acc(offset: int, width: int, expr: str) -> str:
    word, bits, shift = offset // 8, width * 8, offset % 8 * 8
    if bits == 8:
        half, hshift = ("hi", shift - 32) if shift >= 32 else ("lo", shift)
        s = f" << {hshift}" if hshift else ""
        return f"  key_{half}_{word} |= (uint32_t)(uint8_t)({expr}){s};"
    s = f" << {shift}" if shift else ""
    return f"  key_word_{word} |= (uint64_t)(uint{bits}_t)({expr}){s};"


def _type_code(ty: str | None, codes: Mapping[str, int]) -> str:
    if ty is None:
        return "INTJ_B_NONE"
    if is_pointer(ty):
        dtype = codes.get(ty)
        idx = f"st->torch.dtype_index[{dtype}]" if dtype is not None else "0"
        return f"INTJ_B_PTR({idx}, 0, 0)"
    return f"INTJ_B_{ty.upper()}"


def _type_valid(ty: str | None, d: str, codes: Mapping[str, int]) -> str:
    if ty is None:
        return f"{d}.kind == INTJ_VALUE_NONE"
    if is_pointer(ty):
        tmatch = (
            f"intj_infer_type(&{d}) == {_type_code(ty, codes)}" if ty in codes else "0"
        )
        return (
            f"({d}.kind == INTJ_VALUE_NONE || ({d}.kind == INTJ_VALUE_I64 && {d}.bits == 0)"
            f" || ({d}.kind == INTJ_VALUE_TENSOR && {tmatch}))"
        )
    s = SCALARS[ty]
    if s.kind == "bool":
        return f"{d}.kind == INTJ_VALUE_BOOL"
    if s.kind == "float":
        lim = (
            f" && (fabs(intj_as_double({d}.bits)) <= FLT_MAX || !isfinite(intj_as_double({d}.bits)))"
            if ty == "fp32"
            else ""
        )
        return f"({d}.kind == INTJ_VALUE_FP64{lim})"
    if s.kind == "signed":
        lim = (
            f" && (int64_t){d}.bits >= INT{s.bits}_MIN && (int64_t){d}.bits <= INT{s.bits}_MAX"
            if s.bits != 64
            else ""
        )
        return f"({d}.kind == INTJ_VALUE_I64{lim})"
    lim = f" && {d}.bits <= UINT{s.bits}_MAX" if s.bits != 64 else ""
    return (
        f"(({d}.kind == INTJ_VALUE_I64 || {d}.kind == INTJ_VALUE_U64) && "
        f"({d}.kind == INTJ_VALUE_U64 || (int64_t){d}.bits >= 0){lim})"
    )


def _emit_checks(
    a: CanonicalAnnotation, i: int, d: str, codes: Mapping[str, int]
) -> list[str]:
    checks: list[tuple[str, str, str]] = []
    int_kind = f"({d}.kind == INTJ_VALUE_I64 || {d}.kind == INTJ_VALUE_U64)"
    type_err = "ValueError" if a.power_of_two_or_zero else "TypeError"
    range_err = "ValueError" if a.power_of_two_or_zero else "OverflowError"
    # A Triton-typed value takes what Triton's launcher converts, a pointer type
    # included: any address, and a tensor of any dtype.
    if a.types is not None and not a.triton_typed:
        if len(a.types) == 1:
            ty = a.types[0]
            if is_integer(ty):
                checks += [
                    (int_kind, type_err, "type"),
                    (_type_valid(ty, d, codes), range_err, "range"),
                ]
            elif ty == "fp32":
                checks += [
                    (f"{d}.kind == INTJ_VALUE_FP64", "TypeError", "type"),
                    (_type_valid(ty, d, codes), "OverflowError", "range"),
                ]
            else:
                checks.append((_type_valid(ty, d, codes), "TypeError", "type"))
        elif a.kind == "constexpr":
            checks.append((f"type_{i} != 0", type_err, "type allowlist"))
        else:
            allowed = " || ".join(
                f"type_{i} == {_type_code(ty, codes)}"
                for ty in a.types
                if not is_pointer(ty) or ty in codes
            )
            checks.append((f"({allowed or '0'})", "TypeError", "type allowlist"))
    if a.power_of_two_or_zero:
        if a.types is None:
            checks.append((int_kind, "ValueError", "integer type"))
        checks.append(
            (
                f"(magnitude_{i} & (magnitude_{i} - 1)) == 0",
                "ValueError",
                "power_of_two_or_zero",
            )
        )
    if a.kind == "argument":
        fact_tests = {
            "equal_to_one": f"(!intj_integer_type(type_{i}) || {d}.bits == 1)",
            "aligned_16": (
                f"(!(type_{i} < INTJ_B_I32 || intj_integer_type(type_{i})) || ({d}.bits & 15u) == 0)"
            ),
            "pointer_range_32": (
                f"(type_{i} >= INTJ_B_I32 || ({d}.kind == INTJ_VALUE_TENSOR"
                f" ? {d}.storage_nbytes <= 2147483647LL"
                f" : ({d}.kind == INTJ_VALUE_NONE || ({d}.kind == INTJ_VALUE_I64 && {d}.bits == 0))))"
            ),
        }
        for fact, mode in a.fact_modes():
            if mode is Spec.ASSUME:
                checks.append((fact_tests[fact], "ValueError", fact))
    return [
        f"  if (INTJ_UNLIKELY(!({cond}))) {{\n"
        f"    PyErr_Format(PyExc_{err}, \"intj: argument '%s' violates {msg}\", intj_param_names[{i}]);\n"
        f"    return -1;\n"
        f"  }}"
        for cond, err, msg in checks
    ]


def _emit_param(
    p: LauncherParamVariableArgument | BakedKernelParam,
    key: RenderKey,
    codes: Mapping[str, int],
    fields: Mapping[str, CacheKeyField],
) -> list[str]:
    i = p.index
    d = f"decoded_{i}"
    a = p.annotation
    types = a.types
    constexpr = a.kind == "constexpr"
    spec_ptr_range = bool(key.spec_pointer_range)
    descriptor = fields.get("descriptor")
    if (
        not a.baked_value
        and not constexpr
        and types is None
        and not a.ptr_range
        and a.equal_to_one is Spec.RUNTIME
        and a.aligned_16 is Spec.RUNTIME
        and a.pointer_range_32 is Spec.RUNTIME
    ):
        assert isinstance(p, LauncherParamVariableArgument)
        out = [
            "  {",
            f"    uint32_t code_{i};",
            f"    if (intj_pack_auto_argument(&st->torch, args[{p.call_index}], {key.spec_pointer_range},"
            f" intj_param_names[{i}], vals, &np, &code_{i}) != 0)",
            "      return -1;",
        ]
        if descriptor is not None:
            out.append(
                "  " + _key_acc(descriptor.offset, descriptor.width, f"code_{i}")
            )
        out.append("  }")
        return out

    out: list[str] = []
    single = types[0] if types is not None and len(types) == 1 else None
    if a.baked_value:
        tag = str(a.baked_value[0])
        if tag == "float64":
            bits = f"0x{a.baked_value[1]}"
        elif tag == "int":
            bits = f"0x{int(str(a.baked_value[1])) & ((1 << 64) - 1):x}"
        else:
            bits = "0x1" if tag == "bool" and a.baked_value[1] else "0x0"
        out.append(
            f"  intj_decoded {d} = {{INTJ_VALUE_{_BAKED_KIND[tag]}, UINT64_C({bits}), 0, 0}};"
        )
    else:
        assert isinstance(p, LauncherParamVariableArgument)
        out.append(f"  intj_decoded {d};")
        typed = (
            single
            if a.triton_typed and single is not None and not is_pointer(single)
            else None
        )
        if constexpr:
            memo = (
                f"&st->bound, &st->bound.memo[{p.memo}]"
                if p.memo is not None
                else "NULL, NULL"
            )
            call = f"intj_decode_constexpr(args[{p.call_index}], intj_param_names[{i}], {memo}, &{d})"
        elif is_float(typed):
            call = f"intj_decode_typed_float(args[{p.call_index}], &{d})"
        elif typed is not None:
            call = f"intj_decode_typed_int(args[{p.call_index}], {int(typed.startswith('u'))}, &{d})"
        else:
            range_check = (a.pointer_range_32 is Spec.RUNTIME and spec_ptr_range) or (
                a.pointer_range_32 is Spec.ASSUME and key.verify_annotation
            )
            want_size = 2 if (a.ptr_range and range_check) else int(range_check)
            ptr_only = int(single is not None and is_pointer(single))
            call = (
                f"intj_decode_argument(&st->torch, args[{p.call_index}], {want_size},"
                f" {ptr_only}, intj_param_names[{i}], &{d})"
            )
        out.append(f"  if ({call} != 0)\n    return -1;")

    if constexpr and types is None:
        out.append(f"  uint32_t type_{i} = intj_constexpr_type(&{d});")
    elif constexpr and types is not None and len(types) > 1:
        out.append(f"  uint32_t type_{i} = 0;")
        for idx, ty in enumerate(sorted(types, key=narrowness)):
            prefix = "else if" if idx else "if"
            out.append(
                f"  {prefix} ({_type_valid(ty, d, codes)}) type_{i} = {_type_code(ty, codes)};"
            )
    elif types is not None and len(types) == 1:
        out.append(f"  uint32_t type_{i} = {_type_code(single, codes)};")
    else:
        out.append(f"  uint32_t type_{i} = intj_infer_type(&{d});")

    if a.power_of_two_or_zero:
        out.append(
            f"  int negative_{i} = {d}.kind == INTJ_VALUE_I64 && (int64_t){d}.bits < 0;\n"
            f"  uint64_t magnitude_{i} = negative_{i} ? -{d}.bits : {d}.bits;"
        )
    if key.verify_annotation and not a.baked_value:
        out.extend(_emit_checks(a, i, d, codes))

    out.append(f"  uint32_t code_{i} = type_{i};")
    if constexpr:
        payload = fields.get("payload")
        if payload is not None:
            val = (
                f"intj_power_of_two_or_zero(magnitude_{i}, negative_{i})"
                if a.power_of_two_or_zero
                else f"{d}.bits"
            )
            out.append(_key_acc(payload.offset, payload.width, val))
    else:
        if a.equal_to_one is not Spec.NEVER:
            val_test = f" && {d}.bits == 1" if a.equal_to_one is Spec.RUNTIME else ""
            out.append(
                f"  if (intj_integer_type(type_{i}){val_test}) {{\n"
                f"    code_{i} = INTJ_B_ONE;\n"
                f"  }} else"
            )
        out.append("  {")
        if a.aligned_16 is Spec.RUNTIME:
            facts = (
                f" && intj_has_facts(&{d})"
                if types is not None and len(types) == 1
                else ""
            )
            out.append(
                f"    if (({d}.bits & 15u) == 0{facts}) {{\n"
                f"      if (type_{i} < INTJ_B_I32) code_{i} |= 2u;\n"
                f"      else if (intj_integer_type(type_{i})) code_{i} |= 1u;\n"
                f"    }}"
            )
        if a.pointer_range_32 is Spec.RUNTIME and spec_ptr_range:
            out.append(
                f"    if (type_{i} < INTJ_B_I32 && {d}.kind == INTJ_VALUE_TENSOR &&"
                f" {d}.storage_nbytes <= 2147483647LL)\n"
                f"      code_{i} |= 1u;"
            )
        out.append(
            f"    if (type_{i} != INTJ_B_NONE)\n"
            f"      vals[np++] = intj_pack_value({d}.bits, type_{i});\n"
            f"  }}"
        )
    if descriptor is not None:
        out.append(_key_acc(descriptor.offset, descriptor.width, f"code_{i}"))
    return out


def render(key: RenderKey) -> str:
    """Returns the C++ source of the module for `key`."""
    grid = key.grid
    grid_count = grid.count
    codes: dict[str, int] = {}
    for name, code in key.pointer_types:
        codes.setdefault(name, code)

    entries: list[
        tuple[
            int, str, str, int, LauncherParamVariableArgument | BakedKernelParam | None
        ]
    ] = sorted(
        [
            *(
                (p.index, p.name, "INTJ_GRID_SRC_KARG", p.call_index, p)
                for p in key.variable_args
            ),
            *(
                (
                    p.index,
                    p.name,
                    "INTJ_GRID_SRC_HIDDEN",
                    h,
                    p if p.annotation.kind != "constexpr" else None,
                )
                for h, p in enumerate(key.baked_params)
            ),
            *(
                (opt.kernel_param_index, opt.name, "INTJ_GRID_SRC_DYN", d, None)
                for d, opt in enumerate(key.dynamic_options)
                if opt.kernel_param_index is not None
            ),
        ],
        key=lambda e: e[0],
    )
    grid_controls = (
        list(grid.code.extras)
        if grid.mode == "cpp" and grid.code
        else ["grid"]
        if grid.mode == "object"
        else [f"grid_{'xyz'[i]}" for i in range(grid_count)]
        if grid.mode == "dims"
        else []
    )
    launch_sig = ", ".join(
        [
            "device",
            "stream",
            *grid_controls,
            *(opt.name for opt in key.dynamic_options),
            *(p.name for p in key.variable_args),
        ]
    )
    controls_doc = ", ".join(["device", "stream", *_CONTROLS_LABEL[grid.mode]])
    ndebug = "#ifndef NDEBUG\n#define NDEBUG\n#endif" if key.ndebug else "#undef NDEBUG"
    pv = key.python_version
    nmemo = sum(p.memo is not None for p in key.variable_args) + len(
        key.dynamic_options
    )
    nslots = max(
        sum(
            p.annotation.kind != "constexpr"
            for p in (*key.variable_args, *key.baked_params)
        ),
        1,
    )
    ret_compiled = "#define INTJ_RETURN_COMPILED 1\n" if key.return_compiled else ""
    out = [
        f"""/* Generated by intj for {_c_comment(key.kernel_repr)} -- do not edit.
 *
 * launch({_c_comment(launch_sig)})
 */
#define PY_SSIZE_T_CLEAN
{ndebug}
#include <Python.h>
#if PY_MAJOR_VERSION != {pv[0]} || PY_MINOR_VERSION != {pv[1]} || PY_MICRO_VERSION != {pv[2]}
#error "intj: compiling against the headers of a different CPython than the one running intj"
#endif
#if defined(Py_GIL_DISABLED) != {int(key.free_threaded)}
#error "intj: compiling against headers of the wrong GIL build"
#endif
#define INTJ_MODULE_NAME {_c_str(key.module_name)}
#define INTJ_KERNEL_REPR {_c_str(key.kernel_repr)}
#define INTJ_DRIVER_PATH {_c_str(key.driver_path)}
#define INTJ_LAUNCH_SYMBOL {_c_str(key.launch_symbol)}
#define INTJ_ERROR_SYMBOL {_c_str(key.error_symbol)}
#define INTJ_ERROR_STYLE_RETURN {int(key.error_style == "return")}
#define INTJ_NMEMO {nmemo}
#define INTJ_NWORDS {key.spec_key.nwords}
#define INTJ_NPARAMS {len(key.variable_args)}
#define INTJ_NDYN {len(key.dynamic_options)}
#define INTJ_NSLOTS {nslots}
#define INTJ_NCONTROLS {2 + grid_count}
#define INTJ_CONTROLS_DOC {_c_str(controls_doc)}
#define INTJ_GRID_COUNT {grid_count}
#define INTJ_NHIDDEN {len(key.baked_params)}
{ret_compiled}#define {_GRID_DEFINE[grid.mode]} 1
#include "intj_runtime.h"
static const char *const intj_param_names[] = {{""",
        *(f"    {_c_str(name)}," for _, name, _, _, _ in entries),
        "    NULL};",
    ]
    if grid.mode == "py":
        out += [
            "static const intj_grid_py_entry intj_grid_py_map[] = {",
            *(f"    {{{src}, {slot}}}," for _, _, src, slot, _ in entries),
            "    {INTJ_GRID_SRC_END, 0}};",
        ]

    out += [
        "static INTJ_ALWAYS_INLINE int intj_pack(intj_state *st, PyObject *const *dyn,\n"
        "                                       PyObject *const *args, uint64_t *key,\n"
        "                                       uint64_t *vals, int *nparams, uint32_t device) {\n"
        "  (void)st; (void)dyn; (void)args; (void)vals;",
        *(
            f"  uint64_t key_word_{w} = 0;\n  uint32_t key_lo_{w} = 0, key_hi_{w} = 0;"
            for w in range(key.spec_key.nwords)
        ),
        "  int np = 0;",
    ]
    for _, _, _, _, param in entries:
        if param is not None:
            fields = (
                key.spec_key.field_map(param.index)
                if isinstance(param, LauncherParamVariableArgument)
                else {}
            )
            out.extend(_emit_param(param, key, codes, fields))

    for j, opt in enumerate(key.dynamic_options):
        dfields = key.spec_key.field_map(-1 - j)
        kind_f, val_f = dfields.get("exact_kind"), dfields.get("exact")
        body = (
            f"  {_key_acc(kind_f.offset, kind_f.width, 'dv.kind')}\n"
            f"  {_key_acc(val_f.offset, val_f.width, 'dv.bits')}"
            if kind_f is not None and val_f is not None
            else "    (void)dv;"
        )
        out.append(
            f"  {{\n    intj_decoded dv;\n"
            f"    if (intj_decode_constexpr(dyn[{j}], {_c_str(opt.name)}, &st->bound, &st->bound.memo[{opt.memo}], &dv) != 0)\n"
            f"      return -1;\n{body}\n  }}"
        )

    out.append(_key_acc(key.spec_key.device_offset, 1, "device"))
    for w in range(key.spec_key.nwords):
        out.append(
            f"  key_word_{w} |= (uint64_t)key_lo_{w} | ((uint64_t)key_hi_{w} << 32);\n"
            f"  intj_key_store64(key + {w}, key_word_{w});"
        )
    out.append("  *nparams = np;\n  return 0;\n}")
    if grid.mode == "cpp" and grid.code is not None:
        out += [
            "static int intj_eval_grid(PyObject *const *args, uint32_t dims[3]) {",
            *grid.code.body,
            "  return 0;\n}",
        ]
    out.append(
        '#include "intj_module_body.h"\n'
        f"PyMODINIT_FUNC PyInit_{key.module_name}(void) {{\n"
        "  return PyModuleDef_Init(&intj_module);\n}"
    )
    return "\n".join(out) + "\n"
