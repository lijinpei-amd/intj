# Reading tensors and scalars

Every generated module is C++, compiled against the running interpreter's
`Python.h` and torch's C++ headers. It reads a tensor's data pointer, dtype and
storage size from torch's `TensorImpl` and `StorageImpl` fields, at offsets the
compiler takes from those headers, through `runtime/intj_thpvariable.h`'s
declaration of `THPVariable`, which `python -m intj.tools.cpp_detect` checks
against torch's own. CPython ints and floats are read through `PY_VERSION_HEX`
branches in `cpython_abi.h`. The module is keyed on the full torch version, so
a torch upgrade rebuilds it.

# Specialization

`intj/render/plan.py` lays out the spec key and `intj/compiler.py` derives the compiler
input. They share the invariant "same intj spec key ⟹ same triton specialization".

| Term | Definition |
| --- | --- |
| spec key | The bytes a launch looks its compiled kernel up by: the key fields of the parameters and dynamic values, then the device byte. |
| key field | One piece of the spec key: a parameter's `descriptor` (type and facts) or `payload` (a constexpr's value), or a dynamic value's `exact_kind`/`exact`. |
| call layout | Where each parameter sits in the public call (`call_index`, None when baked or passed with the dynamic values) and which take objects (`memo`). Places no key field. |
| key layout | Where every key field sits in the spec key, widest first, and how many 64-bit words the key takes. |
| compiler input | What Triton is given for one call: signature, constants and attrs. The key must never be coarser than it. |
| scalar type name | Triton's canonical name for a scalar (`u1`, `i8`..`u64`, `fp32`, `fp64`); a pointer's is `*` plus its element's. `intj/scalar_types.py` holds their kinds and widths. |
| narrowness | The order a union's types are tried in, narrowest first, so a value keys as the first type it fits. `fp32` and pointers sort first, as width 0. |

# Compiling a miss

| Term | Definition |
| --- | --- |
| record | What a miss returns for C to cache and launch: `(function, block_dim, shared, nparams[, compiled])`. |
| kernel compiler | `intj/compiler.py`'s `KernelCompiler`: turns a miss into a record, compiling each identity once per device through Triton. |
| compile override | A launcher's replacement for its kernel compiler's misses (`override_compile`), for tests and benchmarks. |

# Compile options

`intj/compiler.py` holds where a compile's options come from and how
they merge.

| Term | Definition |
| --- | --- |
| base options | The launcher's `options=`, used as defaults for every compile and as baked values for matching `tl.constexpr` parameters without an explicit baked annotation. |
| overlay | What one call sets over the base: parameter-fed and dynamic values. Validation keeps their names disjoint. |
| knob | A Triton knob that sets a compile option (`KNOBS`). `debug` is ORed in; the others overwrite. Applied after the overlay. |
| parameter-fed option | A `tl.constexpr` parameter named like a compile option. Its value also sets that option. |

# Building a launcher

| Term | Definition |
| --- | --- |
| render plan | `intj/render/plan.py`'s `RenderPlan`, which holds the data checked without a GPU. `check()` computes and discards it. A first call computes it and builds from it. |
| grid mode | How a launcher's calls give the grid: `object` (one grid argument), `dims` (`grid_arg_num` ints), `cpp` (`grid_cpp`) or `py` (`grid_py`). |
