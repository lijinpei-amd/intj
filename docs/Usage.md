# INTJ usage

## `make_launcher`

```python
from intj import RUNTIME, make_launcher

launcher = make_launcher(
    jit_func,              # a @triton.jit function, positional; omit it for a decorator
    # every argument below is keyword-only
    options=None,          # triton compile options, e.g. {"num_warps": 8}
    dynamic_options=(),    # compile options / knobs.<group>.<name> passed per call
    grid_arg_num=None,     # 1, 2, or 3 separate grid dimensions
    grid_cpp=None,         # annotated def compiled into the extension
    grid_py=None,          # Python callback evaluated on each launch
    annotations=None,      # parameter name -> Arg
    spec_default=RUNTIME,  # a fact's behavior when nothing else decides it: RUNTIME or NEVER
    no_gpu=False,          # host decode/cache path, without GPU work
    verify_annotation=False,
    return_compiled=False, # return the cached Triton CompiledKernel
    assume_constant_globals=False, # accept kernels reading globals
    ndebug=True,           # compile the module with NDEBUG (asserts off)
    delayed=None,          # () -> more of these keywords, replacing them, run on first use
)
```

`make_launcher` always returns a launcher. Calling it launches the kernel,
with positional arguments only, in this order: `device`, `stream`, the grid
controls, the `dynamic_options` values, then the kernel's public parameters.
The grid option picks the grid controls:

```python
launcher(device, stream, gx[, gy[, gz]], *dynamic_options, *kernel_args)  # grid_arg_num=1, 2 or 3
launcher(device, stream, *grid_cpp_args, *dynamic_options, *kernel_args)  # grid_cpp=grid_fn: grid_fn's keyword-only inputs
launcher(device, stream, *dynamic_options, *kernel_args)                  # grid_py=grid_fn: grid_fn(meta) returns the grid
```

It returns None, or with [`return_compiled=True`](#return_compiled) the
cached Triton `CompiledKernel`.

The launcher is a C function whose `__self__` is an `intj.launcher.Launcher`
with these members:

```python
k = launcher.__self__
k.options                             # the MakeLauncherOption; once built, the resolved one (delayed=None)
k.check()                             # run every check the first call would; builds nothing
k.build()                             # build now if not yet built; returns the rendered module
k.replace_delayed(fn)                 # new launcher whose delayed is fn (None drops it)
k.chain_delayed(fn)                   # new launcher running fn after delayed; fn's keywords win
k.resolve_delayed()                   # new launcher with delayed called now and applied
k.spec_key(device, *dynamic_options, *kernel_args)  # debug: (key bytes, nparams); builds first
```

The methods returning a new launcher return it unbuilt. They raise
`TypeError` only for a `replace_delayed` or `chain_delayed` argument that is
not callable; the new launcher's `check()` or first call validates the rest.
Each has an in-place twin with a leading underscore (`_replace_delayed()`, ...)
that edits this launcher instead and raises `RuntimeError` once it is built,
except `_resolve_delayed()`, which then does nothing: a built launcher has no
`delayed` left. Call `make_launcher` once, outside any hot loop.

### Device and stream

A call starts with `device`, a device index in `[0, 256)`
(`torch.cuda.current_device()`), and `stream`, the raw stream handle
(`torch.cuda.current_stream().cuda_stream`). Each device gets its own keys, so
one launcher serves every device.

### Kernel grid

Choose at most one grid option; the grid controls follow `stream`:

- none: one `grid` argument, an `int` or a 1–3 element tuple/list.
- `grid_arg_num=1`, `2` or `3`: that many separate int arguments.
- `grid_cpp=grid_fn`: an annotated `def` compiled into the extension. Its
  positional parameters read the same-name kernel arguments; its keyword-only
  parameters are extra call arguments.
- `grid_py=grid_fn`: a Python callable given a `meta` dict of the kernel's
  arguments on every launch.

Dimensions are exact ints in `[0, 2**32)`; omitted ones are 1, and a
zero-volume grid skips the launch. The grid is not part of the kernel's
specialization key. See
[Grid functions](#grid-functions-grid_cpp-and-grid_py).

### Options passing

Compile options reach a compile in three ways:

- `options={"num_warps": 8, ...}`: fixed for the launcher and part of its
  module identity.
- `dynamic_options=("num_warps", "knobs.runtime.debug", ...)`: one value per
  name in each call, right after the grid controls, keyed. A name is a compile
  option or a Triton knob path.
- a `tl.constexpr` parameter named like an option (`num_warps: tl.constexpr`):
  its value sets the option too. Pass it as a kernel argument, fix it with
  `options={"num_warps": 8}` (which bakes it), or name it in `dynamic_options`
  (its value then moves from the kernel arguments to the dynamic values). Any
  other `tl.constexpr` parameter in `options=` or `dynamic_options` is refused
  on the first call, as an unknown compile option; a runtime parameter in
  `dynamic_options` is refused at `check()`.

`options` refuses `device`, `stream`, `device_type` and `warp_size`, and is
canonicalized through the backend's `parse_options`, so spellings that mean the
same (`{}` and `{"num_warps": 4}` on AMD) share one module. An explicit `debug`
option overrides the kernel's debug default; Triton's runtime debug knob can
still enable it.

[`delayed`](#delayed-options-delayed) can return any of these keywords when
they need the GPU to compute. Undeclared knobs that feed options (`debug`, `instrumentation_mode`, fpsan
casts) are read once, at the first call, and fixed for the launcher; other
cache-invalidating knobs are not keyed (see `TODO.md`). See
[Per-call compile options and knobs](#per-call-compile-options-and-knobs-dynamic_options).

### Argument passing

The kernel's parameters come last in a call, positionally, in declaration
order, constexprs included. Keywords and parameter defaults are not supported:
pass a defaulted parameter too, or bake it. A parameter leaves the call when it
is:

- baked: `annotations={"BLOCK": Arg(value=128)}` fixes the value in the
  module, as does `options=` for a `tl.constexpr` parameter named like a
  compile option.
- a dynamic option: a `tl.constexpr` parameter named like a compile option and
  listed in `dynamic_options` is passed with the dynamic values instead.

Each value is decoded and keyed as Triton would specialize it. See
[Argument annotations](#argument-annotations).

### Delayed options: `delayed`

Some `make_launcher` arguments depend on the GPU (a backend-dependent
`num_warps`, say), but the decorator runs when its module is imported, where
you usually do not want to query the GPU. `delayed` defers evaluating them to
the launcher's first call: it takes a function of no arguments returning those
`make_launcher` keywords.

```python
@make_launcher(delayed=lambda: {"options": {"num_warps": pick_warps()}})
@triton.jit
def k(...): ...
```

It may return any keyword but `jit_func` and `delayed`, `dynamic_options` and
the grid options included. Each one it returns replaces the explicit one whole
(a returned `options` dict is not merged into the decorator's), entering
module identity the same way.

Each launcher calls it on its first call (`check()` calls it too, storing
nothing); once built, `launcher.__self__.options` holds the result, with
`delayed=None`. A result that is not a mapping of `make_launcher` keywords
raises `TypeError`. It may call or check another launcher, waiting if another
thread is building that one; calling or checking the launcher being built, or
a wait that would deadlock (two builds each waiting on the other), raises
`RuntimeError`.

`replace_delayed(fn)` swaps it, `chain_delayed(fn)` runs `fn` after it with
`fn`'s keywords winning, and `resolve_delayed()` calls it now; each returns a
new, unbuilt launcher.

### Other keywords

#### `annotations` and `spec_default`

`annotations` maps parameter names to `Arg`s: types, specialization facts and
baked values. `spec_default` is the behavior of every fact nothing else
decides: `RUNTIME` (the default) or `NEVER`. See
[Argument annotations](#argument-annotations).

#### `no_gpu`

`no_gpu=True` renders and times host decoding and cache lookup without a GPU
target or driver: the call keeps its shape, but it builds for
`intj.backend.HostBackend`, a fake driver whose launch does nothing. It accepts
only default compile options, and refuses `dynamic_options` and
`return_compiled`.

#### `verify_annotation`

With `verify_annotation=True`, intj checks declared types, ranges, and assumed
facts before a cold or hot lookup. With verification off, declarations are
promises, but call shape, value categories, null handling, and address width
remain checked. A false promise can select the wrong cached binary.
`RANGE32` means the entire underlying storage is at most 2**31 - 1
bytes, not just a tensor view.

#### `return_compiled`

`return_compiled=True` makes a call return the cached Triton `CompiledKernel`,
the same object for every call of one specialization. A zero-volume grid then
still compiles or finds the kernel but does not dispatch it. It needs GPU mode.

#### `assume_constant_globals`

`assume_constant_globals=True` accepts a kernel that reads global variables
(`X = tl.constexpr(...)`, or a plain value a `constexpr_function` reads),
which is refused by default. It is a caller promise: **those globals never
change after the kernel is first hashed** (at `check()`, the first time
Triton computes its `cache_key`). Their values then become part of the
module's identity, so two values never share a module, and a launch never
reads them again -- no hit-path cost. Changing one afterwards is unsupported
and **not detected**: the launcher keeps launching what it built, and a later
cache miss compiles with the new value under the old identity. Triton raises
instead, on every launch. Values must be `tl.constexpr` wrappers, `int`,
`float`, `bool`, `str`, `None`, `tl.dtype`, enum members (Gluon's
`PropagateNan.ALL`), classes, or tuples of these; anything else raises
`UnsupportedKernel` naming the global and its type. Globals that only the
compile can see are checked when it runs, before Triton's disk lookup, under
the same rules and in the compile's identity. That covers the globals of a
function reached through `getattr`, a local alias or an argument, and a module
attribute read through `getattr` or an alias.

A class global (a `NamedTuple` the kernel constructs, a Gluon layout class such as
`AMDWMMALayout`) is keyed by `module.qualname`, like a called `@triton.jit`
function; the kernel's source is already in the key. Replacing the class under the
same name is not detected, so each launcher emits an `intj.ClassGlobalWarning`
(a `RuntimeWarning`) on every `check()` and again at its build, naming the classes;
launches never warn.
Silence it with
`warnings.filterwarnings("ignore", category=intj.ClassGlobalWarning)` or
`-W ignore::intj.ClassGlobalWarning`. A plain global is not in Triton's own compile-cache key,
so Triton hands two kernels that differ only in one the same binary. intj keeps
them in separate modules, and gives each compile an identity of its own that
holds the values (see [Where they go](#where-they-go)), so each value gets its
own binary.

#### `ndebug`

`ndebug=True`, the default, defines `NDEBUG` at the top of the rendered source,
so `assert()` in CPython's headers and intj's runtime is compiled out: the
module checks its inputs explicitly. `ndebug=False` undefines it, so
those assertions abort the process if a launch breaks one; it is a debugging
aid, and builds a separate module.

### Build on first call

To avoid unnecessary work at module import time, `make_launcher` records its
keywords, as a `MakeLauncherOption`, and checks nothing about the kernel; it
touches no GPU and imports no torch. Its first call in a process also imports
triton and loads `_intj_launcher_base`, the kernel-free C base every launcher
uses, compiling it with the host C compiler unless cached. The launcher is
only built when first called: it calls `delayed`, validates arguments and
annotations, lowers `grid_cpp`, renders
the launcher source code from a Jinja template, and builds it. The module is C++,
compiled against torch's headers, so a build needs a C++ compiler (`$CXX`, else
the `g++` or `clang++` Triton finds) and a torch that ships its C++ headers
(every torch wheel does); without either, `check()` and the first call raise
`UnsupportedKernel` naming what is missing. A torch upgrade rebuilds every
module. Then the launcher is used to cache and launch kernels.

To run the same checks the launcher build would, without building, call
`launcher.__self__.check()`.

### Per-call compile options and knobs: `dynamic_options`

To pass `CUDAOptions`/`HIPOptions` fields per call, declare them in
`dynamic_options` and pass their values as launcher arguments. The kernel is
keyed on these values, so each combination of them selects its own compiled
kernel:

```python
@intj.make_launcher(dynamic_options=("num_warps", "num_stages"))
@triton.jit
def k(x, out, n, BLOCK: tl.constexpr): ...

k(device, stream, grid, 4, 2, x, out, n, 128)   # num_warps=4, num_stages=2
k(device, stream, grid, 8, 3, x, out, n, 128)   # another kernel: 8 warps, 3 stages
```

`dynamic_options` also accepts Triton knobs (`knobs.<group>.<name>`). Ideally
only `CUDAOptions`/`HIPOptions` would affect compilation, and knobs would only
change those options' defaults. But Triton reads some knobs directly in its
compilation pipeline, bypassing the options, so a knob can matter on its own.
Knobs are process-wide and intj never changes them: a knob in
`dynamic_options` only changes the kernel key, so keep the knob's value and the
argument you pass consistent.

```python
@intj.make_launcher(dynamic_options=("knobs.runtime.debug",))
@triton.jit
def k(x, out, n, BLOCK: tl.constexpr): ...

triton.knobs.runtime.debug = True                 # set the knob through Triton
k(device, stream, grid, True, x, out, n, 128)     # and pass the same value
```

Refused at `check()`: an unknown knob path, a repeated name, a name also in
`options=` (for a knob, the option it feeds), `device`, `stream`,
`device_type`, `warp_size`, `instrumentation_mode` and
`fpsan_homomorphic_casts` (a knob overwrites each: declare its knob path
instead), and `no_gpu=True`.
An unknown compile option is refused on the first call. A `tl.constexpr`
option parameter named here is keyed exactly, takes no annotation but
`tl.constexpr`, and cannot also be baked.

### Grid functions: `grid_cpp` and `grid_py`

Triton supports computing the grid with a lambda, which can read the runtime
arguments and `tl.constexpr` values. But calling a Python function on every
launch adds overhead. `grid_cpp` instead compiles the grid function to C, whose
source is copied into the launcher. Only limited syntax is supported; if you
need syntax intj does not support yet, contact the maintainers or vibe-code it
yourself.

```python
# kernel parameters: (out, n, BLOCK)
def grid(n: int, BLOCK: int, *, cap: int):
    return (min(cap, triton.cdiv(n, BLOCK)),)

launcher = make_launcher(kernel, grid_cpp=grid)
launcher(device, stream, cap, out, n, BLOCK)
```

The function is an undecorated `def` (not a lambda) whose parameters are all
annotated `int` or `bool`. Positional parameters read the same-name kernel
values; keyword-only ones are extra call arguments, right after `stream`. It may use int/bool literals and names, local assignments,
unary `+`/`-`, `+ - * //`, `triton.cdiv`, two-argument `min` and conditional
expressions, and must return a literal tuple/list of 1–3 ints.

As a fallback, `grid_py` takes a Python function, given a `meta` dict of every
kernel parameter by name, but it has that launch-time overhead:

```python
launcher = make_launcher(
    kernel,
    grid_py=lambda meta: (triton.cdiv(meta["n"], meta["BLOCK"]),),
)
launcher(device, stream, out, n, BLOCK)
```

## Argument annotations

```python
from intj import Arg, RUNTIME, ASSUME, NEVER, ONE, DIV16, RANGE32

make_launcher(
    kernel,
    spec_default=RUNTIME,
    annotations={
        "x": Arg(type=tl.pointer_type(tl.float16), spec={DIV16: ASSUME}, ptr_range=True),
        "n": Arg(spec={ONE: NEVER}),
        "BLOCK": Arg(value=128),
    },
)
```

### Where they go

intj annotations go only in `annotations=`, one `Arg` per parameter name. An
`Arg`, or `None`, written in the kernel signature raises `UnsupportedKernel`
at `check()`. The signature keeps Triton's meaning:

| written | means |
|---|---|
| `tl.constexpr` | a constexpr parameter |
| a type Triton recognizes (`n: int`, `tl.int64`, `"tl.int64"`, `x: tl.pointer_type(...)`, ...) | a Triton-typed parameter: see [Triton-typed parameters](#triton-typed-parameters) |
| `torch.Tensor`, `tl.tensor`, `... \| None`, quoted or not | nothing: ignored, as Triton ignores them |
| `typing.Optional[...]`, `typing.Union[...]`, unquoted, directly or through an alias (`Hint = Optional[torch.Tensor]`) | `UnsupportedKernel` at `check()`: Triton's own walk refuses them; write `torch.Tensor \| None` |
| anything else | `ValueError` at `check()` |

intj compiles each function as written, so a hint means to intj what it means
to Triton. A hint written through a global name (`from torch import Tensor`,
then `x: Tensor`) is a global Triton's code generator cannot read: it is refused
as above, like any other global. The typing forms are refused on the kernel and
on each `@triton.jit` function it calls by name, module attribute or closure:
`check()` walks those and refuses their globals as above. A function reached any
other way (`getattr(...)`, a local alias, a JIT function passed as an argument)
is compiled as Triton compiles it. Its check happens at the first compile,
before Triton looks in its disk cache:
- Triton's own walk runs on a copy, so an `Optional[...]` or `Union[...]` hint
  on it fails, as in Triton.
- Its globals meet the policy of
  [`assume_constant_globals`](#assume_constant_globals): refused by default, keyed
  under the promise.

The same compile-time check covers module data the walk cannot see. That
includes each invocation of `getattr` or `hasattr` on a module, however the
function was reached (`from builtins import getattr`, `cfg.GET = getattr`, the
result of another `getattr`), and `local: tl.constexpr = cfg` then `local.G`.
The kernel itself sees the real builtins, as in Triton. Each module object,
attribute and operation is checked on its own, even if two modules share a
name. One classification holds for a dot, a builtin and a default alike:
- A datum (a number, string, tuple, dtype, `None`, ...) is refused by default:
  a direct `cfg.G` at `check()`, any other read when it compiles. Under
  [`assume_constant_globals`](#assume_constant_globals) it is keyed.
- A function or class a module attribute selects (`cfg.OP = tl.exp`,
  `cfg.K = SomeClass`) is keyed, not refused.
- A default may read anything, as Triton allows: `n=cfg.G` and
  `n=getattr(cfg, "G")` both work.
- A `triton.constexpr_function` runs as plain Python. A dynamic read in it is
  refused at `check()` by default and keyed under the promise. Names resolve
  with Python's own scopes (comprehensions, `global`, `nonlocal` and closure
  cells included), so `lookup = getattr; lookup(cfg, "G")` is a read, as are
  `getattr(tl, "G")` where `tl` is a local or a parameter, `vars(...)`,
  `x.__dict__`, and a call through a callee it cannot resolve (a parameter, a
  subscript, a name one of whose bindings is unknown). A method of a value
  (`n.bit_length()`) is the value's own and is not. `getattr`/`hasattr` on
  Triton's own module object, however aliased, is not a read, even if the
  alias is rebound to an ordinary builtin (`reader = min`); a module merely
  named like Triton's is.

A compile keeps Triton's identity, and shares Triton's binary, only when its
frontend read nothing Triton's key leaves out. Otherwise it gets an identity of
intj's own that hashes the IR the frontend built, so each call binding,
`noinline` setting and baked value gets its own binary in Triton's disk cache.
Triton's key leaves out:
- a function reached as above, or any `tl.constexpr` JIT function with
  `noinline`;
- a JIT function used other than by calling it (compared, read, passed on),
  whether a constant, a global, a closure or a module attribute holds it;
- any global under the promise;
- a module attribute; a global name holding a function, class or datum; a
  `getattr` or `hasattr` on a module; a call to a Python function; a dynamic
  read in a constexpr function;
- a callee default written as an expression that does not name Triton.

On a hit under Triton's identity, intj uses the binary only if MLIR's parser
reads the frontend IR Triton recorded with it (`<name>.source`) as the IR intj's
frontend built, printed without locations. A missing or unreadable record counts
as different. Otherwise intj compiles the IR it built, once, under its own
identity.

Known limitations:
- **Triton's disk cache groups.** Triton's key does not tell some inputs apart,
  such as the constexprs `7` and `"7"`, and Triton writes a cache group file by
  file. intj compares the frontend IR a group records, not which compile wrote
  the binary beside it, so it can load another compile's binary:
  - from concurrent writers under one key (native Triton or intj, in any mix),
    which can leave one compile's frontend IR beside another's binary;
  - from a writer interrupted after it recorded its frontend IR, which leaves
    that IR beside the binary an earlier compile stored.

  Native Triton checks no record: after intj compiled `"7"`, a native compile
  with `7` loads that binary, as it does after a native compile with `"7"`. An
  intj reader of a complete group from other IR compiles its own. A private
  `TRITON_CACHE_DIR` avoids all three cases.
- **Reads intj cannot resolve statically.** The checks above follow names,
  module attributes and `getattr`/`hasattr` calls codegen makes, and the names a
  `triton.constexpr_function` uses. A read they cannot see is neither refused
  nor keyed: a method called through a container
  (`owners[0].getattr(cfg, "G")`), an accessor reached through a value or an
  alias the checks cannot resolve, and introspection (`sys._getframe`,
  `inspect`) behind such a call. Keep such state in arguments, or promise it
  never changes with
  [`assume_constant_globals`](#assume_constant_globals).

A `@triton.jit` function passed as a `tl.constexpr` keys the launcher by its
object: two functions with one source (different bound defaults, or one a
kernel compares by identity) are two specializations.

### `Arg`

Every field is optional and keyword-only. The signature decides the kind; a
field given for the other kind raises `ValueError` at `check()`:

| field | of | meaning |
|---|---|---|
| `type` | both | one dtype, or a tuple allowlist such as `INT_TYPES` (`tl.int32`, `tl.int64`, `tl.uint64`) or `FLOAT_TYPES` (`tl.float32`). Omitted keeps Triton's inference. On a runtime parameter it checks the inferred type; on a constexpr it picks the narrowest type that fits, then the name. Neither converts the value. Refused on a Triton-typed parameter. |
| `spec` | runtime | a mapping of fact to behavior: see [Specialization facts](#specialization-facts) |
| `value` | both | bakes the value into the module and removes the parameter from the call |
| `ptr_range` | runtime pointer | reads a tensor's `ptr_range()` as Triton does: see [Pointer range](#pointer-range-ptr_rangetrue) |
| `power_of_two_or_zero` | constexpr | keys an integer in one byte: 0 is 0, `2**k` is `k+1`, `-2**k` is `0x80 \| (k+1)`. Other values are refused under `verify_annotation`, else may share a binary. |

### Types

`type=` takes one of these dtypes, or a tuple of them as an allowlist:

| dtype | runtime | constexpr |
|---|---|---|
| `tl.int1` (keyed as `u1`) | yes | yes |
| signed and unsigned 8 to 64-bit integers | yes | yes |
| `tl.float32` | yes | no |
| `tl.float64` | yes | yes |
| `tl.pointer_type(element_dtype)`, for supported tensor dtypes | yes; `None` or 0 is null | no |
| `None` | a per-call `None` | a fixed `None`, adding no key |

An omitted `type` is not `None`: an untyped `None` is a constexpr, as in
Triton. A bare constexpr keeps Triton's Python value; a typed one checks that
the value fits.

A pointer type keeps the facts Triton gives the value itself, as its binder
does for `x: tl.pointer_type(...)`: a tensor's data pointer can be aligned and
its storage under 2 GiB, an int address can only be aligned, and `None` or a
bool has neither. What Triton's launcher refuses as an address is refused
whether or not `verify_annotation` is on: a float raises `TypeError` and a
negative int `OverflowError`. Under `verify_annotation=True`,
`Arg(type=tl.pointer_type(...))` also refuses a nonzero int and a tensor
of another dtype; a Triton annotation does not (see below).

A baked `Arg(value=...)` is checked as `verify_annotation` checks a
passed value: against one declared type, range included, so
`type=tl.float32, value=1e39` is refused; else against the type Triton infers,
which a union must list, and where any float is an fp32.

### Triton-typed parameters

A parameter Triton types (`n: tl.int64`, `n: int`, `x: tl.pointer_type(...)`)
takes its signature type from the annotation, not from the value. Its values
convert as Triton's launcher converts them: `3` into a `float` is `3.0`;
`2.5` into an `int` raises `TypeError`; beyond 64 bits raises
`OverflowError`; narrower integers truncate; a pointer takes a tensor of any
dtype, `None` or a non-negative int address; a signed integer takes what has
`__index__`. `verify_annotation` adds no check. The type decides what the
kernel computes, so:

- `Arg(type=...)` raises `ValueError` at `check()`.
- `ONE` is `NEVER`; a `spec` entry setting it to `RUNTIME` or `ASSUME`
  raises `ValueError`. Triton never folds a typed 1: folded, `n` would become
  a constant Triton types as `int32`, so `tl.program_id(0) * n` would compute
  in 32 bits.
- `DIV16` and `RANGE32` resolve as below: they change no type.
- A typed float or bool gets no fact.

### Specialization facts

A **fact** is one property Triton compiles differently; no other value can
be one:

| fact | holds when | applies to | compiles as |
|---|---|---|---|
| `ONE` | the value is 1 | integers | a constexpr 1 |
| `DIV16` | the value or data pointer is a multiple of 16 | integers, pointers | `tt.divisibility = 16` |
| `RANGE32` | the tensor's storage is under 2 GiB | pointers (keyed on AMD) | `tt.pointer_range = 32` |

Each (argument, fact) has one behavior, an `intj.annotation.Spec` exported
as three constants:

| behavior | compiled in | keyed |
|---|---|---|
| `RUNTIME` | when the call's value has it | yes |
| `ASSUME` | always; a promise unless `verify_annotation=True` | no |
| `NEVER` | never | no |

Each fact of a runtime parameter resolves on its own:

1. Triton's `do_not_specialize` fixes all three facts at `NEVER`,
   `do_not_specialize_on_alignment` fixes `DIV16`, and a Triton type fixes
   `ONE`. A `spec` entry setting a fixed fact to `RUNTIME` or `ASSUME` raises
   `ValueError` at `check()`; `NEVER` agrees.
2. Otherwise, the fact's `spec` entry.
3. Otherwise, `spec_default`: `RUNTIME`, the default, or `NEVER`. `ASSUME`
   raises `ValueError` at `check()`: it would compile every integer as the
   constant 1.

`spec_default` fills only facts the type can hold. A fact the declared,
baked or Triton type cannot hold is `NEVER` whatever `spec_default` is:
`ONE` on a pointer, `RANGE32` on an integer, any fact on a float, a bool,
`None` or a constexpr. A `spec` entry naming such a fact raises `ValueError`
at `check()`.

Without a declared or Triton type, a parameter may be an integer or a
pointer, so it holds all three facts. An allowlist holds a fact if one of its
types does. Assuming both `ONE` and `DIV16` on an integer is refused. A baked
integer's `RUNTIME` facts resolve from its value, as Triton specializes a
passed one.

```python
@triton.jit(do_not_specialize_on_alignment=["x"])
def k(x, n): ...

make_launcher(k, annotations={"x": Arg(spec={RANGE32: ASSUME})})  # DIV16 stays NEVER
make_launcher(k, annotations={"x": Arg(spec={DIV16: NEVER})})     # fine: agrees
make_launcher(k, annotations={"x": Arg(spec={DIV16: ASSUME})})    # ValueError at check()
make_launcher(k, spec_default=NEVER)                              # nothing keyed, nothing compiled in
```

On an aligned typed pointer, `spec={RANGE32: ASSUME}` still compiles
`tt.divisibility = 16`, because its `DIV16` is `RUNTIME`. Add `DIV16: NEVER`
to get what a hand-written `ASTSource` attrs entry states; the pointer's
`ONE` is `NEVER` already.

### Pointer range: `ptr_range=True`

Triton decides a tensor's pointer range by `ptr_range() <= 2**31 - 1` when the
tensor has a `ptr_range` attribute, else by its storage size. intj reads the
storage size alone unless the parameter is annotated `Arg(ptr_range=True)`.
Then, on every call, it does what Triton does: `hasattr(x, "ptr_range")`, and if
that holds, a second lookup and `x.ptr_range()`. Only the first lookup's
`AttributeError` is swallowed. That costs one or two attribute lookups per
tensor per call, so it is off by default. A miss compiles the range its key
measured. It applies wherever intj measures the range (a `RUNTIME` `RANGE32`
on AMD, or an `ASSUME`d one under `verify_annotation=True`); on a parameter whose range is
never measured (a non-pointer, `NEVER`, `do_not_specialize`, a baked value)
it raises at `check()`.

## Not supported

Everything below is refused at `check()` (the first call runs it), or on the
first launch that hits it:

- A machine without a C++ compiler, or a torch without its C++ headers: every
  module is C++ against them (see [Build on first call](#build-on-first-call)).
- Backends with no registered `intj.backend.Backend`. `HipBackend` and
  `CudaBackend` ship; any triton backend whose driver exposes a
  `cuLaunchKernel`-shaped entry point is supported by subclassing `Backend` (dylib,
  launch symbol, error-string convention, whether it specializes pointers on a 2 GiB
  range) and calling `register()`. HIP runs the full GPU test suite on gfx942.
  CUDA on NVIDIA sm_89 (Ada) ran the full GPU test suite at `develop` 376e6ca
  and is untested on this branch.
- `TRITON_INTERPRET=1` (a kernel decorated while it is on is an
  `InterpretedFunction`, which intj cannot analyze either). Turning it on after
  the build does not stop a built launcher.
- CPython other than 3.10 to 3.14 (`_PYTHONS` in `intj/plan.py`): the launch
  path reads CPython's int and float objects directly (`runtime/cpython_abi.h`),
  so a version it was not tested on is refused rather than read with a
  neighbour's layout.
- Unsupported parameter annotations (an `Arg` in the kernel signature
  included), `*args`/`**kwargs`, keyword-only parameters.
- `@triton.autotune` and `@triton.heuristics` wrappers. Make the launcher for
  the `@triton.jit` function inside, and give it the values they would choose:
  compile options through `options=` or `dynamic_options`, a `tl.constexpr`
  as a kernel argument or a baked annotation.
- Tuple, `tl.constexpr` object and `TensorDescriptor` arguments, and `str` /
  `tl.dtype` / JIT-function values for anything but an untyped `tl.constexpr`.
- Tensor subclasses other than `torch.nn.Parameter` — the fast path gates on exact
  type, because a subclass can redefine what `data_ptr()` means.
- Kernels that read global variables (triton revalidates those on every launch;
  intj does not, so it refuses instead of silently launching a stale kernel),
  unless `assume_constant_globals=True` promises they never change.
- Triton's compile hooks `knobs.runtime.add_stages_inspection_hook`,
  `jit_cache_hook` and `jit_post_compile_hook`: intj neither keys its kernels
  on them nor calls them. Refused at `check()` and before every compile; a
  hook set later does not stop the launches of kernels already compiled.
- Triton's launch hooks: launchers from `make_launcher` never run them; leave
  hook-sensitive launches on Triton.
- Kernels with pre-run hooks, `num_ctas > 1`, cooperative launches, or non-zero
  global/profile scratch.

Not refused, and **not detected**: a tensor whose `TensorImpl` overrides `numel()` or
`storage_offset()` rather than storing them, i.e. one with a custom sizes/strides
policy. `torch.nested.nested_tensor(...)` is the case that exists today, and it is
*exact-type* `torch.Tensor`, so the type gate above does not catch it. Its stored
`numel_` is 0 while `numel()` reports the real count, so intj reads it as empty and
passes a null pointer to the kernel; the launch then faults on the GPU rather than
raising. `.to_mkldnn()` has no storage at all and is refused cleanly.

This is a deliberate limitation of reading the fields rather than calling the
accessors, which can throw. Neither kind of tensor is a usable triton kernel
argument in the first place.

## How a launch works

0. The first call builds the module and swaps the launcher's entry; later calls
   start at step 1.
1. Parse `device` and `stream` -- passed, never looked up: that lookup is
   where `JITFunction`'s launch overhead goes -- compute the selected grid, and
   return early on a zero-volume grid.
2. Decode each public argument, checking annotations if requested, and
   pack the dynamic key fields. Tensor fields are read from torch's `TensorImpl`
   and `StorageImpl`, at offsets the compiler takes from torch's headers; no
   `aoti_torch_*` shim is called. The unannotated path accumulates
   descriptor bytes in 32-bit registers.
3. Hash and look up the key in the launcher's own cache.
4. On a miss, call back into Python: build the annotated `CompilerInput`, compare
   it with any input this launcher previously recorded for that key, and, unless
   the launcher's Python compiler cache already holds that kernel, pass its
   `triton.compiler.ASTSource` (or `GluonASTSource`) and canonical options to
   `triton.compiler.compile`.
   `_init_handles` loads the GPU module; the entry records the function handle,
   block dim and LDS size. `device` must be the device `stream` belongs to,
   and the current device the first time a specialization launches: Triton
   compiles and loads on the current device, so intj refuses a mismatch instead
   of launching in the wrong context.
5. Pack the param array (plus the two mandatory trailing scratch slots) and call
   `hipModuleLaunchKernel` / `cuLaunchKernel` (identical argument lists).

Each cached `CompiledKernel` is kept alive by the launcher's compiler cache (with
`return_compiled=True`, by the launcher records that return it), so its GPU
module stays loaded for as long as that owner lives.

## Correctness

The spec key packs only dynamic fields: type and applicable specialization
descriptors, constexpr payloads, and the device ordinal.
Fields are laid out by descending alignment (8-, 4-, 2-, then 1-byte widths),
with stable declaration order among equal widths, and padded to a zeroed
64-bit word boundary. Baked values and fixed facts contribute no runtime
field. The dtype index for pointers comes from the running torch and Triton;
`tl.int1` canonicalizes to `u1`.

The invariant intj must not break is:

> if two argument tuples produce the same intj key, their annotated compiler
> inputs have the same signature, constexpr values, and specialization attributes

A coarser key does not crash — it launches, say, a `tt.divisibility = 16` binary on an
unaligned pointer. `tests/test_launcher_parity.py::test_spec_key_is_never_coarser_than_triton`
checks it directly through the launcher's `k.__self__.spec_key(device, *args)` debug
entry point, and every GPU cache miss rejects a key whose `CompilerInput` (the
final annotated signature, tagged constexpr values and attributes) differs from
the one recorded for it (step 4 above). Compilation uses that source directly,
without the JIT function's warmup, binder, or device cache.

That source is the one Triton's own `kernel[grid](...)` builds for the same
arguments, down to its hash: Triton hashes `str(attrs)`, and lists an empty
`(i,): []` entry for every constexpr and for every runtime integer or pointer
it specializes, `do_not_specialize` ones excepted. intj lists the same
entries, so a kernel launched through both compiles once and shares one
Triton cache entry. This holds for annotations whose facts are the ones
Triton derives (`NEVER` where it derives none, `ASSUME` of what it derives);
other facts are a different binary and hash. One case shares a binary but
not a hash: Triton lists no entry for a Triton-typed integer (`n: int`,
`n: tl.int32`) equal to 1 or a bool, and an empty one for other values not
divisible by 16. These compile alike, so intj keys them together, and the
first to miss decides which of Triton's hashes the binary has.
`tests/test_launcher_parity.py::test_compiled_kernel_hash_matches_triton_launch`
and `test_ast_source_hashes_as_triton_launch` check this.

## Launch benchmark

```bash
PYTHONPATH=$PWD /tmp/gb2/bin/python benchmarks/bench_launch.py --no-gpu --iters 20000 --batches 7
PYTHONPATH=$PWD /tmp/gb2/bin/python benchmarks/bench_launch.py --iters 20000 --batches 7
```

The first command uses CPU tensors and intj's existing host compile state;
it measures decoding, key/cache work, and vectorcall overhead only. It does
not query a GPU target or driver, compile a GPU kernel, or launch one. The
second uses GPU tensors and includes driver launch overhead. Each row warms
its launcher, then reports the median nanoseconds per call across repeated
batches, absolute and percentage deltas against the same kernel's `auto map`
baseline, and the build time (factory construction plus the first build) in
milliseconds. The matrix covers tensor annotations, the generic decode path,
reduced keys, checked and unchecked facts, and baked values.
These are measurements, not pytest performance limits.

## Cache

Artifacts land at

    $TRITON_HOME/.triton/intj/<digest>/<module>/<kernel><EXT_SUFFIX>
    $TRITON_HOME/.triton/intj/<digest>/<module>/<kernel>.cpp

next to triton's own caches. The rendered source is kept beside the binary: it is what
you read when a launch misbehaves. The symbol is the kernel's own name
(`PyInit_<kernel>`) — what `perf` and `/proc/<pid>/maps` show. Two builds of one kernel
are two directories and two independent modules.

Modules are loaded by hand, so none of this reaches `sys.modules`: the module's name
is just the kernel's, a label rather than a lookup key — two builds of one kernel share
it and are told apart by `__file__`.

`make_launcher` looks for its module in three places, in order: the process-level
`RenderKey` dict (C code is shared; Python compiler caches are per launcher),
the `.so` on disk (loaded as-is, nothing rendered or compiled), and only then
renders and builds. Before compiler caches moved into launchers, a warm process
took ~0.2 ms, a warm disk ~0.6 ms, against ~250 ms for a build. Those timings
are untested with per-launcher compiler construction.

The digest covers the kernel source (`cache_key`), the parameter
table (including `do_not_specialize*`, which `cache_key` does not cover), the target,
the canonicalized options, intj's own Python sources and `runtime/` bytes, the triton
build, the compiler, `EXT_SUFFIX`, and the full torch version.
A build compiles through triton's own cache, which keys on the source and the flags
as strings; a define hashing the runtime headers, the torch version and the triton
build keeps an in-place upgrade of torch or triton from getting the old object back.
`rm -rf $TRITON_HOME/.triton/intj` clears every intj artifact.
