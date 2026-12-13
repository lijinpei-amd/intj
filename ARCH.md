# INTJ architecture

## Python caller

```python
launcher: Launcher = intj.make_launcher(jit_func, **options)
launcher(device, stream, grid, *dynamic_values, *kernel_args)  # Invokes the callable in object-grid mode.
```

## Launcher

```text
                 intj/launcher.py
+-----------------------------+                   +-----------------------------+
| make_launcher()             |                   | LauncherState               |
| Python function             |                   | Python behavior class       |
+-----------------------------+                   +-----------------------------+
               | returns                                   ^
               |                                           | inherits from
- - - - - - -  |  - - - - - - - - - - - - - - - - - - - -  |  - - - - - - - - - -
               | module: intj/runtime/intj_launcher_base.c |
               |                                           | +------------------+
               |                                           | | _CLauncherState  |
               |                                           | | C extension type |
               |                                           | +------------------+
               |                                           |      ^
               |                                           |      | inherits from
               |                                  +-----------------------------+
               |                                  | LauncherState               |
               |                                  | Concrete type               |
               |                                  | _stub_and_type() in launcher.py |
               |                                  +-----------------------------+
               |                                      ^
               v                                      | instance of
+-----------------------------+           +---------------------+
| launcher                    |---------->| LauncherState       |
| PyCFunctionObject           | __self__  | Instance            |
+-----------------------------+           +---------------------+
               | second call
- - - - - - -  |  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
               | module: intj/render/emit.py + intj/runtime/intj_module_body.h
               v
+-----------------------------+
| intj_bound_entry(self, ...) |
+-----------------------------+
```

```python
class MakeLauncherOptions: ...  # Kernel and launcher options, including delayed.
class Launcher(Protocol): ...  # Callable with a LauncherState as __self__.
class _CLauncherState: ...  # C base that holds the build lock and the module reference.

class LauncherState:  # Python behavior for building, editing options, and forwarding misses.
    def check(self) -> None: ...  # Runs build-plan checks.
    def _build_body(self) -> tuple[int, MakeLauncherOptions, bytes]: ...  # Binds the extension and returns its entry address, resolved options, and signature.
    def _compile_miss(self, keyblob: bytes, nparams: int, device: int, /,
                      *args: Any, ranges: Mapping[int, bool] | None = None) -> Any: ...  # Forwards the miss to KernelCompiler.

def _stub_and_type() -> tuple[types.ModuleType, type[LauncherState]]: ...  # Caches the C base extension and concrete state type.
def _new_launch_function(options: MakeLauncherOptions) -> Launcher: ...  # Binds a new callable to a LauncherState.
```

```cpp
int intj_launcher_base_build(...);  // Publishes the generated entry as ml_meth on first use.
PyObject *intj_launcher_base_call(...);  // Runs the build shim and dispatches the first call.
```

## Render plan

```python
class RenderPlan: ...  # Launcher params, key fields, device byte offset, word count, and grid.
class Grid: ...  # Grid mode and the data needed to evaluate it.
class LauncherParamDynamicOption: ...  # One dynamic option parameter of a launcher.
class LauncherParamVariableArgument: ...  # One variable kernel-argument parameter of a launcher.
class BakedKernelParam: ...  # One kernel parameter whose value is baked into the launcher.
class CacheKeyField: ...  # Owner, kind, byte width, and byte offset of one spec-key field.
class CompileOptionsPlan: ...  # Base options, build-time knobs, and deferred names for resolving compile options.

def build_plan(option: MakeLauncherOptions) -> RenderPlan: ...  # Runs GPU-free checks and lays out the launcher.
def _check_and_resolve(option: MakeLauncherOptions) -> tuple[ResolvedParam, ...]: ...  # Validates launcher inputs and resolves kernel parameter annotations.
def build_compile_options(option: MakeLauncherOptions) -> CompileOptionsPlan: ...  # Captures compile options and knobs after validation.
def _launcher_params(resolved: Sequence[ResolvedParam], dynamic: Sequence[str] = ()) -> tuple[tuple[LauncherParamVariableArgument, ...], tuple[LauncherParamDynamicOption, ...], tuple[BakedKernelParam, ...]]: ...  # Splits resolved kernel params into launcher params and baked params.
def _spec_key(variable_args: Sequence[LauncherParamVariableArgument], dynamic_options: Sequence[LauncherParamDynamicOption] = ()) -> tuple[tuple[CacheKeyField, ...], int, int]: ...  # Returns the placed fields, device offset, and word count.
```

## Module builder

```python
class RenderKey: ...  # The render plan and the other inputs that identify a generated extension.

def _build_module(option: MakeLauncherOptions, b: RenderPlan, compile_options: CompileOptionsPlan, stub: types.ModuleType) -> types.ModuleType: ...  # Selects the backend and checks the new module's ABI.
def load(key: RenderKey, kernel_module: str) -> types.ModuleType: ...  # Loads a new module instance from the cached or newly built binary.
def build(so_path: Path, key: RenderKey) -> None: ...  # Compiles and installs the rendered source and extension.
def emit(key: RenderKey) -> str: ...  # Emits the module C++ source from RenderKey.
```

## Native entry

```cpp
typedef struct intj_launcher_state intj_bound_launcher;  // Launch data embedded in the module's C state.
PyObject *intj_init(...);  // _C_init binds the module state to one launcher and returns the entry address.
PyObject *intj_bound_entry(...);  // Reads launch controls and dispatches intj_call.
PyObject *intj_call(...);  // Evaluates the grid, gets a launch record, and calls intj_launch.
int intj_pack(...);  // Packs the driver arguments and spec key.
int intj_fill(...);  // Calls LauncherState._compile_miss and inserts the resulting record.
```

## Launch record cache

```cpp
INTJ_DEFINE_CACHE(intj_kernel)  // Per-launcher table from packed spec keys to launch records.
int intj_cache_init(intj_cache *m);  // Initializes the table.
intj_kernel *intj_cache_lookup(intj_cache *m, const uint64_t *k);  // Finds a record, checking the last hit first.
intj_kernel *intj_cache_get(const intj_cache *m, const uint64_t *k, uint64_t h);  // Finds a record with a precomputed hash.
intj_kernel *intj_cache_put(intj_cache *m, const uint64_t *k, const intj_kernel *val);  // Stores a record by value.
void intj_cache_free(intj_cache *m, void (*release)(intj_kernel *));  // Releases the records and table.
```

## KernelCompiler

```python
class CompilerInput: ...  # Signature, constexpr values, and attributes for Triton.

class KernelCompiler:  # Compile options and compiled-kernel cache for one launcher.
    @classmethod
    def for_build(cls, option: MakeLauncherOptions, b: RenderPlan, compile_options_plan: CompileOptionsPlan) -> KernelCompiler: ...  # Creates the per-launcher compile state.
    def miss(self, keyblob: bytes, nparams: int, device: int,
             *args: Any, ranges: Mapping[int, bool] | None = None) -> Any: ...  # Uses the override or compiles the miss.
    def compile_miss(self, keyblob: bytes, nparams: int, device: int,
                     *args: Any, ranges: Mapping[int, bool] | None = None) -> Any: ...  # Compiles or reuses a kernel and returns its launch record.
    def _compile(self, identity: _Identity, canonical: Any) -> CompiledKernel: ...  # Reuses or loads a compiled kernel by identity and device.

def compiler_input(
    jit_func: JitFunction, variable_args: Sequence[LauncherParamVariableArgument], public_args: Sequence[object],
    backend: Any, *, baked_params: Sequence[BakedKernelParam] = (),
    dynamic_params: Mapping[int, object] | None = None,
    ranges: Mapping[int, bool] | None = None,
) -> CompilerInput: ...  # Derives the compiler input for the same specialization keyed by the native entry.
```

## Triton compiler

```python
def triton_load(
    jit_func: JitFunction, source: CompilerInput, target: Any, canonical_options: Any,
) -> CompiledKernel: ...  # Calls triton.compiler.compile and initializes the device handles.
```

## Launch backend

```python
class Backend(abc.ABC): ...  # Driver library, symbol names, error convention, and pointer-range policy.
class HipBackend(Backend): ...  # Launches through hipModuleLaunchKernel.
class CudaBackend(Backend): ...  # Launches through cuLaunchKernel.
class HostBackend(Backend): ...  # No-op driver for no_gpu=True.
def select(no_gpu: bool) -> tuple[Backend, Any]: ...  # Returns the backend and target for a build.
```

```cpp
int32_t intj_launch(...);  // Passes the function, dimensions, stream, and packed arguments to the selected driver.
```
