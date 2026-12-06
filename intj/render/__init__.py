"""Turn a kernel's `RenderKey` into a loaded extension module.

`module._build_module` assembles a kernel's `RenderKey` and loads its module.
`key.RenderKey` is everything the module depends on; `context.render` emits the
C++ source directly from it; `build` compiles and loads the result.
"""
