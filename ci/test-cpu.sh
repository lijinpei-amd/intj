# Every test that needs no GPU: the files below, minus tests marked `gpu`
# (ci/AGENTS.md).
. "$(dirname "$0")/env.sh"
run() { py -m pytest -q -p no:cacheprovider -m 'not gpu' "${@/#/$ROOT/tests/}"; }
# Apart: importing triton turns the GIL back on, and test_runtime.py checks
# that a free-threaded build keeps it off.
run test_runtime.py test_scalar_types.py
run test_annotation.py test_annotation_checks.py test_compile_options.py \
  test_delayed.py test_grid.py test_invariant_host.py test_launcher_object.py \
  test_python_compat.py test_render_dump.py
