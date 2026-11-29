# pyright: standard
"""Records the Task 7 random-annotation draws that the Task 7 oracle injects.

For each seed of `test_random_annotations_key_as_triton_compiles`, this writes
the `random_annotations` draw of the Task 7 tree as JSON: types, spec entries,
values and flags. `make_oracle.py` gives the draws to the Task 6 product.

Usage, from a Task 7 checkout:

    PYTHONPATH=$PWD:$PWD/tests python tests/render_expect/task_7_oracle/record_draws.py OUT.json
"""

import json
import random
import sys

import test_invariant_host as t
import triton.language as tl

from intj.annotation import UNSET


def encode(value):
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    if isinstance(value, tl.pointer_type):
        return {"ptr": encode(value.element_ty)}
    if isinstance(value, tl.dtype):
        return value.name
    raise TypeError(f"cannot record {value!r}")


def main(out: str) -> None:
    draws = {}
    for seed in range(4):
        extra = t.random_annotations(random.Random(seed))
        record = {}
        for name, a in extra.items():
            fields: dict[str, object] = {
                "kind": "argument" if name in t._RUNTIME else "constexpr"
            }
            if a.type is not UNSET:
                fields["type"] = encode(a.type)
            fields["spec"] = [[fact.name, spec.name] for fact, spec in a.spec]
            if a.value is not UNSET:
                fields["value"] = a.value
            if a.power_of_two_or_zero:
                fields["power_of_two_or_zero"] = True
            if a.ptr_range:
                fields["ptr_range"] = True
            record[name] = fields
        draws[str(seed)] = record
    with open(out, "w") as f:
        json.dump(draws, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
