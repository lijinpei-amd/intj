# Simplified branch layout check: `develop` `376e6ca` vs `simplified` `f1e460a` (index 0)

A diagnostic for the two rows that
[`2026-11-29_simplified-ab_0_f1e460a.md`](2026-11-29_simplified-ab_0_f1e460a.md) and
[`2026-11-30_simplified-bisect_0_f1e460a.md`](2026-11-30_simplified-bisect_0_f1e460a.md)
leave open: `--last-key` 32 repeat and `grid=(0,)` intj. Is the extra time extra work?

**No.** (Follow-up: [`2026-11-30_simplified-placement_0_f1e460a.md`](2026-11-30_simplified-placement_0_f1e460a.md)
shows the alignment-flag argument below is not enough on its own, and settles the
question by timing 16 placements across a page.)
- **`--last-key` 32 repeat** runs exactly 1927 user-space instructions per call on
  develop and on every task commit measured (t1, t2, t3, t5, `s`). The cycles differ.
  Rebuilding the same sources with only `-falign-functions=64` (padding between
  functions, no change inside them) makes develop about 20 cycles slower and leaves
  simplified unchanged, so simplified becomes the faster side.
- **`grid=(0,)` intj** runs 315 instructions per call against develop's 314, with equal
  cycles.

## Environment

- **Trees and builds.** The bisect's exports (`/tmp/intj-bis/<tree>`) and their
  `TRITON_HOME`s, which hold the modules the bisect timed. The alignment variants are
  fresh builds of d0's and `s`'s three `--last-key` modules into
  `/tmp/intj-bis/lay-<tree>-<variant>`, built unlocked before the measurement:
  - `base`: intj's own command, unchanged;
  - `f64`: plus `-falign-functions=64`;
  - `fall`: plus `-falign-functions=64 -falign-jumps=32 -falign-loops=32`.

  The flags are appended below intj (by `r13_layout_build.py`), so intj's digest is
  unchanged and the measuring process loads these objects.
- **Counters.** `perf_event_open` from Python (the `perf` tool does not match this
  kernel), counting this process's user-space instructions and cycles only.
  - **`--last-key`:** 200000 iterations of two calls (`bench_pair`'s pattern), per call.
  - **`grid=(0,)` and decode:** 200000 single calls, using `bench_launch.py`'s README
    kernel and arguments.
  - An empty loop of the same length is subtracted, and the best of 5 by cycles is
    kept.
- **Machine.** Xeon Platinum 8480C on `taskset -c 0`, each script under one
  `gpu-lock.sh` lock. **The picked GPUs carried outside load:**
  - `gpu-lock: GPU 5, WARNING: 100% busy, 188647 MiB VRAM used by processes outside gpu-lock`
    for the tree counts;
  - GPU 3 (182773 MiB) for the alignment variants;
  - GPU 1 (185293 MiB) for `grid=(0,)`.

  Load average was 16–18, and every GPU was busy. Instruction counts are exact and
  unaffected by other load. Cycles are this process's own, but shared caches and an
  SMT sibling can inflate them. So the cycle columns are flagged: each table compares
  sides measured alternately under the same lock, and no wall-clock number here
  enters a band.
- **Software.** As in the A/B. **Time:** 2026-11-30, 02:39 to 02:47 +08:00.

## Results

### Instructions per call, every tree (`--last-key`)

| args | pattern | d0 | t1 | t2 | t3 | t5 | s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | repeat | 555 | 555 | 543 | 543 | 543 | 543 |
| 4 | alternate | 582 | 582 | 573 | 573 | 573 | 573 |
| 16 | repeat | 1120 | 1120 | 1130 | 1130 | 1130 | 1130 |
| 16 | alternate | 1164 | 1164 | 1176 | 1176 | 1176 | 1176 |
| 32 | repeat | 1927 | 1927 | 1927 | 1927 | 1927 | 1927 |
| 32 | alternate | 1994 | 1994 | 1994 | 1994 | 1994 | 1994 |

Cycles per call for 32 repeat: d0 355.4, t1 356.1, t2 379.6, t3 383.8, t5 364.4,
s 363.0. This is the bisect's shape (t2 up, t3 the peak, t5 partly back) on an
identical instruction count.

### Alignment variants (`--last-key` 32), cycles per call, two rounds

| variant | instructions (repeat / alternate) | d0 repeat | s repeat | d0 alternate | s alternate |
|---|---|---:|---:|---:|---:|
| base | 1927 / 1994 | 356.1, 362.1 | 365.1, 361.7 | 392.4, 397.9 | 403.8, 403.1 |
| f64 | 1927 / 1994 | 378.7, 380.6 | 362.0, 364.1 | 414.2, 414.5 | 400.6, 401.5 |
| fall | 1933 / 2000 | 362.4, 360.9 | 374.6, 372.9 | 400.5, 399.3 | 401.7, 383.2 |

The variants cannot change the instructions executed (`fall`'s six extra are its
alignment padding). Still, they move develop's 32 repeat from 356–362 to 379–381
cycles, and they reverse the sign of the d0–s difference. At about 2.7 GHz
(132 ns ≈ 355 cycles), 20 cycles is about 7 ns, against a 2.65 ns band.

### `grid=(0,)` intj and decode, two rounds

| tree | grid=(0,) instructions | grid=(0,) cycles | decode instructions | decode cycles |
|---|---|---|---|---|
| d0 | 314, 314 | 64.6, 64.7 | 1282, 1282 | 382.9, 381.1 |
| t4 | 315, 315 | 64.4, 64.6 | 1278, 1282 | 385.5, 398.9 |
| t5 | 315, 306.5 | 64.5, 55.1 | 1282, 1273.5 | 386.0, 377.2 |
| s | 315, 315 | 64.3, 63.7 | 1282, 1278 | 382.4, 384.9 |

t5's second round, with its fractional count, is a counter outlier; the other rounds
agree. The `grid=(0,)` wall-clock step at t5 (+1.6 ns in the bisect, in band) has no
counterpart in instructions or cycles here.

## Scripts

`r13_icount.py`:

```python
"""Counts user-space instructions and cycles per host-only launch (Round 13 layout check).

Run from an export's root with PYTHONPATH set to it, so `intj` is that export's.
Prints, per argument count and pattern, instructions and cycles per call over
N calls, minus an empty loop of the same length.
"""

import ctypes
import importlib.util
import os
import pathlib
import struct
import sys
import tempfile

import triton  # noqa: F401  (the export's launcher imports it anyway)

from intj import make_launcher

_libc = ctypes.CDLL(None, use_errno=True)
_SYS_PERF_EVENT_OPEN = 298
_IOC_ENABLE, _IOC_DISABLE, _IOC_RESET = 0x2400, 0x2401, 0x2403


def _counter(config):
    # struct perf_event_attr (size 128): type=HARDWARE, config, flags with
    # disabled | exclude_kernel | exclude_hv.
    attr = bytearray(128)
    struct.pack_into("IIQ", attr, 0, 0, 128, config)
    flags = (1 << 0) | (1 << 5) | (1 << 6)
    struct.pack_into("Q", attr, 40, flags)
    buf = ctypes.create_string_buffer(bytes(attr), 128)
    fd = _libc.syscall(_SYS_PERF_EVENT_OPEN, buf, 0, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    return fd


def _read(fd):
    return struct.unpack("Q", os.read(fd, 8))[0]


def measure(fn, n, fds):
    for fd in fds:
        _libc.ioctl(fd, _IOC_RESET, 0)
    for fd in fds:
        _libc.ioctl(fd, _IOC_ENABLE, 0)
    fn(n)
    for fd in fds:
        _libc.ioctl(fd, _IOC_DISABLE, 0)
    return [_read(fd) for fd in fds]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    fds = [_counter(1), _counter(0)]  # instructions, cycles
    with tempfile.TemporaryDirectory() as tmp:
        for count in (4, 16, 32):
            path = pathlib.Path(tmp) / f"args_{count}.py"
            names = ", ".join(f"x{i}" for i in range(count))
            path.write_text(f"import triton\n\n@triton.jit\ndef noop({names}):\n    pass\n")
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            launcher = make_launcher(module.noop, no_gpu=True)
            first = (0, 0, (1,)) + (17,) * count
            second = first[:-1] + (16,)
            for pattern, other in (("repeat", first), ("alternate", second)):

                def calls(k, a=first, b=other):
                    for _ in range(k):
                        launcher(*a)
                        launcher(*b)

                def empty(k, a=first, b=other):
                    for _ in range(k):
                        pass

                calls(1000)
                best = None
                for _ in range(5):
                    full = measure(calls, n, fds)
                    base = measure(empty, n, fds)
                    per = [(f - b) / (2 * n) for f, b in zip(full, base)]
                    best = per if best is None or per[1] < best[1] else best
                print(f"{count:3d} {pattern:>9} instr/call {best[0]:9.1f} cycles/call {best[1]:8.1f}")


if __name__ == "__main__":
    main()
```

`r13_layout_build.py`:

```python
"""Builds an export's 4/16/32-argument host launchers with extra compiler flags (Round 13 layout check).

Run from an export's root with PYTHONPATH set to it and a fresh TRITON_HOME.
The flags in R13_EXTRA are appended to the compiler command below intj, so
intj's digest is unchanged and a later run with the same TRITON_HOME loads
these objects.  Prints each compiler command.
"""

import importlib.util
import os
import pathlib
import subprocess
import tempfile

import triton  # noqa: F401

from intj import make_launcher

_extra = os.environ.get("R13_EXTRA", "").split()
_check_call = subprocess.check_call


def _patched(cmd, *args, **kwargs):
    if isinstance(cmd, list) and cmd and cmd[0].endswith(("g++", "c++", "clang++", "gcc", "cc")):
        cmd = cmd + _extra
        print("CMD", " ".join(cmd[1:2] + cmd[-len(_extra) - 1 :]) if _extra else cmd[1])
    return _check_call(cmd, *args, **kwargs)


subprocess.check_call = _patched

with tempfile.TemporaryDirectory() as tmp:
    for count in (4, 16, 32):
        path = pathlib.Path(tmp) / f"args_{count}.py"
        names = ", ".join(f"x{i}" for i in range(count))
        path.write_text(f"import triton\n\n@triton.jit\ndef noop({names}):\n    pass\n")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        launcher = make_launcher(module.noop, no_gpu=True)
        launcher(*((0, 0, (1,)) + (17,) * count))
```

`r13_icount_grid0.py`:

```python
"""Counts user-space instructions and cycles per `grid=(0,)` intj launch and per decode (Round 13).

Run from an export's root with PYTHONPATH set to it, under the GPU lock. Uses
bench_launch.py's README kernel and arguments; prints per-call counts over N
calls, minus an empty loop of the same length, best of 5 by cycles.
"""

import sys

import torch

sys.path.insert(0, "benchmarks")
import bench_launch  # noqa: E402
from r13_icount import _counter, measure  # noqa: E402

from intj import make_launcher  # noqa: E402


def main():
    n_calls = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    fds = [_counter(1), _counter(0)]
    n = 4096
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    o = torch.empty(n, device="cuda")
    args = (x, y, o, n, 1.5, 128)
    launcher = make_launcher(bench_launch.noop)
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    launcher(device, stream, (1,), *args)
    torch.cuda.synchronize()
    spec_key = launcher.__self__._C_spec_key
    rows = (
        ("grid=(0,) intj", launcher, (device, stream, (0,)) + args),
        ("decode", spec_key, (0, *args)),
    )
    for label, fn, call_args in rows:

        def calls(k, fn=fn, a=call_args):
            for _ in range(k):
                fn(*a)

        def empty(k):
            for _ in range(k):
                pass

        calls(1000)
        best = None
        for _ in range(5):
            full = measure(calls, n_calls, fds)
            base = measure(empty, n_calls, fds)
            per = [(f - b) / n_calls for f, b in zip(full, base)]
            best = per if best is None or per[1] < best[1] else best
        print(f"{label:>15} instr/call {best[0]:9.1f} cycles/call {best[1]:8.1f}")


if __name__ == "__main__":
    main()
```

Tree counts, `gpu-lock.sh /tmp/intj-bis/icount.sh`:

```bash
#!/usr/bin/env bash
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
for tree in d0 t1 t2 t3 t5 s; do
  cd /tmp/intj-bis/$tree
  echo "== $tree"
  TRITON_HOME=/tmp/intj-bis/home-$tree PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_icount.py 200000 2>&1 | tail -6
done
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
```

Variant builds, unlocked, `/tmp/intj-bis/layout_build.sh`:

```bash
#!/usr/bin/env bash
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
build() { # tree variant flags
  rm -rf /tmp/intj-bis/lay-$1-$2; mkdir -p /tmp/intj-bis/lay-$1-$2
  cd /tmp/intj-bis/$1 && R13_EXTRA="$3" TRITON_HOME=/tmp/intj-bis/lay-$1-$2 PYTHONPATH=$PWD $V/bin/python $W/r13_layout_build.py > /tmp/intj-bis/lay-$1-$2.log 2>&1
  echo "$1 $2 exit $?"
}
for t in d0 s; do
  build $t base "" &
  build $t f64 "-falign-functions=64" &
  build $t fall "-falign-functions=64 -falign-jumps=32 -falign-loops=32" &
done
wait
```

Variant counts, `gpu-lock.sh /tmp/intj-bis/layout_measure.sh`:

```bash
#!/usr/bin/env bash
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
for round in 1 2; do
  for v in base f64 fall; do
    for t in d0 s; do
      cd /tmp/intj-bis/$t
      echo "== round $round $t $v"
      TRITON_HOME=/tmp/intj-bis/lay-$t-$v PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_icount.py 200000 2>&1 | grep " 32 "
    done
  done
done
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
```

`grid=(0,)` counts, `gpu-lock.sh /tmp/intj-bis/icount_grid0.sh`:

```bash
#!/usr/bin/env bash
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
for round in 1 2; do
  for t in d0 t4 t5 s; do
    cd /tmp/intj-bis/$t
    echo "== round $round $t"
    TRITON_HOME=/tmp/intj-bis/home-$t PYTHONPATH=$PWD:$W taskset -c 0 $V/bin/python $W/r13_icount_grid0.py 200000 2>&1 | grep -v "^RAW\|^INTJ_FILE\|^AUTO_MODE"
  done
done
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
```

## Raw output

Each script's full output, including `gpu-lock`'s line.

Tree counts:

```text
gpu-lock: GPU 5, WARNING: 100% busy, 188647 MiB VRAM used by processes outside gpu-lock; timings may be skewed
== d0
  4    repeat instr/call     555.0 cycles/call    121.0
  4 alternate instr/call     582.0 cycles/call    129.2
 16    repeat instr/call    1120.0 cycles/call    216.4
 16 alternate instr/call    1164.0 cycles/call    225.3
 32    repeat instr/call    1927.0 cycles/call    355.4
 32 alternate instr/call    1994.0 cycles/call    392.4
== t1
  4    repeat instr/call     555.0 cycles/call    120.9
  4 alternate instr/call     582.0 cycles/call    129.2
 16    repeat instr/call    1120.0 cycles/call    216.4
 16 alternate instr/call    1164.0 cycles/call    225.5
 32    repeat instr/call    1927.0 cycles/call    356.1
 32 alternate instr/call    1994.0 cycles/call    377.3
== t2
  4    repeat instr/call     543.0 cycles/call    121.9
  4 alternate instr/call     573.0 cycles/call    128.4
 16    repeat instr/call    1130.0 cycles/call    219.6
 16 alternate instr/call    1176.0 cycles/call    229.8
 32    repeat instr/call    1927.0 cycles/call    379.6
 32 alternate instr/call    1994.0 cycles/call    391.3
== t3
  4    repeat instr/call     543.0 cycles/call    121.1
  4 alternate instr/call     573.0 cycles/call    129.6
 16    repeat instr/call    1130.0 cycles/call    219.5
 16 alternate instr/call    1176.0 cycles/call    228.7
 32    repeat instr/call    1927.0 cycles/call    383.8
 32 alternate instr/call    1994.0 cycles/call    404.7
== t5
  4    repeat instr/call     543.0 cycles/call    121.5
  4 alternate instr/call     573.0 cycles/call    129.2
 16    repeat instr/call    1130.0 cycles/call    219.6
 16 alternate instr/call    1176.0 cycles/call    229.1
 32    repeat instr/call    1927.0 cycles/call    364.4
 32 alternate instr/call    1994.0 cycles/call    402.9
== s
  4    repeat instr/call     543.0 cycles/call    121.7
  4 alternate instr/call     573.0 cycles/call    129.7
 16    repeat instr/call    1130.0 cycles/call    219.7
 16 alternate instr/call    1176.0 cycles/call    229.2
 32    repeat instr/call    1927.0 cycles/call    363.0
 32 alternate instr/call    1994.0 cycles/call    403.6
HIP_VISIBLE_DEVICES=5
```

Variant counts:

```text
gpu-lock: GPU 3, WARNING: 100% busy, 182773 MiB VRAM used by processes outside gpu-lock; timings may be skewed
== round 1 d0 base
 32    repeat instr/call    1927.0 cycles/call    356.1
 32 alternate instr/call    1994.0 cycles/call    392.4
== round 1 s base
 32    repeat instr/call    1927.0 cycles/call    365.1
 32 alternate instr/call    1994.0 cycles/call    403.8
== round 1 d0 f64
 32    repeat instr/call    1927.0 cycles/call    378.7
 32 alternate instr/call    1994.0 cycles/call    414.2
== round 1 s f64
 32    repeat instr/call    1927.0 cycles/call    362.0
 32 alternate instr/call    1994.0 cycles/call    400.6
== round 1 d0 fall
 32    repeat instr/call    1933.0 cycles/call    362.4
 32 alternate instr/call    2000.0 cycles/call    400.5
== round 1 s fall
 32    repeat instr/call    1933.0 cycles/call    374.6
 32 alternate instr/call    2000.0 cycles/call    401.7
== round 2 d0 base
 32    repeat instr/call    1927.0 cycles/call    362.1
 32 alternate instr/call    1994.0 cycles/call    397.9
== round 2 s base
 32    repeat instr/call    1927.0 cycles/call    361.7
 32 alternate instr/call    1994.0 cycles/call    403.1
== round 2 d0 f64
 32    repeat instr/call    1927.0 cycles/call    380.6
 32 alternate instr/call    1994.0 cycles/call    414.5
== round 2 s f64
 32    repeat instr/call    1927.0 cycles/call    364.1
 32 alternate instr/call    1994.0 cycles/call    401.5
== round 2 d0 fall
 32    repeat instr/call    1933.0 cycles/call    360.9
 32 alternate instr/call    2000.0 cycles/call    399.3
== round 2 s fall
 32    repeat instr/call    1933.0 cycles/call    372.9
 32 alternate instr/call    2000.0 cycles/call    383.2
HIP_VISIBLE_DEVICES=3
```

`grid=(0,)` counts:

```text
gpu-lock: GPU 1, WARNING: 100% busy, 185293 MiB VRAM used by processes outside gpu-lock; timings may be skewed
== round 1 d0
 grid=(0,) intj instr/call     314.0 cycles/call     64.6
         decode instr/call    1282.0 cycles/call    382.9
== round 1 t4
 grid=(0,) intj instr/call     315.0 cycles/call     64.4
         decode instr/call    1278.0 cycles/call    385.5
== round 1 t5
 grid=(0,) intj instr/call     315.0 cycles/call     64.5
         decode instr/call    1282.0 cycles/call    386.0
== round 1 s
 grid=(0,) intj instr/call     315.0 cycles/call     64.3
         decode instr/call    1282.0 cycles/call    382.4
== round 2 d0
 grid=(0,) intj instr/call     314.0 cycles/call     64.7
         decode instr/call    1282.0 cycles/call    381.1
== round 2 t4
 grid=(0,) intj instr/call     315.0 cycles/call     64.6
         decode instr/call    1282.0 cycles/call    398.9
== round 2 t5
 grid=(0,) intj instr/call     306.5 cycles/call     55.1
         decode instr/call    1273.5 cycles/call    377.2
== round 2 s
 grid=(0,) intj instr/call     315.0 cycles/call     63.7
         decode instr/call    1278.0 cycles/call    384.9
HIP_VISIBLE_DEVICES=1
```
