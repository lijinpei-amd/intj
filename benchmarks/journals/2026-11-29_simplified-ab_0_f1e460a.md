# Simplified branch: `develop` `376e6ca` vs `simplified` `f1e460a` (index 0)

Task 8 of the simplified-intj plan, repeated on the verified Task 7 correction
`f1e460a`: is the launch hit path unchanged after Tasks 1–7? **Three intj rows are
outside the band in this run:**
- `grid=(1,)` intj, −101.30 ns (faster);
- `grid=(0,)` intj, +2.50 ns;
- `--last-key` 32 repeat, +3.26 ns.

The bisect over every task's commit is in
[`2026-11-30_simplified-bisect_0_f1e460a.md`](2026-11-30_simplified-bisect_0_f1e460a.md).
In that run, only 32 repeat stays outside (+2.89 ns against a 2.65 ns band).
[`2026-11-30_simplified-layout_0_f1e460a.md`](2026-11-30_simplified-layout_0_f1e460a.md)
counts that call's instructions: 1927 per call on develop and on every task's
commit. A function-alignment flag alone moves develop's own binary by about
20 cycles per call. That alone does not show placement; [`2026-11-30_simplified-placement_0_f1e460a.md`](2026-11-30_simplified-placement_0_f1e460a.md)
times both sides at 16 code placements across one 4 KB page: the 32 repeat medians
differ by −0.28 ns (band 2.73 ns), while one placement can move either side by
10 ns. So the row is where `intj_call` falls in the uop cache, and no source change
is applied.

## Environment

- Baseline: `develop` `376e6ca` (`git archive develop`, `/tmp/intj-ab2/develop`).
- Candidate: `simplified` `f1e460a`, the gated Task 7 correction, tree `6a93945`
  (`git archive f1e460a`, `/tmp/intj-ab2/simplified`). Short SHAs come from
  separate `git rev-parse --short develop` and `git rev-parse --short f1e460a` calls.
- **Output validation before timing.** Each `--readme` process runs `check_outputs`
  (the function this journal commits to `bench_launch.py`) after the decode timer
  and before any launch timer. It makes one Triton and one intj `grid=(1,)` launch
  into zeroed outputs, checks the 128 values against `x + y * a` and that nothing past
  `BLOCK` was written, and prints `outputs checked: triton and intj, 128 values each`.
  Both exports got it from the scratch patch below, and all 6 readme processes printed
  it.
- **Scratch instrumentation** (both exports only, diffs below). Each `bench` and
  `bench_pair` keeps its per-batch samples and prints them at exit as one `RAW <json>`
  line at full precision. `INTJ_FILE` prints the imported intj, and develop also
  prints `AUTO_MODE`. The timing code itself is unchanged.
- **Provenance.** Every process imported its own export's intj
  (`/tmp/intj-ab2/<side>/intj/__init__.py`, 6 per side). Develop's default launcher
  resolved `STATIC_COMPILE` in all 3 readme runs, so its `static_compile` decode row is
  the one paired with the candidate's single decode row.
- **Machine.** Xeon Platinum 8480C on `taskset -c 0`. MI308X (`gfx942`) GPU 0, held by
  one `gpu-lock.sh` lock for all 12 processes (`gpu-lock: GPU 0`,
  `HIP_VISIBLE_DEVICES=0`), with no outside load reported at pick time.
- **Software.** uv venv, Python 3.12.3, Torch `2.14.0.dev20260804+rocm7.1`, Triton
  `3.8.0`, g++ 13.3.0 (`CXX` unset). A fresh `TRITON_HOME` per side
  (`/tmp/intj-ab2/home-<side>`), so neither side reads the other's modules.
- **Time.** 2026-11-30, 01:50:18 to 01:53:41 +08:00. Load average 6.58 at the start
  and 6.96 at the end, from other users. CUDA: untested.

## Command

The plan's Task 8 Step 2 loop, run as `gpu-lock.sh bash r13_ab_run.sh`:

```bash
#!/usr/bin/env bash
# Task 8 Step 2 (Round 13): three rounds, develop then simplified, under the one GPU lock held by the caller.
set -u
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
for round in 1 2 3; do
  for side in develop simplified; do
    cd /tmp/intj-ab2/$side
    TRITON_HOME=/tmp/intj-ab2/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --readme --iters 20000 --batches 7 \
      > /tmp/intj-ab2/$side-readme-$round.txt 2>&1
    TRITON_HOME=/tmp/intj-ab2/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --last-key --iters 100000 --batches 9 \
      > /tmp/intj-ab2/$side-lastkey-$round.txt 2>&1
  done
done
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
```

For each row and side, the value is the median of the three process medians, each
process median being over its 7 or 9 batches. **Band (plan Step 3):** |Δ| ≤ 2 ns
while the develop median is ≤ 100 ns, and ≤ 2 % above that. The native Triton columns
are controls, not part of the band.

### Instrumentation

A scratch script patched the two exports only. These are the exact diffs of each
patched `bench_launch.py` against its commit's file (the `/dev/fd/63` side). Develop:

```diff
--- /dev/fd/63	2026-11-30 01:50:11.313788709 +0800
+++ /tmp/intj-ab2/develop/benchmarks/bench_launch.py	2026-11-30 01:50:11.308788676 +0800
@@ -28,6 +28,8 @@
 import tempfile
 import time
 
+_RAW: list = []  # A/B instrumentation
+
 import torch
 import triton
 import triton.language as tl
@@ -84,6 +86,7 @@
         elapsed = time.perf_counter_ns() - start
         sync()
         samples.append(elapsed / iters)
+    _RAW.append(samples)
     return statistics.median(samples)
 
 
@@ -102,9 +105,29 @@
             fn(*first)
             fn(*second)
         samples.append((time.perf_counter_ns() - start) / (2 * iters))
+    _RAW.append(samples)
     return statistics.median(samples)
 
 
+def check_outputs(launcher, device, stream, x, y, n, a, block):
+    """Checks one Triton and one INTJ `grid=(1,)` launch into fresh outputs.
+
+    Runs before timing: the timed launches write `o` and are not read back.
+    """
+    want = x[:block] + y[:block] * a
+    runs = (
+        ("triton", lambda o: noop[(1,)](x, y, o, n, a, block)),  # pyright: ignore[reportArgumentType]
+        ("intj", lambda o: launcher(device, stream, (1,), x, y, o, n, a, block)),
+    )
+    for name, run in runs:
+        o = torch.zeros_like(x)
+        run(o)
+        torch.cuda.synchronize()
+        torch.testing.assert_close(o[:block], want, msg=lambda m, name=name: f"{name}: {m}")
+        assert not o[block:].any(), f"{name} wrote past BLOCK"
+    print(f"outputs checked: triton and intj, {block} values each")
+
+
 def bench_readme(iters, batches):
     """Prints the README comparison of Triton and INTJ launches.
 
@@ -133,8 +156,10 @@
         access_rows.append((mode.name.lower(), decode_ns, build_s))
 
     launcher = make_launcher(noop)
+    print("AUTO_MODE", __import__("intj.render.module", fromlist=["_"])._resolve_torch_access_mode(None, confirmed=True).name)
     device = torch.cuda.current_device()
     stream = torch.cuda.current_stream().cuda_stream
+    check_outputs(launcher, device, stream, x, y, n, 1.5, 128)
     print(f"mode=readme; {iters} calls × {batches} batches; median")
     print(f"{'path':>12} {'triton us':>11} {'intj us':>10} {'speedup':>9}")
     for label, grid in (("grid=(1,)", (1,)), ("grid=(0,)", (0,))):
@@ -413,6 +438,7 @@
 
 
 if __name__ == "__main__":
+    print("INTJ_FILE", __import__("intj").__file__)
     parser = argparse.ArgumentParser(description=__doc__)
     parser.add_argument(
         "--no-gpu", action="store_true", help="decode and cache on the host only"
@@ -458,3 +484,4 @@
         bench_dynamic(options.iters, options.batches)
     else:
         main(options.iters, options.batches, options.no_gpu)
+    print("RAW " + __import__("json").dumps(_RAW))
```

Simplified:

```diff
--- /dev/fd/63	2026-11-30 01:50:11.537790162 +0800
+++ /tmp/intj-ab2/simplified/benchmarks/bench_launch.py	2026-11-30 01:50:11.532790129 +0800
@@ -30,6 +30,8 @@
 import tempfile
 import time
 
+_RAW: list = []  # A/B instrumentation
+
 import torch
 import triton
 import triton.language as tl
@@ -75,6 +77,7 @@
         elapsed = time.perf_counter_ns() - start
         sync()
         samples.append(elapsed / iters)
+    _RAW.append(samples)
     return statistics.median(samples)
 
 
@@ -93,9 +96,29 @@
             fn(*first)
             fn(*second)
         samples.append((time.perf_counter_ns() - start) / (2 * iters))
+    _RAW.append(samples)
     return statistics.median(samples)
 
 
+def check_outputs(launcher, device, stream, x, y, n, a, block):
+    """Checks one Triton and one INTJ `grid=(1,)` launch into fresh outputs.
+
+    Runs before timing: the timed launches write `o` and are not read back.
+    """
+    want = x[:block] + y[:block] * a
+    runs = (
+        ("triton", lambda o: noop[(1,)](x, y, o, n, a, block)),  # pyright: ignore[reportArgumentType]
+        ("intj", lambda o: launcher(device, stream, (1,), x, y, o, n, a, block)),
+    )
+    for name, run in runs:
+        o = torch.zeros_like(x)
+        run(o)
+        torch.cuda.synchronize()
+        torch.testing.assert_close(o[:block], want, msg=lambda m, name=name: f"{name}: {m}")
+        assert not o[block:].any(), f"{name} wrote past BLOCK"
+    print(f"outputs checked: triton and intj, {block} values each")
+
+
 def bench_readme(iters, batches):
     """Prints the README comparison of Triton and INTJ launches.
 
@@ -118,6 +141,7 @@
     decode_ns = bench(launcher.__self__._C_spec_key, (0, *args), iters, batches, sync)
     device = torch.cuda.current_device()
     stream = torch.cuda.current_stream().cuda_stream
+    check_outputs(launcher, device, stream, x, y, n, 1.5, 128)
     print(f"mode=readme; {iters} calls × {batches} batches; median")
     print(f"{'path':>12} {'triton us':>11} {'intj us':>10} {'speedup':>9}")
     for label, grid in (("grid=(1,)", (1,)), ("grid=(0,)", (0,))):
@@ -303,6 +327,7 @@
 
 
 if __name__ == "__main__":
+    print("INTJ_FILE", __import__("intj").__file__)
     parser = argparse.ArgumentParser(description=__doc__)
     parser.add_argument(
         "--no-gpu", action="store_true", help="decode and cache on the host only"
@@ -341,3 +366,4 @@
         bench_dynamic(options.iters, options.batches)
     else:
         main(options.iters, options.batches, options.no_gpu)
+    print("RAW " + __import__("json").dumps(_RAW))
```

## Results

| mode | row | develop ns | simplified ns | Δ ns | Δ % | band ns | result |
|---|---|---:|---:|---:|---:|---:|---|
| readme | decode static_compile | 156.79 | 156.93 | +0.15 | +0.09 | 3.14 | in band |
| readme | grid=(1,) triton | 19383.42 | 19603.50 | +220.08 | +1.14 | 387.67 | control |
| readme | grid=(1,) intj | 3115.18 | 3013.88 | -101.30 | -3.25 | 62.30 | out of band |
| readme | grid=(0,) triton | 15946.16 | 16189.15 | +242.99 | +1.52 | 318.92 | control |
| readme | grid=(0,) intj | 44.75 | 47.25 | +2.50 | +5.59 | 2.00 | out of band |
| lastkey | 4 repeat | 51.45 | 50.52 | -0.93 | -1.80 | 2.00 | in band |
| lastkey | 4 alternate | 53.80 | 53.29 | -0.51 | -0.94 | 2.00 | in band |
| lastkey | 16 repeat | 84.21 | 84.55 | +0.34 | +0.41 | 2.00 | in band |
| lastkey | 16 alternate | 87.82 | 87.84 | +0.02 | +0.02 | 2.00 | in band |
| lastkey | 32 repeat | 132.58 | 135.85 | +3.26 | +2.46 | 2.65 | out of band |
| lastkey | 32 alternate | 145.19 | 146.56 | +1.37 | +0.94 | 2.90 | in band |

Per-round process medians (ns):

| row | develop r1, r2, r3 | simplified r1, r2, r3 |
|---|---|---|
| decode static_compile | 160.32, 156.79, 155.58 | 164.45, 156.93, 156.54 |
| grid=(1,) triton | 19383.42, 19381.73, 19611.69 | 19615.46, 19320.31, 19603.50 |
| grid=(1,) intj | 3115.18, 3117.52, 3085.41 | 3013.88, 3070.22, 2975.30 |
| grid=(0,) triton | 15946.16, 15923.11, 16107.28 | 16189.15, 16004.08, 16197.17 |
| grid=(0,) intj | 44.75, 44.54, 47.42 | 47.25, 47.98, 46.09 |
| 4 repeat | 52.23, 50.53, 51.45 | 52.34, 50.49, 50.52 |
| 4 alternate | 55.10, 53.50, 53.80 | 54.98, 53.29, 53.21 |
| 16 repeat | 84.87, 84.21, 83.97 | 84.87, 84.55, 84.45 |
| 16 alternate | 87.95, 86.58, 87.82 | 88.16, 87.84, 87.66 |
| 32 repeat | 132.58, 132.77, 131.38 | 136.89, 135.85, 134.70 |
| 32 alternate | 147.12, 145.19, 139.96 | 146.77, 146.56, 146.11 |

**What the bisect and the counters show for the three out-of-band rows:**
- **`grid=(1,)` intj** (the candidate faster by 101 ns) is not persistent. The bisect
  measures `f1e460a` at +8.90 ns against a 62.35 ns band.
- **`grid=(0,)` intj** is not persistent either. The bisect measures +1.58 ns (band
  2.00), a +1.6 ns step at Task 5's commit, and Round 12's A/B measured +1.46 ns. The
  counters find 315 instructions per call against develop's 314, and equal cycles
  (about 64 per call) in isolation.
- **`--last-key` 32 repeat** is persistent: +2.89 ns in the bisect, entering at Task 2
  (+6.31 ns), peaking at Task 3 (+9.82 ns) and shrinking from Task 5 on. The work does
  not change: every tree runs 1927 user-space instructions per call. Only cycles move,
  from 355 on develop to 363–384 on the task commits. Rebuilding the same sources with
  `-falign-functions=64` makes develop about 20 cycles slower and leaves simplified
  about 17 cycles faster than develop. Adding `-falign-jumps=32 -falign-loops=32`
  flips it back to simplified about 12 cycles slower. The delta follows code
  placement, not a change in Tasks 1–7, so there is no source change to revert. The
  2026-11-24 review-fixes journal found the same 32-argument layout sensitivity.
  The placement journal tests this directly: shifts within 128 bytes still leave
  simplified +3.79 ns slower, while 16 placements across a page give −0.28 ns.

**First build** (`make_launcher` through `module_of`, the one-shot `build s` timer):
- cold, round 1: 2.80 s on develop (`static_compile`, built after `runtime_shim`'s
  1.76 s) and 3.25 s on the candidate;
- warm, rounds 2 and 3: 0.01–0.02 s on both.

The build time is reported here, not banded. The candidate builds only
`STATIC_COMPILE`.

## Raw rounds

Every process's `RAW` line, verbatim and in run order. Each inner list holds one row's
per-batch samples (ns/call), with the rows named in the comment above the line.

```text
# develop, round 1, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[159.4599, 167.12355, 158.69975, 166.1975, 160.68615, 163.5017, 159.19655], [163.1094, 165.36095, 160.32165, 166.01025, 160.0216, 157.2352, 153.04565], [990.02735, 981.2237, 977.68295, 976.27245, 984.5143, 973.68845, 972.78875], [19567.0226, 19489.5763, 19341.34955, 19408.9355, 19383.4223, 19380.25415, 19331.015], [3106.80135, 3098.2216, 3114.2527, 3129.3315, 3125.5695, 3115.6429, 3115.1786], [15944.24545, 15950.6903, 15946.15955, 15941.9158, 16014.9333, 15932.63885, 16001.3037], [44.53265, 45.03585, 44.5008, 44.7509, 44.5872, 45.112, 44.7854]]
# develop, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.19692, 52.737035, 52.241925, 52.16844, 52.272045, 52.16137, 52.1745, 52.25102, 52.228935], [55.84086, 55.160015, 55.395435, 55.096085, 55.102185, 54.904215, 55.018465, 55.07639, 55.094955], [84.984075, 83.666565, 83.631985, 83.472415, 83.574805, 84.86938, 84.89692, 84.870835, 84.91233], [87.95091, 86.67722, 86.573355, 86.558265, 86.426335, 87.99714, 87.947695, 88.142685, 88.069755], [132.7525, 131.23336, 132.584505, 193.21166, 132.48948, 133.1841, 130.945865, 134.57962, 131.26726], [147.479375, 147.118665, 149.54763, 145.30287, 148.699435, 148.58653, 144.89017, 146.53476, 146.095675]]
# simplified, round 1, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[164.5805, 162.92735, 163.90075, 164.71545, 163.70855, 164.7386, 164.4485], [21101.0535, 19615.45575, 21256.10015, 19450.76475, 20674.30035, 19519.74305, 19357.9979], [4796.56805, 3018.31695, 2993.37775, 3013.88205, 3012.20145, 2987.75475, 3023.01115], [16187.2024, 20758.11245, 16743.16305, 16175.11465, 17970.26165, 16189.14705, 16133.42095], [46.152, 47.25335, 47.4209, 47.44155, 47.57245, 46.2486, 46.5344]]
# simplified, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.47278, 52.51946, 52.31186, 52.36569, 52.338085, 52.34286, 52.31571, 52.243795, 52.3662], [54.99959, 55.106555, 54.95227, 54.92655, 55.027285, 55.043385, 54.97736, 54.9388, 54.94616], [85.112665, 84.73546, 84.68659, 84.896445, 84.876415, 84.869435, 84.80407, 84.82573, 84.885295], [88.15178, 88.43742, 88.1362, 88.160945, 88.02017, 88.158285, 88.31234, 88.220755, 88.148375], [137.495105, 136.206915, 136.609205, 136.974175, 134.559665, 137.210475, 137.803355, 136.893145, 136.6362], [146.71722, 146.77425, 146.54661, 148.171555, 148.13344, 147.104825, 147.30588, 144.963285, 145.21994]]
# develop, round 2, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[159.04715, 158.2151, 159.14045, 158.7522, 160.8476, 158.45895, 157.89545], [156.16975, 159.5958, 155.2524, 160.25685, 156.7876, 159.31045, 155.5611], [925.7504, 914.17165, 926.1546, 913.9402, 899.04505, 915.26435, 910.89355], [19514.15455, 19538.68515, 19350.5825, 19361.54315, 19369.7903, 19381.72795, 19398.0328], [3125.9474, 3108.3874, 3123.16045, 3118.57885, 3112.78695, 3117.52285, 3112.33035], [15923.1091, 15920.2833, 15919.82195, 15925.93035, 15923.76535, 15924.1045, 15914.1181], [44.52165, 44.5382, 44.49695, 44.61345, 44.59885, 44.4947, 45.2607]]
# develop, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.65666, 50.506, 50.605845, 50.531685, 50.54388, 50.45368, 50.578045, 50.49686, 50.365765], [53.43365, 53.33772, 53.41689, 53.49952, 53.54327, 53.55186, 53.4387, 53.725735, 53.56582], [83.66962, 84.348585, 84.281045, 84.216465, 84.212545, 83.662105, 83.695325, 84.577545, 83.741425], [86.508015, 87.214795, 87.0844, 87.371395, 87.429045, 86.57485, 86.50454, 86.5845, 86.571915], [132.30237, 132.02754, 132.15653, 133.759815, 132.77087, 133.11562, 133.396665, 132.981205, 132.33395], [143.457515, 146.723, 145.910845, 144.570315, 144.21502, 147.59407, 146.90133, 145.18602, 143.00322]]
# simplified, round 2, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[157.92555, 156.87645, 156.93425, 156.5971, 155.99965, 157.22375, 157.43695], [19511.5226, 19375.4131, 19293.6045, 19386.38725, 19320.31185, 19291.6859, 19306.23775], [3054.9432, 3053.42735, 3055.5694, 3070.2173, 3113.87205, 3095.5593, 3109.3685], [16014.0272, 16015.331, 16008.60465, 16004.07545, 15992.24145, 15993.62695, 16003.39825], [48.4921, 48.14325, 47.7823, 47.9792, 47.8863, 48.5071, 47.80015]]
# simplified, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.5339, 50.64411, 50.53077, 50.4899, 50.473595, 50.58765, 50.44058, 50.49045, 50.466045], [53.266625, 53.18075, 53.291115, 53.29288, 53.204265, 53.216055, 53.314255, 53.306945, 53.358425], [85.86911, 84.80698, 84.749415, 84.619925, 84.48271, 84.44768, 84.553815, 84.480155, 84.4976], [87.84932, 87.77886, 87.842945, 87.855495, 87.82549, 87.96193, 87.798775, 87.809785, 87.862055], [135.93058, 137.46502, 137.13825, 134.388175, 135.788745, 133.7505, 135.847205, 136.78125, 134.254465], [144.552445, 148.45892, 146.008105, 145.68426, 146.93204, 148.015135, 146.556915, 146.29477, 147.312235]]
# develop, round 3, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[156.3309, 157.5946, 157.609, 157.77155, 157.27785, 158.0639, 156.20525], [154.66455, 159.31, 155.77015, 158.168, 155.5809, 148.4315, 146.3064], [920.621, 906.30865, 898.14685, 909.6194, 904.15025, 907.986, 909.9347], [19687.33005, 19763.387, 19640.0831, 19611.6856, 19512.17695, 19454.79705, 19420.10185], [3177.9914, 3174.1862, 3125.70595, 3085.40765, 3047.32195, 3015.753, 3003.9023], [16082.6196, 16115.868, 16107.2806, 16115.3304, 16101.33535, 16113.84455, 16096.63275], [47.39405, 47.14205, 47.49365, 47.4687, 47.45345, 47.4215, 47.3614]]
# develop, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.517615, 51.95978, 50.713545, 51.8209, 50.557835, 51.832945, 50.622065, 51.803535, 51.44828], [53.6217, 54.86891, 53.606495, 54.939375, 53.591525, 54.837875, 53.796185, 54.788545, 53.600165], [83.97139, 85.174305, 85.113485, 85.16139, 85.161145, 83.77028, 83.722095, 83.83542, 83.699775], [86.883185, 88.270655, 88.266305, 88.22972, 88.28363, 87.823775, 87.11175, 86.63068, 86.787685], [131.621965, 131.50043, 131.270105, 131.32133, 131.634585, 131.72962, 131.240935, 131.260005, 131.382655], [141.0741, 139.127265, 139.6565, 141.249665, 140.2475, 140.24627, 139.397025, 139.889315, 139.96146]]
# simplified, round 3, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[156.5009, 154.86205, 156.5353, 156.77065, 156.89895, 156.37665, 156.90615], [19791.5066, 19599.3473, 19607.1455, 19558.6503, 19603.50095, 19616.2101, 19575.83575], [2975.2952, 2983.80945, 3010.8273, 2982.5987, 2953.0132, 2932.7002, 2963.2229], [16202.25465, 16197.65085, 16196.78215, 16197.16665, 16187.92715, 16163.19825, 16201.74895], [45.84935, 46.12495, 46.17695, 46.41455, 45.89775, 45.52375, 46.09]]
# simplified, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.520155, 50.712085, 50.53344, 50.464955, 50.53974, 50.52278, 50.515635, 50.67411, 50.390035], [52.958905, 53.05481, 53.039935, 53.213705, 53.21551, 53.242045, 53.149315, 54.35723, 53.439955], [84.419515, 84.52488, 84.51162, 84.453585, 84.44576, 84.471305, 84.267155, 84.32275, 84.339195], [87.67329, 87.686945, 87.70114, 87.545925, 87.66209, 87.655635, 87.60945, 87.62064, 87.688185], [134.69734, 133.30946, 133.137115, 134.22405, 136.666555, 135.05722, 135.76307, 136.990905, 132.69633], [145.01482, 146.39077, 142.357345, 147.29337, 146.561605, 146.03089, 146.114275, 146.06428, 148.189935]]
```
