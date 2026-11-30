# Simplified branch: `develop` `376e6ca` vs `simplified` `9aaef09` (index 0)

Task 8 of the simplified-intj plan, on the product commit with the codegen correction
[`2026-11-30_simplified-codegen_0_9aaef09.md`](2026-11-30_simplified-codegen_0_9aaef09.md)
(`-freorder-blocks-algorithm=simple`, tree `282de2e`) on top of the Round 14 Task 7
correction `1598e61`. The Step 3 statistic: per row, the median of three rounds'
per-process medians (from `RAW`, full precision), with the band ±2 ns, or ±2 % above
100 ns.

**Flagged run.** The lock's GPU carried outside load at pick time (lock line below). The host-only `--last-key` rows run on CPU 0 and do not touch the GPU; the `--readme` `grid=(1,)` rows dispatch on the busy GPU and are not usable (the Triton control rows move too).

## Results

| mode | row | develop ns | simplified ns | Δ ns | Δ % | band ns | result |
|---|---|---:|---:|---:|---:|---:|---|
| readme | decode static_compile | 156.83 | 159.50 | +2.66 | +1.70 | 3.14 | in band |
| readme | grid=(1,) triton | 19943.94 | 20821.22 | +877.28 | +4.40 | 398.88 | control |
| readme | grid=(1,) intj | 3357.14 | 4106.99 | +749.85 | +22.34 | 67.14 | OUT OF BAND |
| readme | grid=(0,) triton | 16175.74 | 16380.49 | +204.75 | +1.27 | 323.51 | control |
| readme | grid=(0,) intj | 44.61 | 45.97 | +1.36 | +3.05 | 2.00 | in band |
| lastkey | 4 repeat | 50.74 | 50.95 | +0.21 | +0.41 | 2.00 | in band |
| lastkey | 4 alternate | 53.56 | 54.89 | +1.33 | +2.49 | 2.00 | in band |
| lastkey | 16 repeat | 83.79 | 84.50 | +0.71 | +0.85 | 2.00 | in band |
| lastkey | 16 alternate | 86.86 | 87.41 | +0.55 | +0.63 | 2.00 | in band |
| lastkey | 32 repeat | 132.71 | 130.60 | -2.11 | -1.59 | 2.65 | in band |
| lastkey | 32 alternate | 143.96 | 135.55 | -8.41 | -5.84 | 2.88 | OUT OF BAND |

Per-round medians (ns):
- readme decode static_compile: develop 167.28, 155.19, 156.83; simplified 168.88, 157.59, 159.50
- readme grid=(1,) triton: develop 19943.94, 20045.10, 19924.07; simplified 20861.10, 20821.22, 20122.88
- readme grid=(1,) intj: develop 3350.83, 3620.68, 3357.14; simplified 3838.10, 4106.99, 12013.45
- readme grid=(0,) triton: develop 15983.09, 16348.60, 16175.74; simplified 16380.49, 16470.68, 16347.69
- readme grid=(0,) intj: develop 44.61, 44.76, 44.60; simplified 45.97, 45.95, 46.00
- lastkey 4 repeat: develop 52.37, 50.62, 50.74; simplified 52.63, 50.54, 50.95
- lastkey 4 alternate: develop 56.01, 53.56, 53.53; simplified 55.46, 53.43, 54.89
- lastkey 16 repeat: develop 83.79, 83.71, 84.31; simplified 84.50, 84.43, 84.68
- lastkey 16 alternate: develop 86.86, 86.72, 87.10; simplified 87.40, 87.41, 87.48
- lastkey 32 repeat: develop 132.89, 131.87, 132.71; simplified 130.96, 130.60, 130.52
- lastkey 32 alternate: develop 143.11, 144.90, 143.96; simplified 135.66, 135.55, 135.49

SOME INTJ ROW OUT OF BAND

The first build (`build s`, `make_launcher` through `module_of`, fresh `TRITON_HOME`
per side): develop round 1: 2.80 s; develop round 2: 0.01 s; develop round 3: 0.01 s; simplified round 1: 3.19 s; simplified round 2: 0.02 s; simplified round 3: 0.02 s.

## Reading

- **`--last-key` (host-only, valid under GPU load).** 32 repeat, the row the Round 13
  review kept open, is in band at −2.11 ns (band 2.65). Four other rows are in band.
  **32 alternate is outside on the fast side at −8.41 ns** (band 2.88). The codegen
  journal's counters explain it: develop's default build pays 335–536 legacy-decoder
  uops per call on that row, and `9aaef09` pays 3–4. That is the AC-6 question for
  the reviewer.
- **`--readme`.** Decode (+2.66 ns, band 3.14) and `grid=(0,)` intj (+1.36 ns,
  band 2.00) are in band. `grid=(1,)` intj (+750 ns) is not usable: it dispatches on
  the busy GPU, and the Triton control row moved by +877 ns too, with one candidate
  round at 12.0 µs. A clean rerun waits for an idle GPU (`r14_wait_then_ab.sh`).

## Ruling (project owner, 2026-11-30)

Recorded in the run's goal tracker, verbatim:

> The project owner accepts these two rows' deviation from `develop`, slower or faster,
> as code-layout variance. [...] keep `9aaef09` (`-freorder-blocks-algorithm=simple` in
> `digest_flags`); it removes the placement sensitivity rather than tuning around it,
> and is accepted. Make no further code-generation or build-flag changes to land either
> row. Record their measured deltas, `9aaef09`, and this ruling in the Task 8 journal.
> Every other row stays held to the band.

The two rows it covers, `--last-key` 32 repeat and 32 alternate, `9aaef09` − develop
(ns):

| measurement | 32 repeat | 32 alternate |
|---|---:|---:|
| this A/B (3 rounds, default build) | −2.11 (band 2.65) | −8.41 (band 2.88) |
| codegen journal, default build (3 rounds) | −0.54 (band 2.63) | −4.99 (band 2.82) |
| codegen journal, median over 16 placements | −2.79 (band 2.69) | −7.97 (band 2.89) |
| before `9aaef09` (`f1e460a` A/B / bisect) | +3.26 / +2.89 | +1.37 / +1.78 |

Every other row stays held to the band. In this run the four other `--last-key` rows,
decode and `grid=(0,)` intj are in band. `grid=(1,)` intj still needs the clean rerun.

## Environment

- Baseline: `develop` `376e6ca` (`git archive develop`); candidate: `simplified`
  `9aaef09` (`git archive 9aaef09`), in `/tmp/intj-ab3/<side>`.
- **Output validation before timing.** Each `--readme` process ran `check_outputs`
  (one Triton and one intj `grid=(1,)` launch into zeroed outputs, 128 values against
  `x + y * a`, nothing past `BLOCK`): 6 of 6 printed
  `outputs checked: triton and intj, 128 values each`.
- **Provenance.** 12 of 12 processes printed their own export's `INTJ_FILE`;
  develop's three readme runs resolved `AUTO_MODE STATIC_COMPILE`.
- **Lock.** `gpu-lock: GPU 4, WARNING: 100% busy, 158493 MiB VRAM used by processes outside gpu-lock; timings may be skewed` for all 12 processes, on `taskset -c 0`. CPU 0 and its SMT
  sibling 112 had no thread above 1 % before the run.
- **Start:** 2026-11-30T15:30:32+08:00 |  15:30:32 up 53 days,  1:03,  0 user,  load average: 28.26, 25.73, 24.09
- **End:** 2026-11-30T15:34:34+08:00 |  15:34:34 up 53 days,  1:07,  0 user,  load average: 21.15, 21.62, 22.72
- **GPU use at start:** 100 100 100 100 100 100 100 100
- **Software.** Python 3.12.3, Torch `2.14.0.dev20260804+rocm7.1`, Triton `3.8.0`,
  g++ 13.3.0; a fresh `TRITON_HOME` per side. CUDA: untested (README unchanged:
  untested on this branch, last full run at `develop` `376e6ca`).

## Command

`r14_ab_run.sh` (the plan's Step 2 loop), run under one `gpu-lock.sh` lock; the clean
run is started by `r14_wait_then_ab.sh` once a GPU reads idle on two checks 60 s apart:

```bash
#!/usr/bin/env bash
# Task 8 Step 2 (Round 14): three rounds, develop then simplified, under the one GPU lock held by the caller.
set -u
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
for round in 1 2 3; do
  for side in develop simplified; do
    cd /tmp/intj-ab3/$side
    TRITON_HOME=/tmp/intj-ab3/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --readme --iters 20000 --batches 7 \
      > /tmp/intj-ab3/$side-readme-$round.txt 2>&1
    TRITON_HOME=/tmp/intj-ab3/home-$side PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python benchmarks/bench_launch.py --last-key --iters 100000 --batches 9 \
      > /tmp/intj-ab3/$side-lastkey-$round.txt 2>&1
  done
done
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
```

```bash
#!/usr/bin/env bash
# Waits (up to 4 h) for a GPU idle on two checks 60 s apart, then runs the A/B under its lock (Round 14).
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
L=/tmp/hmz-home-21tschvm/hmz-home-orlmusbv/skills/locking-gpus/scripts/gpu-lock.sh
idle() { rocm-smi --showuse 2>/dev/null | awk -F': ' '/GPU use/ {gsub(/[^0-9]/,"",$3); if ($3+0 < 3) {sub(/GPU\[/,"",$1); sub(/\].*/,"",$1); print $1}}'; }
previous=""
for i in $(seq 1 240); do
  now=$(idle | tr '\n' ' ')
  echo "$(date -Is) idle: [$now]" >> $W/r14-ab-wait.txt
  for g in $now; do
    case " $previous " in *" $g "*)
      echo "$(date -Is) running on GPU $g" >> $W/r14-ab-wait.txt
      rm -rf /tmp/intj-ab3/*.txt /tmp/intj-ab3/home-*
      { date -Is; uptime; rocm-smi --showuse 2>/dev/null | grep "GPU use"; } > $W/r14-ab-env-start.txt
      GPU_LOCK_GPUS="$g" timeout 5400 bash $L bash $W/r14_ab_run.sh > $W/r14-ab-run.txt 2>&1
      echo "exit=$?" >> $W/r14-ab-run.txt
      { date -Is; uptime; rocm-smi --showuse 2>/dev/null | grep "GPU use"; } > $W/r14-ab-env-end.txt
      exit 0;;
    esac
  done
  previous=$now
  sleep 60
done
echo "$(date -Is) gave up: no idle GPU" >> $W/r14-ab-wait.txt
```

### Instrumentation (both exports, scratch only)

`r13_ab_instrument.py`, applied with `check_outputs` from `r13_ab_check.py.txt` (the
function `bench_launch.py` carries since Task 8):

```python
"""Scratch-only instrumentation for the Task 8 A/B (Round 13), applied to both exports.

Usage: python r13_ab_instrument.py EXPORT_DIR {develop|simplified} CHECK_FILE
- `check_outputs` (CHECK_FILE, the code committed to bench_launch.py with Task 8)
  runs one Triton and one INTJ grid=(1,) launch into fresh outputs and checks the
  128 values against x + y * a, before any timing;
- every `bench`/`bench_pair` keeps its per-batch samples, printed as one
  `RAW <json>` line at exit;
- `INTJ_FILE` prints the imported intj's path; develop also prints `AUTO_MODE`.
"""
import pathlib
import sys

root, side, check = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3]).read_text()
p = root / "benchmarks/bench_launch.py"
t = p.read_text()


def sub(old, new, count=1):
    global t
    assert t.count(old) == count, (old[:60], t.count(old))
    t = t.replace(old, new)


sub("import time\n", "import time\n\n_RAW: list = []  # A/B instrumentation\n")
sub("    return statistics.median(samples)\n", "    _RAW.append(samples)\n    return statistics.median(samples)\n", 2)
if "def check_outputs(" not in t:
    sub("def bench_readme(iters, batches):\n", check + "def bench_readme(iters, batches):\n")
    sub("    stream = torch.cuda.current_stream().cuda_stream\n    print(f\"mode=readme;",
        "    stream = torch.cuda.current_stream().cuda_stream\n"
        "    check_outputs(launcher, device, stream, x, y, n, 1.5, 128)\n"
        "    print(f\"mode=readme;")
sub('if __name__ == "__main__":\n', 'if __name__ == "__main__":\n    print("INTJ_FILE", __import__("intj").__file__)\n')
t = t.rstrip("\n") + '\n    print("RAW " + __import__("json").dumps(_RAW))\n'
if side == "develop":
    sub("    launcher = make_launcher(noop)\n    device = torch.cuda.current_device()\n",
        "    launcher = make_launcher(noop)\n"
        '    print("AUTO_MODE", __import__("intj.render.module", fromlist=["_"])._resolve_torch_access_mode(None, confirmed=True).name)\n'
        "    device = torch.cuda.current_device()\n")
p.write_text(t)
print("instrumented", p)
```

```python
def check_outputs(launcher, device, stream, x, y, n, a, block):
    """Checks one Triton and one INTJ `grid=(1,)` launch into fresh outputs.

    Runs before timing: the timed launches write `o` and are not read back.
    """
    want = x[:block] + y[:block] * a
    runs = (
        ("triton", lambda o: noop[(1,)](x, y, o, n, a, block)),  # pyright: ignore[reportArgumentType]
        ("intj", lambda o: launcher(device, stream, (1,), x, y, o, n, a, block)),
    )
    for name, run in runs:
        o = torch.zeros_like(x)
        run(o)
        torch.cuda.synchronize()
        torch.testing.assert_close(o[:block], want, msg=lambda m, name=name: f"{name}: {m}")
        assert not o[block:].any(), f"{name} wrote past BLOCK"
    print(f"outputs checked: triton and intj, {block} values each")
```

## Raw rounds

Every process's `RAW` line, verbatim and in run order. Each inner list holds one row's
batch medians in ns per call.

```text
# develop, round 1, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[157.84515, 158.16465, 159.17625, 157.26505, 157.97045, 157.21195, 157.4924], [168.38315, 166.3704, 160.94205, 167.27565, 162.60125, 174.2332, 171.9789], [913.8242, 919.57315, 914.14865, 908.04575, 911.587, 909.7824, 909.20475], [19943.9428, 19891.4845, 19994.5212, 19977.9426, 19906.36405, 20020.52005, 19818.14025], [3411.13755, 3399.49695, 3372.87835, 3347.469, 3350.8317, 3344.735, 3343.66865], [15967.48755, 15965.955, 15996.73065, 15983.08835, 15988.0961, 15946.58935, 16056.2745], [44.54715, 44.7366, 44.61405, 44.7671, 44.5782, 44.6804, 44.5178]]
# develop, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.45052, 52.383435, 52.885315, 52.36991, 52.474295, 52.25074, 52.138765, 52.16147, 52.328115], [56.007515, 55.21576, 57.395155, 55.353055, 55.282235, 62.449965, 56.0724, 55.220145, 56.066665], [83.750905, 83.83894, 84.010715, 83.799965, 83.78699, 83.862975, 83.735705, 83.678975, 83.706585], [86.675855, 86.582045, 86.735135, 87.0949, 86.866115, 86.869725, 86.85843, 86.864585, 87.929795], [134.160445, 133.01406, 132.23167, 132.885135, 131.72771, 133.87541, 132.89176, 132.650285, 131.78148], [142.17394, 143.121495, 152.69648, 143.110855, 141.124705, 142.324475, 144.82828, 144.282305, 141.92347]]
# simplified, round 1, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[169.8892, 168.8758, 168.35065, 168.16885, 172.8944, 168.4034, 170.31485], [20868.50795, 21027.9584, 20890.13355, 20799.06255, 20861.10375, 20711.05365, 20682.89355], [3810.184, 3838.0973, 3830.75505, 3809.1156, 3906.41555, 4033.33605, 4034.1706], [16348.563, 16394.5016, 16380.49405, 16395.5077, 16352.64645, 16366.88075, 16545.5376], [46.25835, 46.1544, 46.05975, 45.9471, 45.6719, 45.9728, 45.87575]]
# simplified, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.69245, 52.931775, 52.61462, 52.633235, 52.69237, 52.625665, 52.56473, 52.618795, 52.552585], [55.28651, 55.53573, 55.424055, 55.621505, 55.490995, 55.45611, 55.403585, 55.42926, 55.61932], [84.59184, 84.63516, 84.535695, 84.389415, 84.495635, 84.34994, 84.395785, 84.403625, 84.523205], [87.40349, 87.336745, 87.44882, 87.4342, 87.240975, 87.30456, 87.47556, 87.47378, 87.353955], [131.585065, 130.956015, 130.904655, 130.95825, 130.593665, 131.009785, 130.97776, 130.825195, 130.868835], [135.670695, 135.90706, 135.607835, 135.79628, 135.615845, 135.59991, 135.886595, 135.66141, 135.55696]]
# develop, round 2, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[158.71445, 158.48705, 158.0702, 157.4557, 159.57425, 157.01545, 158.26915], [155.13735, 158.5582, 155.18695, 157.9715, 154.85025, 157.2036, 154.9173], [949.3991, 948.11935, 951.39325, 951.0581, 939.52355, 940.193, 956.48095], [20131.9977, 20016.6101, 20111.3065, 20005.90605, 20068.87115, 20045.0951, 19975.109], [3874.9587, 3620.6784, 3671.20405, 3556.1309, 3353.0266, 3630.47285, 3558.5297], [16309.9619, 16337.12325, 16381.15005, 16344.3673, 16348.6033, 16380.02555, 16359.03765], [44.71215, 44.5907, 44.7621, 44.577, 44.7722, 44.7978, 45.08465]]
# develop, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.58862, 50.544285, 50.579375, 50.619155, 50.632055, 50.69344, 50.675255, 50.688665, 50.46496], [53.506965, 53.559985, 53.555865, 53.629685, 53.57032, 53.69022, 53.525645, 53.49039, 53.522825], [84.032305, 83.840045, 83.7603, 83.699665, 83.70283, 83.86743, 83.711085, 83.707665, 83.65533], [86.819605, 86.671785, 86.72557, 86.66518, 86.95399, 86.75318, 86.599005, 86.723105, 86.63931], [134.355545, 131.48668, 131.484335, 131.404325, 133.39546, 132.45715, 132.268625, 131.02718, 131.8716], [144.460545, 143.540225, 142.29879, 147.79027, 144.90205, 145.0516, 148.98758, 142.973085, 145.084805]]
# simplified, round 2, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[157.59015, 161.18665, 158.92485, 156.3498, 159.59045, 157.39245, 157.2894], [20934.3269, 20970.46455, 20804.97475, 20821.2247, 20710.5429, 20886.58045, 20701.2749], [4076.79775, 4165.538, 4016.43685, 4066.0749, 4171.7617, 4169.0342, 4106.9926], [16470.68435, 16469.76655, 16519.72345, 16441.75275, 16475.027, 16471.93805, 16418.1535], [46.15885, 46.00385, 45.8484, 45.90815, 46.0943, 45.77935, 45.9493]]
# simplified, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.622655, 50.682235, 50.59793, 50.48061, 50.606, 50.46817, 50.47127, 50.541385, 50.531255], [53.46934, 53.394735, 53.42901, 53.357065, 53.44795, 53.342955, 53.366325, 53.51644, 53.519735], [84.368165, 84.491585, 84.38259, 84.49319, 84.737435, 84.443905, 84.393335, 84.429995, 84.39539], [87.7945, 87.463615, 87.411545, 87.46472, 87.32005, 87.27809, 87.49316, 87.20585, 87.384705], [130.693895, 130.45987, 130.643155, 130.601915, 130.55668, 130.535465, 130.750685, 130.53252, 130.640565], [135.86709, 135.533405, 135.4767, 135.342865, 135.796665, 135.483065, 135.55164, 137.62902, 135.796125]]
# develop, round 3, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[161.5027, 161.6393, 163.4426, 160.82205, 161.86235, 160.598, 160.4592], [156.8338, 161.91865, 157.16195, 161.576, 156.72505, 151.0775, 147.4282], [898.1073, 898.60535, 914.70965, 904.021, 905.71125, 906.19705, 910.7268], [19924.06505, 19934.3877, 19927.0936, 19932.28105, 19894.8134, 19892.41475, 19839.05315], [3442.48955, 3496.02055, 3389.6711, 3341.15665, 3357.14395, 3336.80965, 3345.8512], [16209.0039, 16190.30505, 16167.76695, 16173.6517, 16175.7421, 16158.6376, 16180.21405], [44.59945, 44.5627, 44.535, 44.60375, 44.8352, 44.5854, 44.6876]]
# develop, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.76336, 50.73124, 50.54864, 51.686, 52.146255, 50.50451, 50.765415, 50.74021, 50.58504], [53.52942, 53.5348, 53.602765, 53.61293, 53.594895, 53.41, 53.495865, 53.47059, 53.486865], [85.12037, 90.177635, 84.31127, 84.280355, 84.253155, 84.266305, 84.187295, 84.32238, 84.511265], [87.096955, 87.113005, 87.170365, 87.018445, 87.044455, 86.925815, 87.16446, 87.32627, 87.103165], [132.11225, 131.531085, 132.771055, 131.17311, 132.587055, 132.709665, 132.817615, 133.872975, 133.117225], [144.43931, 142.785585, 143.83212, 140.666555, 145.16297, 143.960225, 150.4981, 144.676265, 142.84003]]
# simplified, round 3, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[159.11235, 161.5956, 158.91715, 158.1915, 159.4959, 161.99245, 160.2581], [20131.2531, 20184.38295, 20165.20305, 20108.99425, 20122.878, 20046.67195, 19970.3692], [13073.99075, 13240.1991, 12013.4484, 10939.7443, 10738.92045, 10778.51685, 14992.6731], [16347.68665, 16339.1881, 16330.0811, 16348.99915, 16331.8267, 16350.9288, 16349.4704], [45.97225, 45.9403, 46.24955, 45.92515, 46.5472, 45.99665, 46.2559]]
# simplified, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.94627, 50.953515, 50.96193, 50.958885, 50.811245, 51.584205, 50.924425, 50.906375, 50.745435], [53.74649, 54.88778, 53.76435, 55.12692, 61.22307, 54.982075, 53.688725, 55.050015, 53.65332], [84.64493, 84.774035, 85.84761, 85.42804, 84.653035, 84.6793, 84.617115, 84.686255, 84.68417], [87.52556, 87.35573, 87.496025, 87.371895, 87.484775, 87.466795, 87.60974, 87.494285, 87.48411], [130.55827, 130.5488, 130.59184, 130.34653, 130.517425, 130.478195, 130.66198, 130.274845, 130.49355], [135.389555, 135.275685, 135.62378, 135.134085, 135.376995, 135.75114, 135.48873, 135.631355, 135.576225]]
```
