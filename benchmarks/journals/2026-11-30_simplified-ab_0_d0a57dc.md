# Simplified branch: `develop` `376e6ca` vs `simplified` `d0a57dc` (index 0)

Task 8 of the simplified-intj plan, on the final product `d0a57dc`: the Round 17
Task 7 correction, with the layout flag of
[`2026-11-30_simplified-codegen_0_9aaef09.md`](2026-11-30_simplified-codegen_0_9aaef09.md)
(`-freorder-blocks-algorithm=simple`, passed only to a compiler that takes it). The
Step 3 statistic: per row, the median of three rounds' per-process medians (from
`RAW`, full precision), with the band ±2 ns, or ±2 % above 100 ns.

## Results

| mode | row | develop ns | simplified ns | Δ ns | Δ % | band ns | result |
|---|---|---:|---:|---:|---:|---:|---|
| readme | decode static_compile | 157.24 | 158.74 | +1.50 | +0.96 | 3.14 | in band |
| readme | grid=(1,) triton | 19401.54 | 19496.20 | +94.67 | +0.49 | 388.03 | control |
| readme | grid=(1,) intj | 3103.96 | 3103.42 | -0.54 | -0.02 | 62.08 | in band |
| readme | grid=(0,) triton | 15960.66 | 16034.47 | +73.81 | +0.46 | 319.21 | control |
| readme | grid=(0,) intj | 44.64 | 46.26 | +1.62 | +3.63 | 2.00 | in band |
| lastkey | 4 repeat | 50.59 | 51.65 | +1.05 | +2.08 | 2.00 | in band |
| lastkey | 4 alternate | 53.69 | 53.47 | -0.23 | -0.42 | 2.00 | in band |
| lastkey | 16 repeat | 84.87 | 84.40 | -0.46 | -0.55 | 2.00 | in band |
| lastkey | 16 alternate | 87.90 | 87.30 | -0.60 | -0.69 | 2.00 | in band |
| lastkey | 32 repeat | 133.32 | 130.59 | -2.73 | -2.05 | 2.67 | outside band (owner ruling) |
| lastkey | 32 alternate | 148.01 | 135.56 | -12.45 | -8.41 | 2.96 | outside band (owner ruling) |

Per-round medians (ns):
- readme decode static_compile: develop 161.12, 154.95, 157.24; simplified 159.47, 158.74, 155.53
- readme grid=(1,) triton: develop 19358.36, 19563.19, 19401.54; simplified 19496.20, 19690.93, 19249.77
- readme grid=(1,) intj: develop 3125.34, 3103.96, 3090.47; simplified 3103.42, 3135.96, 3068.71
- readme grid=(0,) triton: develop 15907.34, 15960.66, 16057.23; simplified 16034.47, 16334.07, 15965.43
- readme grid=(0,) intj: develop 44.64, 44.66, 44.57; simplified 46.26, 48.48, 45.92
- lastkey 4 repeat: develop 53.32, 50.57, 50.59; simplified 52.31, 50.49, 51.65
- lastkey 4 alternate: develop 56.25, 53.69, 53.42; simplified 55.20, 53.47, 53.42
- lastkey 16 repeat: develop 85.05, 83.70, 84.87; simplified 84.65, 84.35, 84.40
- lastkey 16 alternate: develop 88.17, 86.74, 87.90; simplified 87.57, 87.30, 87.24
- lastkey 32 repeat: develop 133.56, 132.48, 133.32; simplified 130.59, 130.49, 130.62
- lastkey 32 alternate: develop 148.01, 145.72, 148.17; simplified 135.56, 135.48, 136.61

All seven intj rows held to the band are in band. The two outside it, the
32-argument `--last-key` rows, are accepted under the owner's ruling below.

**Reading.** All seven intj rows held to the band are in band: decode
(+1.50 ns, band 3.14), `grid=(1,)` (−0.54 ns, band 62.08), `grid=(0,)` (+1.62 ns,
band 2.00) and the four 4- and 16-argument `--last-key` rows (+1.05 to −0.60 ns).
The two rows outside it are the 32-argument `--last-key` rows the owner's ruling
below covers, and both are faster than `develop` (−2.73 ns and −12.45 ns). The
Triton control rows moved by less than 0.5 %. The lock carried no outside load,
and CPU 0 was 4.5 % and 3.5 % busy before and after the run.

The first build (`build s`, `make_launcher` through `module_of`, fresh `TRITON_HOME`
per side): develop round 1: 2.74 s; develop round 2: 0.01 s; develop round 3: 0.01 s; simplified round 1: 3.13 s; simplified round 2: 0.03 s; simplified round 3: 0.03 s.

## Ruling (project owner, 2026-11-30)

Recorded in the run's goal tracker, verbatim:

> The project owner accepts these two rows' deviation from `develop`, slower or faster,
> as code-layout variance. [...] keep `9aaef09` (`-freorder-blocks-algorithm=simple` in
> `digest_flags`); it removes the placement sensitivity rather than tuning around it,
> and is accepted. Make no further code-generation or build-flag changes to land either
> row. Record their measured deltas, `9aaef09`, and this ruling in the Task 8 journal.
> Every other row stays held to the band.

The two rows it covers, measured here (`d0a57dc` carries `9aaef09`'s flag):

| row | develop ns | simplified ns | Δ ns | band ns |
|---|---:|---:|---:|---:|
| 32 repeat | 133.32 | 130.59 | -2.73 | 2.67 |
| 32 alternate | 148.01 | 135.56 | -12.45 | 2.96 |

Every other intj row is held to the band in the table above.

## Environment

- Baseline: `develop` `376e6ca` (`git archive develop`); candidate: `simplified`
  `d0a57dc` (`git archive d0a57dc`), in `/tmp/intj-ab6/<side>`, each with the instrumentation below.
- **Instrumented sources** (sha256): develop `bench_launch.py` `7df5d6e279d88d5a3b12c1970162c93f29790984b612e5135bc5188e6e173e8d`,
  `intj/` `2ec37344414f831c41a70973d3b2709db958fe6d7b092841aec12ae502d97cd9`; simplified `bench_launch.py`
  `322c441b3dfc488242f138e6293e90f653407bd27f937019ce4325ea086696bd`, `intj/` `d1c1484632e7affb52754d861566e77fa6d75def771421a547a6310b239531ec`.
- **Hardware.** Intel(R) Xeon(R) Platinum 8480C; GPU 0: AMD Instinct MI308X; gfx942 (the driver's record,
  matched to the lock).
- **Tools, as the run recorded them.** `tools python=3.12.3 torch=2.14.0.dev20260804+rocm7.1 triton=3.8.0`. C++ compiler each export's
  `intj.render.build.compiler_path("c++")` resolved: develop: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0); simplified: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0).
- **Lock.** `gpu-lock: GPU 0`, held for all 12 processes, which ran on `taskset -c 0`.
- **CPU 0 and its SMT sibling 112, busy over 2 s** (from `/proc/stat`): before the
  run 4.5 % and 0.0 % (load 1.08 1.93 3.61); after it
  3.5 % and 0.0 % (load 2.08 2.09 3.31).
- **Validation** (`r17_validate_ab.py`, which accepted this run): one clean lock
  acquisition matching the GPU record, the 12 child exits in the driver's order, one
  provenance line per process naming its own export, the output check in each of the
  six `--readme` processes, develop's three `AUTO_MODE STATIC_COMPILE` lines, and
  finite positive samples in every expected row and batch.
- **Homes.** A fresh `TRITON_HOME` per side, removed before the run. CUDA: untested
  (README: untested on this branch, last full run at `develop` `376e6ca`).

## Command

`r17_ab_run.sh` (the plan's Step 2 loop) under one `gpu-lock.sh` lock, started by
`r17_wait_then_ab.sh` once a GPU reads idle on two checks 60 s apart:

```bash
#!/usr/bin/env bash
# Task 8 Step 2 (Round 17): three rounds, develop then simplified, under the one GPU lock held by
# the caller. Stops at the first child that fails. Records every child's exit code, the tools, the
# C++ compiler each export's intj resolves, the selected GPU, and CPU 0/112 load before and after.
set -u
V=${AB_PYTHON:-/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv/bin/python}
D=${AB_DIR:-/tmp/intj-ab6}
busy() { # cpu: busy percent over 2 s, from /proc/stat
  local a b; a=$(grep "^cpu$1 " /proc/stat); sleep 2; b=$(grep "^cpu$1 " /proc/stat)
  python3 - "$a" "$b" <<'EOF'
import sys
a, b = ([int(x) for x in s.split()[1:]] for s in sys.argv[1:3])
d = [y - x for x, y in zip(a, b)]
idle = d[3] + d[4]
print(f"{100.0 * (sum(d) - idle) / max(sum(d), 1):.1f}")
EOF
}
observe() { echo "cpu $1 cpu0=$(busy 0) cpu112=$(busy 112) load=$(cut -d' ' -f1-3 /proc/loadavg)"; }
observe start
echo "tools python=$($V -c 'import sys; print(sys.version.split()[0])' 2>/dev/null)" \
  "torch=$($V -c 'import torch; print(torch.__version__)' 2>/dev/null)" \
  "triton=$($V -c 'import triton; print(triton.__version__)' 2>/dev/null)"
for side in develop simplified; do
  cxx=$(cd $D/$side && PYTHONPATH=$PWD $V -c 'from intj.render.build import compiler_path; print(compiler_path("c++"))' 2>/dev/null)
  echo "cxx $side ${cxx:-?} $(${cxx:-false} --version 2>/dev/null | head -1)"
done
echo "gpu HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset} $(rocm-smi -d "${HIP_VISIBLE_DEVICES:-0}" --showproductname 2>/dev/null | grep -E 'Card Series|GFX Version' | sed 's/.*: *//' | tr -s ' \t' ' ' | paste -sd ';')"
run() { # side mode round args...
  local side=$1 mode=$2 round=$3; shift 3
  (cd $D/$side && TRITON_HOME=$D/home-$side PYTHONPATH=$PWD taskset -c 0 $V benchmarks/bench_launch.py "$@" \
     > $D/$side-$mode-$round.txt 2>&1)
  local rc=$?
  echo "rc $side $mode $round $rc"
  [ $rc -eq 0 ] || { echo "stopped: $side $mode $round exited $rc"; exit 1; }
}
for round in 1 2 3; do
  for side in develop simplified; do
    run $side readme $round --readme --iters 20000 --batches 7
    run $side lastkey $round --last-key --iters 100000 --batches 9
  done
done
observe end
```

```bash
#!/usr/bin/env bash
# Waits (up to 8 h) for a GPU idle on two checks 60 s apart, then runs the A/B under its lock (Round 17).
# A run counts only if r17_validate_ab.py accepts its log and outputs; otherwise it is moved aside.
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
L=/tmp/hmz-home-21tschvm/hmz-home-orlmusbv/skills/locking-gpus/scripts/gpu-lock.sh
PY=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv/bin/python
D=/tmp/intj-ab6
idle() { rocm-smi --showuse 2>/dev/null | awk -F': ' '/GPU use/ {gsub(/[^0-9]/,"",$3); if ($3+0 < 3) {sub(/GPU\[/,"",$1); sub(/\].*/,"",$1); print $1}}'; }
previous=""
for i in $(seq 1 480); do
  now=$(idle | tr '\n' ' ')
  echo "$(date -Is) idle: [$now]" >> $W/r17-ab-wait.txt
  for g in $now; do
    case " $previous " in *" $g "*)
      echo "$(date -Is) running on GPU $g" >> $W/r17-ab-wait.txt
      rm -rf $D/*.txt $D/home-*
      GPU_LOCK_TIMEOUT=600 GPU_LOCK_GPUS="$g" AB_DIR=$D timeout 5400 bash $L bash $W/r17_ab_run.sh > $W/r17-ab-run.txt 2>&1
      echo "exit=$?" >> $W/r17-ab-run.txt
      if verdict=$($PY $W/r17_validate_ab.py $W/r17-ab-run.txt $D); then
        echo "$(date -Is) accepted: $verdict" >> $W/r17-ab-wait.txt
        exit 0
      fi
      stamp=$(date +%H%M%S)
      echo "$(date -Is) discarded: $verdict" >> $W/r17-ab-wait.txt
      mkdir -p $D/discarded-$stamp && mv $D/*.txt $D/discarded-$stamp/ 2>/dev/null
      mv $W/r17-ab-run.txt $W/r17-ab-run-discarded-$stamp.txt
      previous=""
      continue 2;;
    esac
  done
  previous=$now
  sleep 60
done
echo "$(date -Is) gave up: no idle GPU" >> $W/r17-ab-wait.txt
```

### Instrumentation (both exports, scratch only)

`r13_ab_instrument.py`, applied with `check_outputs` from `r13_ab_check.py.txt`:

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
RAW [[168.24875, 165.2649, 165.98255, 159.74, 167.1165, 165.26185, 170.81715], [162.60795, 159.52325, 159.19225, 161.1223, 160.33155, 162.0319, 161.96095], [917.6524, 912.78275, 906.78245, 906.76285, 909.96045, 912.57205, 929.70045], [19489.50375, 19430.5115, 19317.0548, 19314.5502, 19358.35705, 19340.9858, 19361.64725], [3155.9065, 3126.9529, 3122.7791, 3118.25945, 3124.41935, 3127.00975, 3125.3416], [15912.19475, 15919.24305, 15907.33605, 15912.5091, 15905.94595, 15876.8125, 15875.0504], [44.70705, 44.7077, 44.7102, 44.6446, 44.5136, 44.3496, 44.4568]]
# develop, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[53.503665, 53.621735, 53.47333, 53.31928, 53.413045, 53.26066, 53.259675, 53.308035, 53.20099], [56.26386, 56.22475, 56.21573, 56.15328, 56.229455, 56.471115, 56.3186, 56.253915, 56.296085], [85.411325, 85.26094, 85.32161, 84.970685, 85.1816, 84.94725, 85.04574, 84.997645, 84.97484], [88.24788, 88.20697, 88.1106, 88.097675, 88.069695, 88.022135, 88.285875, 88.1652, 88.218865], [133.788235, 133.38801, 133.55637, 133.610785, 133.13819, 134.706965, 132.740045, 133.801055, 133.4576], [150.135785, 146.928535, 149.390885, 149.638415, 146.326055, 146.103155, 148.285185, 148.0058, 147.72187]]
# simplified, round 1, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[159.52985, 159.4679, 159.4483, 158.6836, 158.7712, 160.0852, 160.00395], [19672.88045, 19504.36075, 19471.9944, 19496.20235, 19491.8317, 19534.37125, 19494.0903], [3132.93675, 3132.3418, 3116.0888, 3103.41685, 3098.64265, 3091.55975, 3094.70275], [16029.1121, 16044.1919, 16038.9328, 16041.61395, 16034.4734, 16029.5628, 16025.7211], [46.26305, 46.46445, 46.29915, 46.3875, 45.7374, 46.0923, 45.84675]]
# simplified, round 1, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.573505, 52.234795, 52.30606, 52.381475, 52.3217, 52.26735, 52.296285, 52.319165, 52.246685], [55.194275, 55.209115, 55.329415, 55.20122, 55.202095, 55.227105, 56.483055, 55.14822, 55.10383], [84.999185, 84.806555, 84.770985, 84.6077, 84.55053, 84.64755, 84.85117, 84.606605, 84.598975], [87.42077, 87.46467, 87.359235, 87.95262, 87.58728, 87.55975, 87.59164, 87.574985, 87.585145], [130.910785, 130.773575, 130.660275, 130.628315, 130.594715, 130.49908, 130.409425, 130.36478, 130.51221], [135.55594, 140.800085, 135.496475, 140.74347, 135.39249, 140.473385, 135.38032, 141.80986, 135.398985]]
# develop, round 2, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[157.0876, 156.6408, 158.29335, 157.72365, 157.2927, 148.84205, 147.941], [154.65485, 157.9472, 154.5069, 158.1282, 154.9488, 157.98125, 154.28075], [920.7555, 995.1445, 933.40725, 936.72465, 939.692, 934.078, 936.36085], [20328.04855, 20977.9204, 19562.27135, 19563.1932, 19514.94095, 19544.0494, 19603.37775], [3139.20215, 3130.90905, 3103.9564, 3097.55925, 3096.0519, 3454.29045, 3094.49055], [15947.30215, 15937.08905, 15933.69095, 15990.8069, 15960.65865, 16084.99155, 16276.0541], [44.6633, 44.4785, 44.6005, 44.79615, 44.62665, 44.73885, 44.8539]]
# develop, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.67186, 50.72368, 50.56681, 50.65135, 50.63323, 50.57092, 50.527425, 50.52751, 50.457325], [53.63543, 53.76651, 53.714355, 53.70913, 53.826165, 53.620995, 53.63091, 53.674025, 53.69402], [83.779935, 83.701835, 83.703615, 83.682055, 83.79584, 83.62302, 83.68299, 83.75003, 83.69841], [86.74164, 88.001775, 87.0925, 86.72772, 86.698655, 86.721645, 86.704605, 86.7728, 86.82107], [203.940025, 134.390545, 131.98135, 132.48373, 132.06652, 131.73076, 132.24583, 132.699385, 133.347615], [143.65824, 147.445425, 145.720025, 147.07112, 144.87366, 147.007005, 144.03408, 144.30457, 146.916955]]
# simplified, round 2, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[159.2487, 157.259, 158.7442, 159.655, 159.1477, 158.11655, 156.99105], [19818.14695, 19642.545, 19633.17565, 19690.92715, 23142.65315, 19696.2014, 19624.35905], [3103.87555, 3105.78845, 3130.2918, 3137.76385, 3135.9602, 3143.49765, 3140.28835], [16508.8176, 16375.46485, 16334.06945, 18529.6118, 16275.70055, 16270.7088, 16288.5248], [48.80055, 48.667, 48.09925, 48.5608, 48.20925, 48.2755, 48.4774]]
# simplified, round 2, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.500535, 50.53334, 50.940835, 50.472635, 50.485335, 50.427315, 50.4611, 50.473355, 50.53509], [53.53871, 53.305915, 53.51711, 53.46885, 53.318375, 53.47332, 53.48429, 53.404465, 53.280345], [84.38857, 84.414215, 84.29129, 84.32326, 84.232055, 84.37821, 84.35065, 84.444645, 84.344395], [87.2788, 87.25267, 87.27447, 87.35483, 87.298875, 87.282485, 87.507065, 87.43377, 87.463455], [130.68485, 130.63179, 130.34154, 130.489535, 130.30924, 130.3963, 130.749885, 130.451135, 130.51606], [135.58828, 135.55876, 135.462305, 136.867955, 135.500525, 135.29945, 135.403885, 135.278575, 135.484595]]
# develop, round 3, --readme: decode runtime_shim, decode static_compile, decode interpreter, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[157.72295, 157.52405, 157.18495, 157.031, 157.06, 156.69465, 156.90125], [157.67595, 162.6978, 157.24125, 161.3185, 157.0913, 153.82535, 147.8899], [911.83765, 913.9387, 923.67075, 922.7637, 998.563, 944.96315, 957.4949], [19619.62095, 19411.10855, 19401.5356, 19390.91985, 19405.267, 19358.74555, 19354.33575], [3067.0381, 3074.06095, 3090.47415, 3087.31245, 3095.0459, 3094.9168, 3093.6468], [16057.23415, 16049.4, 16116.8259, 16082.87805, 16036.1883, 16013.3242, 16116.44915], [44.79885, 44.46455, 44.4354, 44.46375, 44.73875, 44.569, 44.60165]]
# develop, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[50.59905, 50.599255, 50.3597, 50.4681, 51.77049, 50.59308, 50.537705, 50.51528, 50.611125], [53.422045, 53.465805, 53.423965, 53.429425, 53.387815, 53.353825, 53.384255, 53.38126, 53.46118], [84.967425, 84.918295, 85.439895, 84.837065, 84.866865, 84.842385, 84.817785, 84.921515, 84.858945], [87.857825, 87.84741, 87.903785, 87.734095, 87.96307, 87.94871, 87.926395, 87.919565, 87.8951], [133.82044, 132.977115, 133.04978, 133.32222, 132.904535, 134.50549, 133.9717, 134.391075, 132.54275], [148.368965, 149.30798, 149.45422, 145.456085, 147.197415, 148.883055, 144.40486, 148.173625, 147.932215]]
# simplified, round 3, --readme: decode static_compile, grid=(1,) triton, grid=(1,) intj, grid=(0,) triton, grid=(0,) intj
RAW [[155.16775, 155.53075, 155.46745, 156.728, 155.16935, 156.2755, 155.78615], [19426.13745, 19269.9227, 19247.76365, 19249.77155, 19250.50385, 19243.3118, 19212.50015], [3030.66175, 3060.72835, 3067.26225, 3070.9836, 3073.5198, 3071.738, 3068.70975], [15970.8923, 15956.63705, 15962.58375, 15964.7307, 15977.06935, 15965.42545, 15967.56195], [46.769, 45.9172, 45.9365, 46.41905, 45.71665, 45.8986, 45.85925]]
# simplified, round 3, --last-key: 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate
RAW [[52.04776, 50.904905, 50.618605, 50.55797, 50.559075, 51.85757, 51.79917, 51.6996, 51.646465], [53.626295, 53.42203, 53.23821, 53.40071, 53.28054, 53.71628, 53.52849, 53.38988, 53.505615], [84.58893, 84.510525, 84.518915, 84.443125, 84.400705, 84.40401, 84.35935, 84.27971, 84.294205], [87.23865, 87.05932, 87.16601, 87.25784, 87.09257, 87.18245, 87.341655, 87.307285, 87.26999], [130.83326, 130.62368, 130.71411, 130.43951, 131.581885, 130.48704, 130.886265, 130.46899, 130.50951], [136.86472, 135.078955, 135.63728, 135.396035, 135.39884, 136.76302, 136.605555, 136.732045, 136.6477]]
```
