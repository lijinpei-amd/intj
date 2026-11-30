# Simplified branch: `develop` `376e6ca` vs `simplified` `1db08c0` (index 1)

Task 8 of the simplified-intj plan, on the final product `1db08c0`, which carries the
layout flag of [`2026-11-30_simplified-codegen_0_9aaef09.md`](2026-11-30_simplified-codegen_0_9aaef09.md)
(`-freorder-blocks-algorithm=simple`, passed only to a compiler that takes it). The
Step 3 statistic, computed here from the outputs' `RAW` samples at full precision:
per row, the median of three rounds' per-process medians, with the band ±2 ns, or
±2 % above 100 ns.

## Results

| mode | row | develop ns | simplified ns | Δ ns | Δ % | band ns | result |
|---|---|---:|---:|---:|---:|---:|---|
| readme | decode static_compile | 158.61 | 160.85 | +2.23 | +1.41 | 3.17 | in band |
| readme | grid=(1,) triton | 19396.11 | 19580.49 | +184.38 | +0.95 | 387.92 | control |
| readme | grid=(1,) intj | 3128.38 | 3100.06 | -28.32 | -0.91 | 62.57 | in band |
| readme | grid=(0,) triton | 15954.98 | 16102.29 | +147.31 | +0.92 | 319.10 | control |
| readme | grid=(0,) intj | 44.74 | 45.98 | +1.24 | +2.78 | 2.00 | in band |
| lastkey | 4 repeat | 50.75 | 50.54 | -0.21 | -0.41 | 2.00 | in band |
| lastkey | 4 alternate | 53.99 | 53.45 | -0.53 | -0.99 | 2.00 | in band |
| lastkey | 16 repeat | 83.68 | 84.59 | +0.91 | +1.09 | 2.00 | in band |
| lastkey | 16 alternate | 86.73 | 87.55 | +0.82 | +0.94 | 2.00 | in band |
| lastkey | 32 repeat | 133.17 | 130.48 | -2.69 | -2.02 | 2.66 | outside band (owner ruling) |
| lastkey | 32 alternate | 146.07 | 135.33 | -10.74 | -7.35 | 2.92 | outside band (owner ruling) |

Per-round medians (ns):
- readme decode static_compile: develop 160.86, 155.09, 158.61; simplified 160.85, 162.29, 156.23
- readme grid=(1,) triton: develop 19280.93, 19398.88, 19396.11; simplified 19580.49, 20303.92, 19485.93
- readme grid=(1,) intj: develop 3141.78, 3081.79, 3128.38; simplified 3111.81, 3100.06, 3075.25
- readme grid=(0,) triton: develop 15926.77, 15961.38, 15954.98; simplified 16102.29, 17044.69, 16092.32
- readme grid=(0,) intj: develop 47.25, 44.74, 44.54; simplified 45.96, 45.98, 48.99
- lastkey 4 repeat: develop 52.22, 50.48, 50.75; simplified 52.58, 50.54, 50.46
- lastkey 4 alternate: develop 55.14, 53.49, 53.99; simplified 55.42, 53.45, 53.22
- lastkey 16 repeat: develop 83.80, 83.68, 83.67; simplified 84.59, 84.70, 84.30
- lastkey 16 alternate: develop 86.80, 86.73, 86.71; simplified 87.62, 87.55, 87.13
- lastkey 32 repeat: develop 133.33, 133.17, 132.62; simplified 130.72, 130.48, 130.43
- lastkey 32 alternate: develop 147.07, 145.85, 146.07; simplified 136.45, 135.33, 135.26

All 7 intj rows held to the band are in band. The two 32-argument `--last-key` rows are accepted under the owner's ruling below, in band or not.

**Second run.** The first clean run of this product, index 0
([`2026-11-30_simplified-ab_0_1db08c0.md`](2026-11-30_simplified-ab_0_1db08c0.md)),
had decode at +3.35 ns against a 3.15 ns band, all other unwaived rows in band.
Develop's third round there sat 10 ns below its other two. This run repeats
the same command, exports and lock conditions.

## Ruling (project owner, 2026-11-30)

Recorded in the run's goal tracker, verbatim:

> The project owner accepts these two rows' deviation from `develop`, slower or faster,
> as code-layout variance. [...] keep `9aaef09` (`-freorder-blocks-algorithm=simple` in
> `digest_flags`); it removes the placement sensitivity rather than tuning around it,
> and is accepted. Make no further code-generation or build-flag changes to land either
> row. Record their measured deltas, `9aaef09`, and this ruling in the Task 8 journal.
> Every other row stays held to the band.

| row | develop ns | simplified ns | Δ ns | band ns | result |
|---|---:|---:|---:|---:|---|
| 32 repeat | 133.17 | 130.48 | -2.69 | 2.66 | outside band (owner ruling) |
| 32 alternate | 146.07 | 135.33 | -10.74 | 2.92 | outside band (owner ruling) |

## Environment

- **Run interval:** 2026-11-30T23:46:53+08:00 to 2026-11-30T23:50:36+08:00 (the driver's records).
- **Exports:** `develop` `376e6ca` and `simplified` `1db08c0`, each verified file for file as
  `git archive <commit>` with `r13_ab_instrument.py` applied, in `/tmp/intj-ab7/<side>`.
- **Instrumented sources** (sha256): develop `bench_launch.py` `7df5d6e279d88d5a3b12c1970162c93f29790984b612e5135bc5188e6e173e8d`,
  `intj/` `a3be946ad2cc29afb8d21df2ac5853a8cc110aa736eab1d01c425a15ecd1a872`; simplified `bench_launch.py` `322c441b3dfc488242f138e6293e90f653407bd27f937019ce4325ea086696bd`,
  `intj/` `3cc6ead7bd43fda6fa789af747f025d07972695ccedeee450cb10e062e4f24cf`.
- **Hardware.** Intel(R) Xeon(R) Platinum 8480C; GPU 0: AMD Instinct MI308X; gfx942 (the driver's record, matched to the lock).
- **Tools.** `tools python=3.12.3 torch=2.14.0.dev20260804+rocm7.1 triton=3.8.0`. C++ compiler each export's `compiler_path("c++")` resolved: develop: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0); simplified: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0).
- **Lock.** `gpu-lock: GPU 0`, held for all 12 processes, on `taskset -c 0`.
- **CPU 0 and its SMT sibling 112, busy over 2 s** (`/proc/stat`): before the run
  0.5 % and 0.0 % (load 0.29 1.94 3.00); after it 1.5 % and
  0.0 % (load 2.09 2.06 2.82).
- **Validation** (`r18_validate_ab.py`): one clean lock acquisition matching the GPU record,
  the 12 child exits in order with each output's digest, one provenance line per process,
  the output check in each `--readme` process, develop's three `AUTO_MODE STATIC_COMPILE`
  lines, and finite positive samples in every row and batch.
- **Homes.** A fresh `TRITON_HOME` per side. CUDA: untested on this branch (README).

## Command

`r18_ab_run.sh` (the plan's Step 2 loop) under one `gpu-lock.sh` lock, started by
`r18_wait_then_ab.sh` once a GPU reads idle on two checks 60 s apart:

```bash
#!/usr/bin/env bash
# Task 8 Step 2 (Round 18): three rounds, develop then simplified, under the one GPU lock held by
# the caller. Stops at the first child that fails. Records every child's exit code, the tools, the
# C++ compiler each export's intj resolves, the selected GPU, CPU 0/112 load before and after,
# the run's start and end times, and each child output's sha256.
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
echo "time start $(date -Is)"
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
  echo "out $side $mode $round $(sha256sum < $D/$side-$mode-$round.txt | cut -d" " -f1)"
  [ $rc -eq 0 ] || { echo "stopped: $side $mode $round exited $rc"; exit 1; }
}
for round in 1 2 3; do
  for side in develop simplified; do
    run $side readme $round --readme --iters 20000 --batches 7
    run $side lastkey $round --last-key --iters 100000 --batches 9
  done
done
observe end
echo "time end $(date -Is)"
```

```bash
#!/usr/bin/env bash
# Waits (up to 8 h) for a GPU idle on two checks 60 s apart, then runs the A/B under its lock (Round 18).
# A run counts only if r18_validate_ab.py accepts its log and outputs; otherwise it is moved aside.
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
L=/tmp/hmz-home-21tschvm/hmz-home-orlmusbv/skills/locking-gpus/scripts/gpu-lock.sh
PY=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv/bin/python
D=/tmp/intj-ab7
idle() { rocm-smi --showuse 2>/dev/null | awk -F': ' '/GPU use/ {gsub(/[^0-9]/,"",$3); if ($3+0 < 3) {sub(/GPU\[/,"",$1); sub(/\].*/,"",$1); print $1}}'; }
previous=""
for i in $(seq 1 480); do
  now=$(idle | tr '\n' ' ')
  echo "$(date -Is) idle: [$now]" >> $W/r18-ab-wait.txt
  for g in $now; do
    case " $previous " in *" $g "*)
      echo "$(date -Is) running on GPU $g" >> $W/r18-ab-wait.txt
      rm -rf $D/*.txt $D/home-*
      GPU_LOCK_TIMEOUT=600 GPU_LOCK_GPUS="$g" AB_DIR=$D timeout 5400 bash $L bash $W/r18_ab_run.sh > $W/r18-ab-run.txt 2>&1
      echo "exit=$?" >> $W/r18-ab-run.txt
      if verdict=$($PY $W/r18_validate_ab.py $W/r18-ab-run.txt $D); then
        echo "$(date -Is) accepted: $verdict" >> $W/r18-ab-wait.txt
        exit 0
      fi
      stamp=$(date +%H%M%S)
      echo "$(date -Is) discarded: $verdict" >> $W/r18-ab-wait.txt
      mkdir -p $D/discarded-$stamp && mv $D/*.txt $D/discarded-$stamp/ 2>/dev/null
      mv $W/r18-ab-run.txt $W/r18-ab-run-discarded-$stamp.txt
      previous=""
      continue 2;;
    esac
  done
  previous=$now
  sleep 60
done
echo "$(date -Is) gave up: no idle GPU" >> $W/r18-ab-wait.txt
```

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

## Raw output

### Run log

```text
gpu-lock: GPU 0
time start 2026-11-30T23:46:53+08:00
cpu start cpu0=0.5 cpu112=0.0 load=0.29 1.94 3.00
tools python=3.12.3 torch=2.14.0.dev20260804+rocm7.1 triton=3.8.0
cxx develop /usr/bin/g++ g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
cxx simplified /usr/bin/g++ g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
gpu HIP_VISIBLE_DEVICES=0  AMD Instinct MI308X; gfx942
rc develop readme 1 0
out develop readme 1 dbbd53ab98abe5a1f634984246feda6af324da70c5f1b9bf9fdefb517753d7ba
rc develop lastkey 1 0
out develop lastkey 1 9bf78329bd4ae6eee76079bac16fb90d3923464a9c45b32941739a77de405bb2
rc simplified readme 1 0
out simplified readme 1 e0c3c9a8d2961278fc8ee95f32ccee3905124cfdce80cdd4de72b5a9cf95eda2
rc simplified lastkey 1 0
out simplified lastkey 1 00a43490302bbeb10c55f7766bf9d9428c28f06602434dbc1f55ffde20b7e6c8
rc develop readme 2 0
out develop readme 2 5799209fad4ddcc81043e1e610f7f58f25b5a9ae7f77cef3ef00030587a58a56
rc develop lastkey 2 0
out develop lastkey 2 5fa6e17176eb219c999d637b084e3b84b903a17da3bf92df433ad956c4737bea
rc simplified readme 2 0
out simplified readme 2 eee5fc7388492d3cd27882107b2edffc4b936912c675bc856da5bb201a0c16df
rc simplified lastkey 2 0
out simplified lastkey 2 2014e56206b636ca97bc8428abd272ed188bd3e2c505030592d9d0b9e4058f22
rc develop readme 3 0
out develop readme 3 3ed8959086d2e1b5d2487e0afc357ec04c9810c961936b8f72d9ada4902604fc
rc develop lastkey 3 0
out develop lastkey 3 59d49071390f7144e93078336d5ee10eaf3690f57890f1e2735e10fecf954a78
rc simplified readme 3 0
out simplified readme 3 a4bacf4c7419cf87ef43e2fe522f1016a703cfa24a7186b5628c89d39e3e8b90
rc simplified lastkey 3 0
out simplified lastkey 3 fd80a163e5b0180613b10cdb6e076006fb70647c95e8a9992621649c15fb4a59
cpu end cpu0=1.5 cpu112=0.0 load=2.09 2.06 2.82
time end 2026-11-30T23:50:36+08:00
exit=0
```

### Process outputs

#### `develop-readme-1.txt` (sha256 dbbd53ab98abe5a1f634984246feda6af324da70c5f1b9bf9fdefb517753d7ba)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.28       3.14      6.1x
   grid=(0,)       15.93       0.05    337.1x

torch_access_mode   decode ns    build s
     runtime_shim       148.1       1.73
   static_compile       160.9       2.76
      interpreter       928.2       1.21
RAW [[152.75, 148.07825, 147.7862, 147.75325, 147.81485, 150.9736, 152.2856], [163.14065, 159.34915, 160.8594, 159.4852, 160.07735, 163.081, 162.72695], [929.63865, 932.31135, 930.77785, 928.18085, 921.03095, 923.78265, 918.5939], [19468.1024, 19321.5463, 19295.6992, 19272.5482, 19278.84595, 19280.9298, 19264.08715], [3155.01975, 3141.7797, 3135.5703, 3132.9093, 3128.32465, 3239.89915, 3173.7], [15924.91255, 15924.3988, 15926.77145, 15943.0506, 15979.4624, 15945.7726, 15920.3585], [47.393, 45.12175, 47.2775, 44.3991, 47.2511, 44.5457, 47.7689]]
```

#### `develop-lastkey-1.txt` (sha256 9bf78329bd4ae6eee76079bac16fb90d3923464a9c45b32941739a77de405bb2)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       52.2
    4   alternate       55.1
   16      repeat       83.8
   16   alternate       86.8
   32      repeat      133.3
   32   alternate      147.1
RAW [[52.428375, 52.345295, 52.21608, 53.089245, 52.4106, 52.133305, 52.10835, 52.19586, 52.196565], [55.14897, 55.226765, 55.206705, 55.172025, 55.04463, 55.1416, 55.036405, 55.0519, 54.98006], [84.05352, 83.995995, 83.72399, 83.873165, 83.763955, 83.79975, 83.752245, 83.866555, 83.726915], [86.70581, 86.883215, 86.763185, 86.84362, 86.802305, 86.757675, 87.589055, 86.998765, 86.58566], [134.541425, 133.33062, 134.988645, 134.659275, 132.626515, 132.671225, 133.14442, 135.17228, 132.42809], [147.06767, 148.392805, 147.868445, 142.96724, 146.823515, 147.60373, 147.76162, 142.884195, 145.775815]]
```

#### `simplified-readme-1.txt` (sha256 e0c3c9a8d2961278fc8ee95f32ccee3905124cfdce80cdd4de72b5a9cf95eda2)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.58       3.11      6.3x
   grid=(0,)       16.10       0.05    350.4x

  decode ns    build s
      160.8       3.11
RAW [[160.5192, 160.33115, 160.84695, 160.7029, 162.0846, 161.60905, 162.09755], [19679.5031, 19580.48965, 19506.81235, 19558.72355, 19602.95705, 19630.5627, 19473.0333], [3122.40585, 3120.8326, 3106.604, 3110.26335, 3110.0698, 3111.81135, 3117.33065], [16099.38235, 16102.2883, 16093.67635, 16179.7101, 16095.0128, 16109.4127, 16122.95455], [46.0056, 45.9566, 45.80985, 46.4633, 45.95065, 45.7429, 45.9829]]
```

#### `simplified-lastkey-1.txt` (sha256 00a43490302bbeb10c55f7766bf9d9428c28f06602434dbc1f55ffde20b7e6c8)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       52.6
    4   alternate       55.4
   16      repeat       84.6
   16   alternate       87.6
   32      repeat      130.7
   32   alternate      136.5
RAW [[52.78726, 52.585735, 52.582995, 52.480215, 52.450605, 52.9645, 52.596545, 52.35254, 52.43823], [55.41616, 57.303525, 57.371605, 57.23854, 57.255445, 55.388525, 55.38698, 55.143225, 55.245215], [84.765885, 84.796085, 84.583465, 84.420085, 84.61579, 84.51567, 84.591895, 84.51722, 84.6021], [87.571375, 87.623195, 87.63258, 87.624255, 87.592635, 87.70141, 87.67313, 87.69491, 87.61869], [130.875235, 130.739295, 130.5721, 131.6065, 130.649245, 130.551705, 130.699525, 130.72463, 130.967915], [135.63658, 140.754165, 136.45435, 140.819805, 135.466675, 140.554315, 135.58813, 140.893135, 135.427875]]
```

#### `develop-readme-2.txt` (sha256 5799209fad4ddcc81043e1e610f7f58f25b5a9ae7f77cef3ef00030587a58a56)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.40       3.08      6.3x
   grid=(0,)       15.96       0.04    356.8x

torch_access_mode   decode ns    build s
     runtime_shim       157.2       0.02
   static_compile       155.1       0.01
      interpreter       914.3       0.00
RAW [[156.5913, 157.259, 156.89915, 156.57975, 157.4494, 160.0014, 157.1522], [155.09015, 157.76285, 154.1138, 157.9342, 155.5392, 149.1386, 145.93285], [914.29785, 902.7201, 916.41635, 913.34505, 917.43445, 926.63535, 907.86045], [19509.93415, 19398.87715, 19390.26765, 19462.84705, 19432.0166, 19349.76545, 19346.7818], [3071.0122, 3081.7899, 3063.1296, 3061.51035, 3099.5694, 3106.01915, 3102.9006], [15951.19825, 15961.38395, 15965.82445, 15958.67705, 15951.19265, 15973.55485, 15984.7772], [44.83535, 44.8722, 44.68165, 44.7369, 44.5707, 44.76415, 44.53335]]
```

#### `develop-lastkey-2.txt` (sha256 5fa6e17176eb219c999d637b084e3b84b903a17da3bf92df433ad956c4737bea)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.5
    4   alternate       53.5
   16      repeat       83.7
   16   alternate       86.7
   32      repeat      133.2
   32   alternate      145.8
RAW [[50.391925, 50.4762, 50.367145, 50.524455, 50.44871, 50.46219, 50.52147, 50.513815, 50.49493], [53.52114, 53.46517, 53.447925, 53.499135, 53.50278, 53.446895, 53.489045, 53.527955, 53.48137], [83.58887, 83.648135, 83.64221, 83.69981, 83.56101, 83.734705, 83.79669, 83.694815, 83.67876], [86.683875, 86.68512, 86.73044, 86.75002, 86.74517, 86.662225, 86.70102, 88.374435, 87.89193], [132.561395, 131.70627, 133.98249, 152.6529, 133.24558, 135.594805, 131.76912, 133.17223, 132.15366], [145.381355, 145.593575, 144.875295, 147.26778, 172.1061, 146.42681, 145.847235, 146.47058, 145.790145]]
```

#### `simplified-readme-2.txt` (sha256 eee5fc7388492d3cd27882107b2edffc4b936912c675bc856da5bb201a0c16df)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       20.30       3.10      6.5x
   grid=(0,)       17.04       0.05    370.7x

  decode ns    build s
      162.3       0.03
RAW [[156.36215, 164.3531, 156.8058, 161.43775, 169.8196, 224.2992, 162.295], [20754.91625, 20303.92315, 19486.76415, 20820.7621, 19339.5316, 19386.03825, 20784.14635], [3085.94025, 3075.36785, 3083.97065, 3100.06055, 3786.0975, 3207.7504, 3112.15345], [16764.68115, 17104.69415, 17316.7252, 16119.5994, 17112.7646, 17044.686, 16111.99495], [46.4469, 46.00465, 45.79105, 45.97985, 45.74395, 45.7616, 46.4324]]
```

#### `simplified-lastkey-2.txt` (sha256 2014e56206b636ca97bc8428abd272ed188bd3e2c505030592d9d0b9e4058f22)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.5
    4   alternate       53.5
   16      repeat       84.7
   16   alternate       87.5
   32      repeat      130.5
   32   alternate      135.3
RAW [[50.781115, 50.68708, 50.487155, 50.535705, 50.787985, 50.57497, 50.502315, 50.449115, 50.537495], [53.4846, 53.39103, 53.564335, 53.4717, 53.45709, 53.36303, 53.452495, 53.33154, 53.357345], [84.810195, 85.36492, 84.84067, 84.77993, 84.704995, 84.630915, 84.65798, 84.69237, 84.585085], [87.55753, 87.615665, 87.54815, 87.485755, 87.447105, 87.36684, 87.52037, 87.684265, 143.686405], [187.747095, 130.362035, 130.36044, 130.233975, 130.482675, 130.4958, 130.508435, 130.778055, 130.32505], [135.10188, 135.03873, 135.2551, 135.38507, 135.44465, 136.75357, 135.3327, 135.31424, 135.364515]]
```

#### `develop-readme-3.txt` (sha256 3ed8959086d2e1b5d2487e0afc357ec04c9810c961936b8f72d9ada4902604fc)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.40       3.13      6.2x
   grid=(0,)       15.95       0.04    358.2x

torch_access_mode   decode ns    build s
     runtime_shim       163.7       0.02
   static_compile       158.6       0.01
      interpreter       929.9       0.00
RAW [[165.13025, 163.55575, 164.89215, 163.69265, 163.92645, 156.31565, 155.04435], [158.61405, 160.1842, 158.62945, 160.8407, 157.25525, 150.7135, 149.47825], [937.4352, 927.6104, 925.07135, 943.80885, 929.9335, 929.3655, 1415.87025], [19447.23685, 19396.10565, 19314.50975, 19349.03325, 23283.0757, 19463.7001, 19351.76085], [3104.7446, 3102.81065, 3118.67295, 3128.376, 3130.18235, 3139.868, 3143.9607], [15964.128, 15954.98275, 15952.53095, 15958.29735, 15945.59825, 15953.4729, 15955.013], [44.84375, 44.53935, 44.44335, 44.44125, 44.72495, 44.5546, 44.53105]]
```

#### `develop-lastkey-3.txt` (sha256 59d49071390f7144e93078336d5ee10eaf3690f57890f1e2735e10fecf954a78)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.7
    4   alternate       54.0
   16      repeat       83.7
   16   alternate       86.7
   32      repeat      132.6
   32   alternate      146.1
RAW [[50.746175, 51.21766, 51.10499, 51.09672, 51.016425, 50.36363, 50.664675, 50.4887, 50.524485], [54.05081, 53.360495, 53.46239, 53.466, 53.413125, 53.98747, 54.02645, 54.0296, 54.10629], [83.72389, 83.65459, 83.792455, 83.638215, 83.74187, 83.72085, 83.62671, 83.673065, 83.65535], [86.69752, 86.7064, 86.73411, 86.709445, 86.615425, 86.69736, 86.637115, 86.772435, 86.75418], [134.512105, 132.622225, 132.679205, 131.439655, 133.65782, 133.450245, 131.935255, 131.835035, 131.843135], [146.068255, 148.38001, 142.01835, 145.19939, 147.604425, 143.9161, 143.534235, 147.80573, 148.67723]]
```

#### `simplified-readme-3.txt` (sha256 a4bacf4c7419cf87ef43e2fe522f1016a703cfa24a7186b5628c89d39e3e8b90)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.49       3.08      6.3x
   grid=(0,)       16.09       0.05    328.5x

  decode ns    build s
      156.2       0.03
RAW [[155.56105, 158.41055, 158.0729, 156.1864, 156.71225, 156.228, 154.8277], [19646.51405, 19498.8623, 19478.5753, 19485.9323, 19554.33805, 19460.89415, 19463.2775], [3057.053, 3050.69, 3056.82035, 3077.0271, 3080.07485, 3080.1999, 3075.25415], [16056.83205, 16092.3164, 16100.8146, 16103.8268, 16079.94125, 16039.7221, 16129.3683], [49.10065, 46.1298, 49.11065, 45.838, 48.99015, 46.2441, 49.10475]]
```

#### `simplified-lastkey-3.txt` (sha256 fd80a163e5b0180613b10cdb6e076006fb70647c95e8a9992621649c15fb4a59)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.5
    4   alternate       53.2
   16      repeat       84.3
   16   alternate       87.1
   32      repeat      130.4
   32   alternate      135.3
RAW [[50.62736, 50.52445, 51.7676, 50.70449, 50.42884, 50.4559, 50.434615, 50.314635, 50.348265], [53.52475, 53.207715, 53.219305, 53.28148, 53.26467, 53.115665, 53.15479, 53.169345, 53.25101], [84.255625, 84.432165, 84.29062, 84.32166, 85.04817, 84.29655, 84.282595, 84.27943, 84.319825], [87.193095, 87.14031, 87.11197, 87.125455, 87.094805, 87.221525, 87.18021, 87.09658, 87.10401], [130.432065, 130.43774, 130.289555, 130.4817, 130.483145, 130.502945, 130.256295, 130.326025, 130.256815], [135.364435, 135.23637, 135.245195, 135.24946, 135.2195, 135.25573, 135.28139, 135.36459, 135.26362]]
```
