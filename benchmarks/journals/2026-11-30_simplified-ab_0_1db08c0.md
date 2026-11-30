# Simplified branch: `develop` `376e6ca` vs `simplified` `1db08c0` (index 0)

Task 8 of the simplified-intj plan, on the final product `1db08c0`, which carries the
layout flag of [`2026-11-30_simplified-codegen_0_9aaef09.md`](2026-11-30_simplified-codegen_0_9aaef09.md)
(`-freorder-blocks-algorithm=simple`, passed only to a compiler that takes it). The
Step 3 statistic, computed here from the outputs' `RAW` samples at full precision:
per row, the median of three rounds' per-process medians, with the band ±2 ns, or
±2 % above 100 ns.

## Results

| mode | row | develop ns | simplified ns | Δ ns | Δ % | band ns | result |
|---|---|---:|---:|---:|---:|---:|---|
| readme | decode static_compile | 157.50 | 160.84 | +3.35 | +2.12 | 3.15 | OUT OF BAND |
| readme | grid=(1,) triton | 19473.05 | 19624.86 | +151.81 | +0.78 | 389.46 | control |
| readme | grid=(1,) intj | 3096.68 | 3117.04 | +20.36 | +0.66 | 61.93 | in band |
| readme | grid=(0,) triton | 15984.39 | 16224.38 | +239.98 | +1.50 | 319.69 | control |
| readme | grid=(0,) intj | 44.64 | 46.02 | +1.38 | +3.10 | 2.00 | in band |
| lastkey | 4 repeat | 50.58 | 50.50 | -0.07 | -0.15 | 2.00 | in band |
| lastkey | 4 alternate | 53.44 | 53.38 | -0.06 | -0.11 | 2.00 | in band |
| lastkey | 16 repeat | 83.72 | 84.49 | +0.77 | +0.92 | 2.00 | in band |
| lastkey | 16 alternate | 86.74 | 87.45 | +0.71 | +0.82 | 2.00 | in band |
| lastkey | 32 repeat | 132.81 | 130.60 | -2.21 | -1.66 | 2.66 | in band |
| lastkey | 32 alternate | 145.10 | 135.46 | -9.64 | -6.64 | 2.90 | outside band (owner ruling) |

Per-round medians (ns):
- readme decode static_compile: develop 159.50, 157.50, 146.81; simplified 162.02, 156.13, 160.84
- readme grid=(1,) triton: develop 19473.05, 19609.59, 19459.03; simplified 19624.86, 19595.11, 19779.32
- readme grid=(1,) intj: develop 3096.68, 3097.66, 3093.07; simplified 3141.33, 3117.04, 3075.62
- readme grid=(0,) triton: develop 15984.39, 15947.99, 16075.29; simplified 16224.38, 16248.28, 16221.00
- readme grid=(0,) intj: develop 44.56, 44.66, 44.64; simplified 45.97, 46.17, 46.02
- lastkey 4 repeat: develop 52.34, 50.45, 50.58; simplified 52.49, 50.43, 50.50
- lastkey 4 alternate: develop 55.12, 53.44, 53.34; simplified 55.48, 53.38, 53.37
- lastkey 16 repeat: develop 85.13, 83.65, 83.72; simplified 84.49, 85.75, 84.42
- lastkey 16 alternate: develop 88.32, 86.74, 86.73; simplified 87.39, 88.71, 87.45
- lastkey 32 repeat: develop 132.81, 133.19, 132.52; simplified 130.82, 130.59, 130.60
- lastkey 32 alternate: develop 144.76, 146.66, 145.10; simplified 135.70, 135.46, 135.36

**Not all unwaived intj rows are in band:** readme decode static_compile.

**Persistence.** Develop's third `--readme` round put decode at 146.81 ns, 10 ns
below its other two, which lowered develop's median. The rendered launcher
modules are byte-identical to those of `d0a57dc`, whose clean run gave +1.50 ns:
the Round 18 render capture equals Round 17's for every earlier render. A second
run of this product under the same conditions, index 1
([`2026-11-30_simplified-ab_1_1db08c0.md`](2026-11-30_simplified-ab_1_1db08c0.md)),
puts decode at +2.23 ns against a 3.17 ns band, with every unwaived row in band.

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
| 32 repeat | 132.81 | 130.60 | -2.21 | 2.66 | in band |
| 32 alternate | 145.10 | 135.46 | -9.64 | 2.90 | outside band (owner ruling) |

## Environment

- **Run interval:** 2026-11-30T23:40:06+08:00 to 2026-11-30T23:43:47+08:00 (the driver's records).
- **Exports:** `develop` `376e6ca` and `simplified` `1db08c0`, each verified file for file as
  `git archive <commit>` with `r13_ab_instrument.py` applied, in `/tmp/intj-ab7/<side>`.
- **Instrumented sources** (sha256): develop `bench_launch.py` `7df5d6e279d88d5a3b12c1970162c93f29790984b612e5135bc5188e6e173e8d`,
  `intj/` `a3be946ad2cc29afb8d21df2ac5853a8cc110aa736eab1d01c425a15ecd1a872`; simplified `bench_launch.py` `322c441b3dfc488242f138e6293e90f653407bd27f937019ce4325ea086696bd`,
  `intj/` `3cc6ead7bd43fda6fa789af747f025d07972695ccedeee450cb10e062e4f24cf`.
- **Hardware.** Intel(R) Xeon(R) Platinum 8480C; GPU 0: AMD Instinct MI308X; gfx942 (the driver's record, matched to the lock).
- **Tools.** `tools python=3.12.3 torch=2.14.0.dev20260804+rocm7.1 triton=3.8.0`. C++ compiler each export's `compiler_path("c++")` resolved: develop: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0); simplified: `/usr/bin/g++` (g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0).
- **Lock.** `gpu-lock: GPU 0`, held for all 12 processes, on `taskset -c 0`.
- **CPU 0 and its SMT sibling 112, busy over 2 s** (`/proc/stat`): before the run
  0.5 % and 0.0 % (load 0.59 2.72 3.34); after it 0.0 % and
  0.0 % (load 1.96 3.48 3.64).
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
time start 2026-11-30T23:40:06+08:00
cpu start cpu0=0.5 cpu112=0.0 load=0.59 2.72 3.34
tools python=3.12.3 torch=2.14.0.dev20260804+rocm7.1 triton=3.8.0
cxx develop /usr/bin/g++ g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
cxx simplified /usr/bin/g++ g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
gpu HIP_VISIBLE_DEVICES=0  AMD Instinct MI308X; gfx942
rc develop readme 1 0
out develop readme 1 cd9cc7ad5a2a8e37bbfb12b07f6b1473b66ad0ae3e28095846e64ed8eb446e5a
rc develop lastkey 1 0
out develop lastkey 1 66b0ebfd389fec2592e50914b4ad5e19bd174887222d4bfc01ef19709cb97a17
rc simplified readme 1 0
out simplified readme 1 ad7a728858c7d164a08a66db18cb3347980b7299573ece1b8f9fbe37fdb3a682
rc simplified lastkey 1 0
out simplified lastkey 1 7cc833239c9a999bdd1b12c066dcd3d2b0011568d0fd42ebe4d8f6cdb117872c
rc develop readme 2 0
out develop readme 2 ee84b00421bf5186ea1835135073fb8e862479b5d98aa77095ebe1e8c7d1961f
rc develop lastkey 2 0
out develop lastkey 2 a98b7fa3877df14215368f6bb7891d1922578ae395514981ed88c060ce91d1f1
rc simplified readme 2 0
out simplified readme 2 3af2b0a75255c91ea9375a392d316545496bbdbd0faacf7a7ad6163a06b74a4c
rc simplified lastkey 2 0
out simplified lastkey 2 3df6c7f72d96477cfc44b9ec1f043133e8bbdeeac2209f909b420b84ac585540
rc develop readme 3 0
out develop readme 3 cae5be4e18a0be75c1d301bde91676f58ce4dc24a7c7ea25bbe6aa81b4d7edb5
rc develop lastkey 3 0
out develop lastkey 3 c9abda70874f7f4bd53e367297accbe745b9d73306eea565b1d83355177f5cec
rc simplified readme 3 0
out simplified readme 3 e55fb1784645a6c5515c322cc3e4ac828f82276e394e2cc93fc8a6df9f1a685b
rc simplified lastkey 3 0
out simplified lastkey 3 3d6bc36499a930d3a96beb80f8b82855a2ef537c509e14d075df9738bb5d3e9d
cpu end cpu0=0.0 cpu112=0.0 load=1.96 3.48 3.64
time end 2026-11-30T23:43:47+08:00
exit=0
```

### Process outputs

#### `develop-readme-1.txt` (sha256 cd9cc7ad5a2a8e37bbfb12b07f6b1473b66ad0ae3e28095846e64ed8eb446e5a)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.47       3.10      6.3x
   grid=(0,)       15.98       0.04    358.7x

torch_access_mode   decode ns    build s
     runtime_shim       158.5       1.75
   static_compile       159.5       2.74
      interpreter       953.4       1.19
RAW [[158.55765, 158.32825, 159.3988, 158.58235, 158.04205, 158.15675, 158.45565], [161.9893, 159.48515, 159.49525, 159.75785, 159.55525, 153.0633, 153.70155], [960.28435, 961.5617, 952.0747, 956.81575, 951.6613, 950.27005, 953.4427], [19523.3585, 19372.5287, 19355.70865, 19338.5119, 19486.98135, 19473.0498, 19478.3791], [3106.69205, 3091.051, 3084.46305, 3097.6024, 3096.68175, 3093.18325, 3181.4694], [15943.81485, 16003.3694, 16061.2792, 15961.19455, 15986.11395, 15948.4323, 15984.3937], [44.55805, 44.51355, 44.6935, 44.60025, 44.49525, 44.5901, 44.4858]]
```

#### `develop-lastkey-1.txt` (sha256 66b0ebfd389fec2592e50914b4ad5e19bd174887222d4bfc01ef19709cb97a17)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       52.3
    4   alternate       55.1
   16      repeat       85.1
   16   alternate       88.3
   32      repeat      132.8
   32   alternate      144.8
RAW [[52.605785, 52.343505, 53.37771, 52.36968, 52.793025, 52.280155, 52.303115, 52.225625, 52.332805], [55.99215, 55.105635, 55.117795, 55.062395, 55.116595, 54.96817, 56.26966, 55.103915, 55.69547], [85.52587, 83.919425, 83.865025, 83.85916, 83.78718, 85.14819, 85.13203, 85.165405, 85.2167], [88.57013, 86.646225, 86.707565, 86.77774, 86.72931, 89.46471, 88.712595, 88.436335, 88.324365], [134.47482, 132.80613, 131.031165, 132.97118, 133.53653, 132.6223, 131.12471, 131.736695, 132.93534], [144.75674, 147.01346, 147.43402, 142.885085, 142.0406, 144.065675, 144.187755, 148.231815, 146.31697]]
```

#### `simplified-readme-1.txt` (sha256 ad7a728858c7d164a08a66db18cb3347980b7299573ece1b8f9fbe37fdb3a682)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.62       3.14      6.2x
   grid=(0,)       16.22       0.05    352.9x

  decode ns    build s
      162.0       3.10
RAW [[162.02075, 161.30545, 161.07165, 162.31375, 161.80345, 163.78885, 165.94675], [19786.63745, 19726.92265, 19612.349, 19645.3146, 19624.86455, 19572.21095, 19559.46115], [3163.0529, 3146.042, 3142.12255, 3139.038, 3141.3331, 3135.44725, 3134.9473], [16338.1399, 16231.9609, 16185.90655, 16225.977, 16183.71855, 16220.68205, 16224.37625], [45.8043, 46.4144, 45.66865, 45.88875, 46.6415, 46.5149, 45.9711]]
```

#### `simplified-lastkey-1.txt` (sha256 7cc833239c9a999bdd1b12c066dcd3d2b0011568d0fd42ebe4d8f6cdb117872c)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       52.5
    4   alternate       55.5
   16      repeat       84.5
   16   alternate       87.4
   32      repeat      130.8
   32   alternate      135.7
RAW [[52.65188, 52.479185, 52.532865, 52.421935, 52.99571, 52.45263, 52.485455, 52.561405, 52.48265], [55.4764, 57.343745, 57.40315, 57.29754, 57.43212, 55.414725, 55.36484, 55.424905, 55.26454], [84.85367, 84.65106, 84.468915, 84.479195, 84.41423, 84.46035, 84.499045, 84.492, 84.520205], [87.410735, 87.306655, 87.462745, 87.39035, 87.33337, 87.406285, 87.34577, 87.24912, 87.386945], [131.31497, 130.820435, 131.589885, 130.934755, 130.73367, 131.010825, 130.78375, 130.67198, 130.74461], [135.633895, 141.09382, 135.70113, 141.770845, 135.56817, 140.78128, 135.49003, 140.611515, 135.602205]]
```

#### `develop-readme-2.txt` (sha256 ee84b00421bf5186ea1835135073fb8e862479b5d98aa77095ebe1e8c7d1961f)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.61       3.10      6.3x
   grid=(0,)       15.95       0.04    357.1x

torch_access_mode   decode ns    build s
     runtime_shim       156.9       0.02
   static_compile       157.5       0.01
      interpreter       910.4       0.00
RAW [[157.081, 156.05695, 156.7379, 157.0872, 156.25595, 158.26025, 156.8884], [156.93335, 157.49515, 155.5376, 158.07505, 158.7578, 158.82165, 156.91315], [922.19995, 918.71755, 909.9152, 910.4499, 899.203, 903.05405, 933.94985], [19623.38825, 19672.12445, 19585.2611, 19506.6973, 19457.9882, 19709.6648, 19609.5886], [3071.698, 3067.5578, 3072.7833, 3097.6596, 3104.90465, 3104.10805, 3105.70725], [15973.47365, 15933.28865, 15934.13195, 15939.8764, 15947.99355, 15981.1314, 15983.17355], [44.66475, 44.6165, 44.55715, 44.74235, 44.59485, 44.80255, 44.71205]]
```

#### `develop-lastkey-2.txt` (sha256 a98b7fa3877df14215368f6bb7891d1922578ae395514981ed88c060ce91d1f1)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.5
    4   alternate       53.4
   16      repeat       83.6
   16   alternate       86.7
   32      repeat      133.2
   32   alternate      146.7
RAW [[50.451295, 50.289055, 50.416325, 50.332915, 50.656125, 50.47398, 50.47857, 50.63102, 50.44859], [53.32036, 53.443985, 54.044655, 53.413425, 53.69027, 53.43956, 53.36265, 53.34768, 53.464495], [83.660245, 83.648055, 83.546875, 83.97939, 84.35575, 83.57604, 83.529305, 83.5949, 83.667135], [86.82095, 86.538685, 86.664155, 86.62876, 89.59971, 86.83697, 91.063325, 86.729305, 86.74212], [133.19418, 132.6886, 133.719915, 132.711465, 134.05716, 133.38281, 133.172085, 132.00175, 133.737955], [146.98781, 143.946165, 143.63011, 146.70735, 146.142975, 146.65748, 141.294975, 146.85773, 148.579045]]
```

#### `simplified-readme-2.txt` (sha256 3af2b0a75255c91ea9375a392d316545496bbdbd0faacf7a7ad6163a06b74a4c)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.60       3.12      6.3x
   grid=(0,)       16.25       0.05    351.9x

  decode ns    build s
      156.1       0.03
RAW [[155.8353, 156.12715, 156.1039, 156.31265, 155.77265, 156.8183, 156.73735], [19881.9474, 19545.85395, 19532.8852, 19577.99965, 19611.2346, 19648.53145, 19595.1131], [3091.2289, 3088.1395, 3086.9622, 3119.35685, 3118.7615, 3123.00185, 3117.0416], [16277.43945, 16258.30895, 16248.2784, 16234.15435, 16226.03185, 16254.8113, 16242.6776], [46.45845, 46.21015, 46.17025, 46.55895, 46.00215, 45.9723, 45.94]]
```

#### `simplified-lastkey-2.txt` (sha256 3df6c7f72d96477cfc44b9ec1f043133e8bbdeeac2209f909b420b84ac585540)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.4
    4   alternate       53.4
   16      repeat       85.8
   16   alternate       88.7
   32      repeat      130.6
   32   alternate      135.5
RAW [[50.592595, 50.47343, 50.455385, 50.504815, 50.35149, 50.402785, 50.35816, 50.433355, 50.38137], [53.37532, 53.382485, 53.51264, 53.41699, 53.329585, 53.41643, 53.35792, 53.38904, 53.358535], [85.906105, 84.33105, 85.7716, 84.164215, 85.750055, 84.16965, 85.78989, 84.32334, 85.82406], [88.7092, 88.423255, 89.021825, 87.31509, 88.845495, 87.220975, 88.803055, 87.31935, 88.81154], [130.981985, 130.587655, 130.593095, 130.962385, 130.87968, 131.227955, 130.50543, 130.564425, 130.57464], [135.52619, 135.27984, 135.379945, 135.49245, 135.59885, 135.282485, 135.46094, 135.437375, 135.67128]]
```

#### `develop-readme-3.txt` (sha256 cae5be4e18a0be75c1d301bde91676f58ce4dc24a7c7ea25bbe6aa81b4d7edb5)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
AUTO_MODE STATIC_COMPILE
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.46       3.09      6.3x
   grid=(0,)       16.08       0.04    360.1x

torch_access_mode   decode ns    build s
     runtime_shim       157.3       0.02
   static_compile       146.8       0.01
      interpreter       919.7       0.00
RAW [[157.5661, 157.86775, 157.1176, 157.34045, 157.42425, 148.67125, 148.4117], [146.75085, 152.2882, 146.39435, 152.55705, 146.80665, 153.0488, 146.65785], [925.02555, 926.42315, 919.97025, 919.7474, 914.42155, 915.49255, 918.33785], [19632.15525, 19452.21115, 19466.67505, 19439.61855, 19470.75335, 19454.35045, 19459.03325], [3093.0671, 3079.20395, 3084.4963, 3075.62135, 3103.85745, 3103.3334, 3102.09065], [16044.84635, 16081.7878, 16034.68095, 16075.2891, 16031.99175, 16181.8454, 16079.6161], [44.5407, 44.4592, 44.6367, 44.63755, 44.50255, 45.7874, 45.7154]]
```

#### `develop-lastkey-3.txt` (sha256 c9abda70874f7f4bd53e367297accbe745b9d73306eea565b1d83355177f5cec)

```text
INTJ_FILE /tmp/intj-ab7/develop/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.6
    4   alternate       53.3
   16      repeat       83.7
   16   alternate       86.7
   32      repeat      132.5
   32   alternate      145.1
RAW [[50.776735, 50.638515, 50.5777, 50.59892, 50.65152, 50.56009, 50.49547, 50.56619, 50.429275], [53.529625, 53.35898, 53.27377, 53.38563, 53.32143, 53.338275, 53.41598, 53.320635, 53.295145], [83.719345, 83.84772, 83.741645, 83.69403, 83.70178, 83.836115, 83.796565, 83.705745, 83.66583], [86.794345, 86.7128, 86.59196, 86.812565, 86.770935, 86.669585, 86.597015, 86.731435, 86.74284], [132.223535, 132.44279, 133.12003, 132.871785, 132.323845, 132.77008, 131.891605, 133.68703, 132.519815], [145.76648, 146.316505, 144.70615, 143.750815, 144.740815, 148.741315, 145.09703, 143.86798, 147.77215]]
```

#### `simplified-readme-3.txt` (sha256 e55fb1784645a6c5515c322cc3e4ac828f82276e394e2cc93fc8a6df9f1a685b)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
outputs checked: triton and intj, 128 values each
mode=readme; 20000 calls × 7 batches; median
        path   triton us    intj us   speedup
   grid=(1,)       19.78       3.08      6.4x
   grid=(0,)       16.22       0.05    352.5x

  decode ns    build s
      160.8       0.03
RAW [[160.84135, 161.56185, 161.19865, 159.616, 161.3311, 159.09455, 158.45365], [19892.8405, 19921.39345, 19779.318, 19853.74595, 19748.7521, 19733.8995, 19692.8433], [3105.84365, 3092.0863, 3081.2459, 3073.4958, 3067.52125, 3069.94955, 3075.61595], [16243.1265, 16221.00185, 16199.25445, 16245.1751, 16241.4954, 16203.5744, 16189.7932], [46.0209, 45.96715, 46.57305, 45.78305, 45.80045, 46.88615, 46.5609]]
```

#### `simplified-lastkey-3.txt` (sha256 3d6bc36499a930d3a96beb80f8b82855a2ef537c509e14d075df9738bb5d3e9d)

```text
INTJ_FILE /tmp/intj-ab7/simplified/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.5
    4   alternate       53.4
   16      repeat       84.4
   16   alternate       87.4
   32      repeat      130.6
   32   alternate      135.4
RAW [[50.64587, 50.521585, 50.41596, 50.46584, 50.52808, 50.506215, 50.369875, 50.324355, 50.502875], [53.277625, 53.462945, 53.484295, 53.317605, 53.419115, 53.3568, 53.36824, 53.35147, 53.502755], [84.507595, 84.399425, 84.385225, 85.60595, 84.487265, 84.336265, 84.424085, 84.417985, 84.215215], [87.287285, 87.458845, 87.176465, 87.310975, 87.52166, 87.48738, 87.39388, 87.449125, 87.9573], [130.80717, 130.783685, 130.49554, 130.462695, 130.531115, 130.609695, 130.46242, 130.59849, 130.695165], [135.441045, 135.274655, 135.117385, 135.454465, 135.361185, 135.268125, 135.332335, 135.46767, 135.584325]]
```
