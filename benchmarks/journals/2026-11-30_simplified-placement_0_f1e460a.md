# Simplified branch placement check: `develop` `376e6ca` vs `simplified` `f1e460a` (index 0)

The `--last-key` 32 repeat row is the one row that
[`2026-11-30_simplified-bisect_0_f1e460a.md`](2026-11-30_simplified-bisect_0_f1e460a.md)
leaves outside the band. This journal asks whether simplified's hit path is slower,
or whether the default build happens to put its hot code badly. Both sides were
rebuilt at fixed code placements and timed with the plan's command.

**Answer: placement.** Across 16 placements spanning one 4 KB page, the 32 repeat
medians are 136.33 ns (develop) and 136.05 ns (simplified): D = −0.28 ns against a
2.73 ns band. Moving the same code alone shifts either side's median by up to 12 ns.
Every other `--last-key` row is in band in both tests.

- **First test, 8 placements within 128 bytes:** D = +3.79 ns against 2.66 ns, with
  simplified slower at 7 of 8 placements. Under its pre-registered rule, this
  **withdraws the Round 13 wording**. "A function-alignment flag moves develop by
  20 cycles" does not establish placement: shifts within 128 bytes leave simplified
  slower.
- **Counters:** both sides retire the same work per call (1927 instructions,
  332 branches, 65 taken, 391 loads, 146 stores, 1738.6 issued uops). The cycles
  follow how many uops come from the legacy decoder (MITE) instead of the uop cache
  (DSB). Those uops are delivered inside the module's `intj_call`, the unrolled
  32-argument decode. They enter at Task 2: 95 → 550 per call, 355 → 378 cycles.
- **Why 128 bytes was too narrow:** pads 0 and 64 share a 64-byte phase, yet
  simplified differs between them by about 11 cycles. So the uop cache's set
  mapping matters, and that mapping needs placements across the page. The second
  test, pre-registered after the first test and the counters, covers it.

## Environment

- **Trees:** the bisect's exports, `/tmp/intj-bis/d0` (`git archive 376e6ca`) and
  `/tmp/intj-bis/s` (`git archive f1e460a`, tree `6a93945`). Each has the bisect's
  scratch patch (the `RAW` line, `INTJ_FILE`, `check_outputs`). For counters and
  sampling, also `/tmp/intj-bis/t1` (`59efb38`) and `/tmp/intj-bis/t2` (`40a8243`).
- **Placements:** `pad_N.h` holds one top-level `__asm__(".text\n\t.skip N, 0xcc\n");`.
  `r13_layout_build.py` (verbatim in
  [`2026-11-30_simplified-layout_0_f1e460a.md`](2026-11-30_simplified-layout_0_f1e460a.md))
  appends `-include pad_N.h` to every rendered-module compile, below intj. N = 0 adds
  no flag. Each side and pad gets its own `TRITON_HOME`
  (`/tmp/intj-lay2/home-<side>-<N>`). Triton's `compile_so_from_src` cache holds the
  padded object, so the timing process, which renders the same source again, loads
  it.
  - `_intj_launcher_base` is built by `subprocess.run` and stays unpadded. It is not
    on the call path: the launcher's `ml_meth` is the module's entry.
- **Checks before timing** (`r13_pad_verify.sh`, output below):
  - In each side's 32-argument module, every `.text` function moves by exactly N
    against that side's N = 0 build. Only the CRT functions (`_init`,
    `deregister_tm_clones`, `register_tm_clones`, `__do_global_dtors_aux`,
    `frame_dummy`) and the `.cold` parts in `.text.unlikely` stay put.
  - **Deviation from the design.** The design asked for each N = 0 module to be
    byte-identical to the bisect's. It is not, because the module embeds the path of
    `_intj_launcher_base`, which lies inside `TRITON_HOME`. Instead: both N = 0
    modules have the bisect's section addresses. `s` has an identical `.text`. `d0`'s
    `.text` differs only in `lea` displacements to string literals.
- **Provenance:** every timed process printed its export's `intj.__file__` and the
  sha256 of each mapped `noop` module. `r13_pad_compare.py` checks the 32-argument one
  against the verify listing: 144 processes, 0 mismatches.
- **Machine:** Xeon Platinum 8480C, `taskset -c 0`. Before each run, no thread on
  CPU 0 or its SMT sibling 112 used more than 1 % CPU. MI308X (`gfx942`): every run
  held one `gpu-lock.sh` lock, and none reported outside load.
  - test 1: GPU 7;
  - test 2: GPU 6;
  - counters: GPUs 6 and 1;
  - sampling: GPU 3.

  All GPUs read 0 % use at 09:12.
- **Software:** Python 3.12.3, Torch `2.14.0.dev20260804+rocm7.1`, Triton `3.8.0`,
  g++ 13.3.0. CUDA: untested.
- **Time:** 2026-11-30 +08:00.
  - test 1: 09:17:39–09:26:24, load 2.73 → 7.06;
  - test 2: 09:53:51–10:11:23, load 1.05 → 1.15.

  An earlier test 2 attempt hit the 10-minute tool timeout after 54 of 96 processes.
  It was discarded and rerun from the start.
- **Command:** each process runs `r13_pad_driver.py --last-key --iters 100000 --batches 9`.
  That is `runpy` of the export's `benchmarks/bench_launch.py`, the plan's Step 2
  `--last-key` command, followed by the provenance lines.

## Design (pre-registered)

The design file, verbatim. Each part's timestamp was written before its first timed
process.

```markdown
# Round 13 placement check of `--last-key` 32 repeat: design (written before any run)

Question: is simplified's `--last-key` 32 repeat row slower than develop's at code
placements other than the default one?

- Trees: the bisect's exports `/tmp/intj-bis/d0` (`376e6ca`) and `/tmp/intj-bis/s` (`f1e460a`).
- Placements: N in {0, 16, 32, 48, 64, 80, 96, 112} bytes of padding at the start of the
  rendered module's `.text` (`-include pad_N.h`, a top-level `.skip N`), appended below
  intj to every rendered-module compile by `r13_layout_build.py`. N = 0 adds no flag.
  The same N on both sides. `intj_launcher_base` is built by `subprocess.run` and stays
  unpadded; it is not on the call path (the launcher's `ml_meth` is the module entry).
- Checks before timing: every `.text` function outside `.text.unlikely` of each side's
  32-argument module moves by exactly N against that side's N = 0 build; each N = 0
  module is byte-identical to the module the bisect timed (`/tmp/intj-bis/home-<side>`).
  Each timed process prints the sha256 of every `noop` module it mapped, which must be
  that home's padded build.
- Timing: the plan's command, `bench_launch.py --last-key --iters 100000 --batches 9`,
  on `taskset -c 0`, one `gpu-lock.sh` lock for all 48 processes, 3 rounds; the pad order
  is ascending in round 1, descending in round 2, odd-then-even in round 3, and the side
  order alternates per process.
- Statistic: per side and pad, the median of the 3 rounds (the plan's statistic). Then
  D = median over the 8 pads of simplified's medians − the same for develop, and
  B = 2 % of develop's (the row is above 100 ns).
- Decision, fixed now:
  - |D| ≤ B: the code is not slower across placements; the out-of-band default row is
    the default placement.
  - D > B: simplified is slower across placements; the layout ruling is withdrawn and
    the row is a regression to locate.
- Reported regardless of outcome: all 48 outputs, every row, the per-pad deltas and
  their signs, and pad 0 against the A/B's default-placement delta.
2026-11-30T09:15:37+08:00

## Second test: placements across one 4 KB page (written after the first test and the counters, before any run)

First test result: D = +3.85 ns > B = 2.66 ns, simplified slower at 7 of 8 placements, so
the Round 13 ruling as worded (alignment padding between functions) is withdrawn. The
counters then showed identical retired work and a difference only in uop-cache (DSB)
versus legacy-decoder (MITE) delivery inside `intj_call`, and pad 0 and pad 64 (same
64-byte phase) differ, so the uop cache's set mapping matters. 128 bytes cannot cover
it. Question: is simplified slower over placements spanning one 4 KB page?

- Placements: N = 272·k bytes for k = 0..15 (0 to 4080; 64-byte phases 0, 16, 32, 48 in
  turn), same mechanism, builds and checks as the first test.
- Timing: same command, one lock, 3 rounds; pad order ascending, descending, then
  even-k then odd-k; side order alternating per process.
- Statistic: as before, over the 16 placements.
- Decision, fixed now:
  - |D| ≤ B: over a page of placements simplified is not slower; the default build's
    excess is where `intj_call`'s hot code falls in the uop cache.
  - D > B: simplified's `intj_call` is slower at typical placements; the excess is a
    property of the code GCC emits for the Task 2 source, and only a change to the
    hot path's generated code could remove it (a reviewer decision under the Ultimate
    Goal's "without changing the launch hot path").
- Both tests are reported in full whatever this one shows.
2026-11-30T09:42:18+08:00
```

The second part's +3.85 ns was computed from the console's rounded values; full
precision gives +3.79 ns.

## Results

Statistic: per side and placement, the median of 3 rounds of each process's median
batch (from `RAW`, full precision). D is the median over placements of simplified's
values minus the same for develop. B is 2 % of develop's value above 100 ns, else
2 ns.

### Test 2: 16 placements across one page (`r13-pad-compare2.txt`)

| row | develop | simplified | D (ns) | B (ns) | band | simplified slower at |
|---|---:|---:|---:|---:|---|---:|
| 4 repeat | 50.44 | 50.53 | +0.10 | 2.00 | inside | 11/16 |
| 4 alternate | 53.46 | 53.37 | −0.08 | 2.00 | inside | 7/16 |
| 16 repeat | 83.64 | 84.56 | +0.91 | 2.00 | inside | 16/16 |
| 16 alternate | 86.64 | 87.77 | +1.13 | 2.00 | inside | 16/16 |
| **32 repeat** | 136.33 | 136.05 | **−0.28** | 2.73 | **inside** | 9/16 |
| 32 alternate | 146.77 | 147.31 | +0.54 | 2.94 | inside | 5/16 |

32 repeat per placement (ns):

| N | develop | simplified | delta |
|---:|---:|---:|---:|
| 0 | 132.70 | 136.11 | +3.41 |
| 272 | 142.68 | 132.95 | −9.73 |
| 544 | 132.03 | 142.51 | +10.48 |
| 816 | 136.37 | 132.59 | −3.78 |
| 1088 | 138.93 | 142.56 | +3.63 |
| 1360 | 136.77 | 140.15 | +3.38 |
| 1632 | 140.08 | 132.61 | −7.47 |
| 1904 | 136.30 | 133.49 | −2.80 |
| 2176 | 134.42 | 144.43 | +10.01 |
| 2448 | 143.95 | 140.81 | −3.14 |
| 2720 | 139.46 | 132.87 | −6.59 |
| 2992 | 132.05 | 135.99 | +3.95 |
| 3264 | 132.83 | 138.63 | +5.80 |
| 3536 | 134.54 | 138.03 | +3.48 |
| 3808 | 137.50 | 134.64 | −2.87 |
| 4080 | 131.82 | 132.39 | +0.57 |

N = 0 is the default build. Its +3.41 ns matches the A/B (+3.26) and the bisect
(+2.89). Each side's best placement is 131.8–132.4 ns. Its worst is 143.9 ns
(develop) and 144.4 ns (simplified).

### Test 1: 8 placements within 128 bytes (`r13-pad-compare1.txt`)

| row | develop | simplified | D (ns) | B (ns) | band | simplified slower at |
|---|---:|---:|---:|---:|---|---:|
| 4 repeat | 50.51 | 50.61 | +0.10 | 2.00 | inside | 6/8 |
| 4 alternate | 53.54 | 53.26 | −0.28 | 2.00 | inside | 2/8 |
| 16 repeat | 83.64 | 84.55 | +0.91 | 2.00 | inside | 8/8 |
| 16 alternate | 86.64 | 87.73 | +1.09 | 2.00 | inside | 8/8 |
| **32 repeat** | 132.82 | 136.61 | **+3.79** | 2.66 | **outside** | 7/8 |
| 32 alternate | 146.79 | 143.86 | −2.93 | 2.94 | inside | 4/8 |

32 repeat per placement (ns): N = 0 +3.82, 16 +0.86, 32 +1.43, 48 +3.73, 64 +5.71,
80 −1.87, 96 +3.11, 112 +5.87 (develop 132.11–140.84, simplified 134.07–138.97).

### Counters: same work, different front end (`r13-counters-d0-s.txt`)

These are user-space counts per 32 repeat call, each event counted alongside
instructions and cycles. Each value is the best of 5 by cycles, minus an empty loop.
Default builds (bisect homes), two rounds each:

| event | d0 | s |
|---|---:|---:|
| instructions | 1927.0 | 1927.0 |
| branches / taken / mispredicted | 332 / 65 / 0 | 332 / 65 / 0 |
| loads / stores (`MEM_INST_RETIRED`) | 391 / 146 | 391 / 146 |
| uops issued | 1739.0, 1738.6 | 1738.6, 1738.6 |
| split loads, split stores, store-forward blocks, 4K aliasing, L1D replacements | 0 | 0 |
| uops from the uop cache (`IDQ.DSB_UOPS`) | 1607, 1625 | 1510, 1408 |
| uops from the legacy decoder (`IDQ.MITE_UOPS`) | 73, 54 | 224, 107 |
| cycles | 354–360 | 361–368 (one run 391) |

Front-end counts at the test 1 placements, plus Task 1 and Task 2 (`r13-counters-fe.txt`;
values are round 1 / round 2, and cycles are the lowest of all runs):

| tree | N | DSB uops | MITE uops | DSB→MITE penalty cycles | cycles |
|---|---:|---:|---:|---:|---:|
| d0 | 0 | 1594 / 1573 | 72 / 108 | 1.5 / 0.6 | 356.3 |
| d0 | 16 | 1497 / 1428 | 192 / 240 | 5.0 / 6.6 | 361.4 |
| d0 | 32 | 1610 / 1590 | 142 / 144 | 0.8 / 1.0 | 356.1 |
| d0 | 48 | 1642 / 1656 | 43 / 33 | 0.4 / 0.5 | 354.6 |
| d0 | 64 | 1581 / 1616 | 51 / 74 | 1.1 / 1.1 | 355.4 |
| d0 | 80 | 1364 / 1250 | 307 / 319 | 5.1 / 6.1 | 368.2 |
| d0 | 96 | 1489 / 1621 | 142 / 111 | 2.2 / 1.6 | 355.4 |
| d0 | 112 | 1630 / 1638 | 49 / 33 | 0.7 / 0.4 | 355.3 |
| s | 0 | 1466 / 1492 | 159 / 199 | 1.6 / 1.8 | 357.8 |
| s | 16 | 1364 / 1372 | 323 / 258 | 7.9 / 5.4 | 361.7 |
| s | 32 | 1516 / 1490 | 188 / 159 | 4.4 / 4.5 | 359.3 |
| s | 48 | 1468 / 1365 | 134 / 266 | 4.6 / 6.0 | 355.6 |
| s | 64 | 1359 / 1371 | 303 / 369 | 11.0 / 11.5 | 368.6 |
| s | 80 | 1094 / 1183 | 536 / 548 | 12.8 / 12.7 | 376.1 |
| s | 96 | 1201 / 1238 | 468 / 452 | 11.5 / 11.3 | 371.5 |
| s | 112 | 1171 / 1204 | 491 / 483 | 8.7 / 9.1 | 371.2 |
| t1 | - | 1574 / 1664 | 103 / 88 | 0.9 / 0.7 | 355.0 |
| t2 | - | 1106 / 1068 | 555 / 546 | 4.8 / 4.2 | 378.3 |

The cycles follow the MITE count on both sides: develop pays it too at N = 16 and 80.
Task 1 matches develop; Task 2 moves 450 uops per call to the legacy decoder.

### Where the legacy-decoder uops are delivered (`r13-mite-sample.txt`)

`IDQ.MITE_UOPS` was sampled by IP (period 3000017, user space, non-precise) over
3×10⁷ call pairs per tree. An earlier attempt with period 2003 was throttled by
`perf_event_max_sample_rate` (2000/s) to about 170 samples per tree and is discarded.

| tree | samples | MITE uops/call | in the `noop` module | in `intj_call` | in `python3.12` |
|---|---:|---:|---:|---:|---:|
| d0 N=0 | 1421 | 71 | 95.4 % | 95.4 % | 4.6 % |
| d0 N=80 | 5852 | 293 | 90.2 % | 90.0 % | 9.8 % |
| s N=0 | 2253 | 113 | 98.8 % | 98.8 % | 1.2 % |
| s N=80 | 7848 | 392 | 88.9 % | 88.6 % | 11.0 % |
| t1 | 1284 | 64 | 95.5 % | 95.3 % | 4.4 % |
| t2 | 8638 | 432 | 96.5 % | 96.5 % | 3.5 % |

The per-call estimates agree with the counting runs.

## What this changes

- **The 32 repeat row is placement, not regression.** It is a property of where
  GCC's code for the 32-argument `intj_call` falls in the uop cache:
  - The Task 2 source (the `comp`/`dep`/`missed` arguments it removes, per the plan)
    changes that code without changing the work.
  - Over a page of placements, the two sides are 0.28 ns apart.
  - At any single placement, either side can be 10 ns slower.
- **Corrected reasoning.** The earlier argument in
  [`2026-11-29_simplified-ab_0_f1e460a.md`](2026-11-29_simplified-ab_0_f1e460a.md),
  [`2026-11-30_simplified-bisect_0_f1e460a.md`](2026-11-30_simplified-bisect_0_f1e460a.md)
  and [`2026-11-30_simplified-layout_0_f1e460a.md`](2026-11-30_simplified-layout_0_f1e460a.md)
  was: identical instruction counts, plus an alignment flag that moves develop. It
  does not establish placement. Test 1 found simplified slower across a 128-byte
  range. Those journals now point here.
- **16 repeat and 16 alternate** are slower at every placement, by +0.91 and
  +1.13 ns: a small real cost, inside the band. The layout journal counts 10 and
  12 more instructions per call from Task 2 on.
- **No source change follows.** Pinning one placement, for example with an alignment
  flag in `digest_flags`, would pick one row of the table above for every module,
  favorable here and unfavorable elsewhere.

## Raw data

### Placement checks (`r13-pad-verify1.txt`, `r13-pad-verify2.txt`)

Columns: shifts seen across the module's `.text` functions (0 is the CRT group),
matched functions, `intj_bound_entry`'s address mod 64, and the module's sha256
prefix. The N = 0 line also gives the bisect module's prefix.

```text
d0 N=0 26485f37a75f7fe9 bisect 3367342cc2ad461b
d0 N=16 shifts={ 0 16 } 24 syms, entry %64=0 sha 17f6003ce11e1ece
d0 N=32 shifts={ 0 32 } 24 syms, entry %64=16 sha 9351273a1dd89057
d0 N=48 shifts={ 0 48 } 24 syms, entry %64=32 sha 4c59fbc4336d1cc7
d0 N=64 shifts={ 0 64 } 24 syms, entry %64=48 sha 40f7b34eb19382c2
d0 N=80 shifts={ 0 80 } 24 syms, entry %64=0 sha 65a1776f6dc01ca7
d0 N=96 shifts={ 0 96 } 24 syms, entry %64=16 sha de4660977513457f
d0 N=112 shifts={ 0 112 } 24 syms, entry %64=32 sha 77c2c12903f72ba0
s N=0 9330d3d21c99fa8e bisect a288ae5e6fc1f17f
s N=16 shifts={ 0 16 } 22 syms, entry %64=0 sha fc89e0a2e57c3498
s N=32 shifts={ 0 32 } 22 syms, entry %64=16 sha 2aa97fbc85ffa1ea
s N=48 shifts={ 0 48 } 22 syms, entry %64=32 sha 1db91252604065ef
s N=64 shifts={ 0 64 } 22 syms, entry %64=48 sha 8a9495d55915fe72
s N=80 shifts={ 0 80 } 22 syms, entry %64=0 sha 2f6db4b7ea6838a1
s N=96 shifts={ 0 96 } 22 syms, entry %64=16 sha 2a37f9f1b1b29e46
s N=112 shifts={ 0 112 } 22 syms, entry %64=32 sha 8996690f3c07cc7d

d0 N=272 shifts={ 0 272 } 24 syms, entry %64=0 sha 38483fda961c0c87
d0 N=544 shifts={ 0 544 } 24 syms, entry %64=16 sha 9c1010a3cbc91f55
d0 N=816 shifts={ 0 816 } 24 syms, entry %64=32 sha 523c6d4663efe9c3
d0 N=1088 shifts={ 0 1088 } 24 syms, entry %64=48 sha 1e0594e64829ddff
d0 N=1360 shifts={ 0 1360 } 24 syms, entry %64=0 sha 5478b78c9611b13e
d0 N=1632 shifts={ 0 1632 } 24 syms, entry %64=16 sha 6b0b478faedec4fa
d0 N=1904 shifts={ 0 1904 } 24 syms, entry %64=32 sha 96bf139b9d02adc4
d0 N=2176 shifts={ 0 2176 } 24 syms, entry %64=48 sha 58232383def7d587
d0 N=2448 shifts={ 0 2448 } 24 syms, entry %64=0 sha 5bf0a23eb52c90b8
d0 N=2720 shifts={ 0 2720 } 24 syms, entry %64=16 sha 4cd74db094790630
d0 N=2992 shifts={ 0 2992 } 24 syms, entry %64=32 sha 08295d32527e0076
d0 N=3264 shifts={ 0 3264 } 24 syms, entry %64=48 sha 6d0740b18df12197
d0 N=3536 shifts={ 0 3536 } 24 syms, entry %64=0 sha 57a720e594756f66
d0 N=3808 shifts={ 0 3808 } 24 syms, entry %64=16 sha be90fbca763838da
d0 N=4080 shifts={ 0 4080 } 24 syms, entry %64=32 sha 835f9755ccfd626b
s N=0 9330d3d21c99fa8e bisect a288ae5e6fc1f17f
s N=272 shifts={ 0 272 } 22 syms, entry %64=0 sha c39bbacd89d28b2d
s N=544 shifts={ 0 544 } 22 syms, entry %64=16 sha 03eea51cd2eaaa4d
s N=816 shifts={ 0 816 } 22 syms, entry %64=32 sha 90ddf7e5290acda3
s N=1088 shifts={ 0 1088 } 22 syms, entry %64=48 sha 43188c7edf562c19
s N=1360 shifts={ 0 1360 } 22 syms, entry %64=0 sha fac5da0d2cd57663
s N=1632 shifts={ 0 1632 } 22 syms, entry %64=16 sha cacb42c200038e21
s N=1904 shifts={ 0 1904 } 22 syms, entry %64=32 sha 30cd6df660e64cef
s N=2176 shifts={ 0 2176 } 22 syms, entry %64=48 sha d66592cd7cc5512f
s N=2448 shifts={ 0 2448 } 22 syms, entry %64=0 sha cd4d244a55575c62
s N=2720 shifts={ 0 2720 } 22 syms, entry %64=16 sha 7220b80e33e1f483
s N=2992 shifts={ 0 2992 } 22 syms, entry %64=32 sha 18e0d22762440c13
s N=3264 shifts={ 0 3264 } 22 syms, entry %64=48 sha d6a991016d11f588
s N=3536 shifts={ 0 3536 } 22 syms, entry %64=0 sha 74d494a7738afad2
s N=3808 shifts={ 0 3808 } 22 syms, entry %64=16 sha 9e0473f2840fca2c
s N=4080 shifts={ 0 4080 } 22 syms, entry %64=32 sha c744f702f65a991b
```

### Comparisons (`r13_pad_compare.py` output)

Test 1:

```text
processes 48, provenance problems 0

4 repeat: develop 50.51  simplified 50.61  D +0.10  B 2.00  inside; simplified slower at 6/8

4 alternate: develop 53.54  simplified 53.26  D -0.28  B 2.00  inside; simplified slower at 2/8

16 repeat: develop 83.64  simplified 84.55  D +0.91  B 2.00  inside; simplified slower at 8/8

16 alternate: develop 86.64  simplified 87.73  D +1.09  B 2.00  inside; simplified slower at 8/8

32 repeat: develop 132.82  simplified 136.61  D +3.79  B 2.66  OUTSIDE; simplified slower at 7/8
  pad   develop simplified   delta
    0    132.38     136.20   +3.82
   16    135.59     136.45   +0.86
   32    132.64     134.07   +1.43
   48    132.31     136.04   +3.73
   64    133.00     138.72   +5.71
   80    140.84     138.97   -1.87
   96    133.65     136.76   +3.11
  112    132.11     137.97   +5.87

32 alternate: develop 146.79  simplified 143.86  D -2.93  B 2.94  inside; simplified slower at 4/8
```

Test 2:

```text
processes 96, provenance problems 0

4 repeat: develop 50.44  simplified 50.53  D +0.10  B 2.00  inside; simplified slower at 11/16

4 alternate: develop 53.46  simplified 53.37  D -0.08  B 2.00  inside; simplified slower at 7/16

16 repeat: develop 83.64  simplified 84.56  D +0.91  B 2.00  inside; simplified slower at 16/16

16 alternate: develop 86.64  simplified 87.77  D +1.13  B 2.00  inside; simplified slower at 16/16

32 repeat: develop 136.33  simplified 136.05  D -0.28  B 2.73  inside; simplified slower at 9/16
  pad   develop simplified   delta
    0    132.70     136.11   +3.41
  272    142.68     132.95   -9.73
  544    132.03     142.51  +10.48
  816    136.37     132.59   -3.78
 1088    138.93     142.56   +3.63
 1360    136.77     140.15   +3.38
 1632    140.08     132.61   -7.47
 1904    136.30     133.49   -2.80
 2176    134.42     144.43  +10.01
 2448    143.95     140.81   -3.14
 2720    139.46     132.87   -6.59
 2992    132.05     135.99   +3.95
 3264    132.83     138.63   +5.80
 3536    134.54     138.03   +3.48
 3808    137.50     134.64   -2.87
 4080    131.82     132.39   +0.57

32 alternate: develop 146.77  simplified 147.31  D +0.54  B 2.94  inside; simplified slower at 5/16
```

### Test 1 processes in run order (`r13-pad-measure.txt`, with each process's `RAW` line)

Each `RAW` inner list is one row's batch medians in ns/call, in the order 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate.

```text
gpu-lock: GPU 7
start 2026-11-30T09:17:39+08:00 load 2.73 7.47 12.89 HIP_VISIBLE_DEVICES=7
round 1 N=0 d0 exit 0: RAW [[50.594815, 50.71271, 50.632575, 50.629375, 50.64839, 50.58031, 50.51274, 50.50099, 50.45527], [53.71962, 53.81834, 53.831905, 53.83208, 53.87738, 53.76407, 53.682965, 53.767365, 53.74392], [83.97535, 83.885375, 83.893785, 83.817945, 83.90051, 83.851685, 83.96382, 83.782505, 83.85234], [86.996885, 86.981645, 86.961605, 87.006895, 86.820525, 86.89305, 86.85379, 86.992085, 86.94333], [131.780015, 132.09112, 132.342935, 133.286045, 133.14342, 132.237395, 132.56403, 131.57459, 131.821265], [148.103135, 146.052075, 147.05281, 144.071875, 145.10077, 146.431975, 148.10195, 147.183425, 147.580875]]
round 1 N=0 s exit 0: RAW [[50.836675, 50.924955, 50.72231, 50.73049, 50.59538, 50.61377, 50.640025, 50.622615, 50.590445], [53.38259, 53.40534, 53.40453, 53.345645, 54.53537, 53.45527, 53.25556, 53.30003, 53.30193], [84.50413, 84.497595, 84.463785, 84.47851, 84.46669, 84.530775, 84.57303, 84.41138, 84.453495], [87.722895, 87.656425, 87.70092, 87.626285, 87.71342, 87.47369, 87.692675, 87.642035, 87.64447], [136.203505, 135.96982, 137.081065, 134.729315, 135.07396, 138.690085, 136.631215, 136.205285, 134.06633], [144.78038, 147.752135, 147.41108, 147.625135, 144.02554, 145.375365, 159.38393, 145.233175, 143.45953]]
round 1 N=16 s exit 0: RAW [[50.796995, 50.886095, 50.691705, 50.690645, 50.6695, 50.8713, 50.651915, 50.682795, 50.67595], [53.535145, 54.2302, 53.51499, 53.52681, 53.51767, 53.57048, 53.56591, 53.65157, 53.578245], [84.65946, 84.635165, 84.60027, 84.57663, 85.676205, 84.695985, 84.55884, 84.61031, 84.51815], [87.596955, 87.49984, 87.798815, 87.62999, 87.690585, 87.933465, 88.379765, 87.79891, 87.822315], [137.307605, 134.919875, 139.474115, 135.711675, 131.63843, 134.351135, 136.578395, 133.04564, 136.074825], [142.40653, 139.295635, 140.20485, 141.97979, 141.83746, 142.100815, 142.128495, 142.00421, 139.87785]]
round 1 N=16 d0 exit 0: RAW [[50.55267, 50.52619, 50.4247, 50.34216, 50.366365, 50.40092, 50.33543, 50.337985, 50.474415], [53.645315, 53.67446, 53.55167, 53.64254, 53.699995, 53.598715, 53.60589, 53.61243, 53.716195], [83.82807, 83.758575, 83.866895, 84.384545, 83.731235, 83.7418, 83.803845, 83.77503, 83.83406], [86.54735, 86.626155, 86.51109, 87.946745, 86.75767, 86.65075, 86.70421, 86.64456, 86.78806], [136.147825, 135.549015, 134.601795, 138.06831, 136.86695, 135.25166, 136.64201, 135.716735, 136.301335], [150.167305, 151.548655, 151.71219, 149.850495, 151.013775, 151.29886, 152.08194, 150.369, 151.24369]]
round 1 N=32 d0 exit 0: RAW [[50.642585, 50.714715, 50.65433, 50.600255, 50.50548, 50.488235, 50.59084, 50.553075, 50.67709], [53.26952, 53.2133, 53.22211, 53.22578, 53.25801, 53.253865, 53.176235, 53.208495, 53.281165], [83.608895, 83.74203, 83.590305, 83.68713, 83.576335, 83.57003, 83.65245, 83.6655, 83.64269], [86.664215, 86.59761, 87.40344, 86.78631, 86.688765, 86.66672, 86.767425, 86.73646, 86.646135], [133.0452, 134.86933, 135.190125, 133.585545, 132.62653, 133.281485, 133.651005, 133.174495, 133.120855], [144.97091, 146.62736, 144.09747, 145.238475, 146.271735, 145.074925, 142.621165, 145.80314, 144.317255]]
round 1 N=32 s exit 0: RAW [[50.385655, 50.525895, 50.426235, 50.412465, 50.28714, 50.35268, 50.276505, 50.319315, 50.26583], [53.310815, 53.394845, 53.334715, 53.343805, 53.362845, 53.365355, 53.31562, 53.38356, 53.385435], [84.54964, 84.57406, 84.51441, 84.554165, 84.585235, 84.507325, 84.556015, 84.58006, 84.620795], [87.660505, 87.79622, 87.74938, 87.91065, 87.839705, 87.81796, 87.838055, 87.74841, 88.46784], [133.36315, 134.72067, 133.40539, 132.65271, 134.918345, 134.14358, 134.970845, 133.900215, 134.066575], [141.53238, 139.701405, 138.628615, 139.79992, 139.68504, 138.3644, 140.26599, 140.518225, 138.56926]]
round 1 N=48 s exit 0: RAW [[50.87189, 50.740415, 50.709545, 50.66737, 50.734105, 50.696765, 50.695255, 50.812075, 50.68538], [52.87747, 52.882675, 52.887885, 53.00415, 52.842215, 52.81464, 52.814255, 52.97433, 53.041615], [84.73212, 84.90075, 84.928415, 85.00472, 84.9129, 84.818755, 84.73733, 84.752, 84.685425], [87.81671, 88.236055, 88.146405, 88.16577, 88.335895, 88.23707, 87.966365, 87.91611, 88.00456], [136.609765, 136.16168, 137.39394, 135.767455, 134.675515, 134.22524, 136.110715, 137.37226, 135.40154], [144.051375, 143.824425, 143.422645, 143.07248, 143.343285, 142.783615, 141.51373, 142.77574, 143.126535]]
round 1 N=48 d0 exit 0: RAW [[50.617855, 50.63145, 50.574775, 50.44142, 50.57398, 50.581985, 50.52702, 50.53452, 50.407015], [53.89336, 53.982795, 53.79776, 53.913075, 53.87606, 53.707935, 53.764905, 53.93473, 54.050165], [83.55722, 83.72043, 83.535275, 83.424045, 83.592485, 83.44523, 83.573595, 83.63462, 83.45719], [86.592265, 86.717265, 86.54335, 86.59385, 86.52666, 86.51046, 86.461755, 86.52582, 86.4985], [131.35677, 133.389715, 132.51857, 132.632785, 132.335945, 132.51623, 132.394095, 132.142925, 131.71279], [143.352735, 143.773605, 144.438035, 144.01859, 144.33045, 141.141995, 141.88952, 144.289915, 142.028265]]
round 1 N=64 d0 exit 0: RAW [[50.43362, 50.458015, 50.498625, 50.33857, 50.3609, 50.286885, 91.56104, 104.708565, 50.452895], [53.29044, 53.18431, 53.33741, 53.28911, 53.354945, 53.325655, 53.29267, 53.292545, 53.299935], [83.757685, 83.723755, 83.64432, 83.69259, 83.764415, 84.516865, 83.607125, 83.72697, 83.5772], [86.622645, 86.647845, 86.7767, 86.771515, 86.63092, 86.70697, 87.882425, 86.85858, 86.668685], [135.26437, 133.54849, 133.778255, 132.429535, 132.505325, 133.920415, 132.31848, 132.547925, 133.003475], [148.707345, 149.51345, 146.293295, 146.18711, 148.32576, 149.710335, 144.05108, 147.45075, 148.105495]]
round 1 N=64 s exit 0: RAW [[50.486235, 50.602985, 50.48768, 50.41003, 50.533805, 50.454525, 50.459865, 50.476615, 50.515685], [54.32533, 53.286635, 53.11001, 53.07932, 53.069695, 53.074915, 53.10461, 53.104185, 53.153165], [84.611925, 84.54783, 84.51932, 84.464055, 84.504735, 84.47721, 84.473615, 84.460145, 84.36975], [87.635045, 87.580175, 87.7084, 87.569895, 87.830715, 87.50323, 87.746485, 87.770105, 87.817295], [138.71579, 137.26101, 182.135125, 193.63263, 139.821025, 138.96103, 137.801885, 138.494645, 138.217295], [150.806025, 148.642675, 148.88568, 148.40576, 147.376155, 148.593635, 149.67623, 148.8606, 146.69126]]
round 1 N=80 s exit 0: RAW [[50.68764, 50.919435, 50.73932, 50.692185, 50.66623, 50.64819, 50.71715, 50.688835, 50.74659], [53.71552, 53.643395, 53.754295, 53.697225, 53.664555, 53.708305, 53.70141, 53.602465, 53.73078], [84.72432, 84.48389, 84.521325, 84.44297, 84.610375, 84.56383, 84.62209, 84.51008, 84.465545], [87.72863, 87.61511, 87.593345, 87.583435, 87.908425, 87.758715, 87.8179, 87.74587, 87.74406], [138.5544, 142.74574, 138.442375, 138.63738, 138.81084, 139.573235, 139.8614, 136.646985, 140.68424], [146.726145, 144.12546, 140.955295, 142.949275, 145.464115, 142.274725, 142.34663, 146.21338, 144.029665]]
round 1 N=80 d0 exit 0: RAW [[50.341625, 50.29184, 50.261965, 50.38535, 50.23864, 50.30533, 50.30018, 50.313325, 50.33633], [53.6287, 53.63346, 53.70591, 53.658945, 53.68414, 53.695835, 53.732555, 53.7974, 53.593315], [83.7259, 83.829385, 83.779795, 83.84166, 83.787935, 83.78139, 83.669655, 84.592715, 83.773315], [86.74781, 86.75602, 86.80394, 86.713045, 86.73797, 86.707725, 86.773185, 86.82755, 86.69579], [140.755595, 142.630085, 139.76565, 139.77541, 141.845585, 142.26576, 139.16768, 141.04201, 140.83892], [153.499785, 150.871175, 151.46505, 151.99724, 150.406945, 151.37132, 152.572245, 151.629135, 150.66155]]
round 1 N=96 d0 exit 0: RAW [[50.61351, 50.627505, 50.53418, 50.465175, 50.500485, 50.585135, 50.5398, 50.6025, 50.563755], [53.142265, 53.14683, 53.204345, 53.033405, 53.344525, 53.265935, 53.25665, 53.456395, 53.370265], [84.27216, 83.8201, 83.764895, 83.82329, 83.776845, 83.74694, 84.65334, 83.72037, 83.78955], [86.841485, 86.91023, 86.805405, 86.70464, 86.81277, 86.751185, 86.82215, 86.747295, 88.09997], [134.13305, 132.392835, 134.90206, 132.37061, 133.648725, 135.42374, 132.98195, 133.555855, 133.95241], [148.186415, 147.11857, 148.013055, 148.96446, 149.52491, 146.95575, 149.12452, 149.75958, 147.38087]]
round 1 N=96 s exit 0: RAW [[50.78215, 50.610325, 50.60569, 50.627605, 50.646665, 50.528985, 50.5835, 50.55107, 50.54946], [53.641585, 53.665745, 53.54022, 53.597495, 53.63687, 53.58762, 53.644605, 53.668385, 53.695145], [84.59463, 85.767715, 84.448195, 85.87311, 84.49598, 85.690715, 84.502795, 85.70226, 84.4187], [88.967385, 87.66128, 88.91778, 87.61255, 88.80914, 87.739485, 89.58099, 87.73309, 88.982885], [136.595005, 136.77194, 136.400805, 137.544075, 137.375495, 137.146165, 136.29453, 137.8306, 136.745395], [146.461645, 146.749255, 146.73248, 146.65841, 146.072475, 147.631875, 147.553275, 144.051945, 146.884585]]
round 1 N=112 s exit 0: RAW [[50.74501, 50.83278, 50.66877, 50.66769, 50.65324, 50.66578, 50.612865, 50.58543, 50.655065], [52.86785, 53.011865, 52.86074, 52.973225, 52.92303, 52.87137, 52.884145, 53.0694, 53.030895], [84.52425, 84.61045, 84.56969, 84.492685, 84.528445, 84.48711, 84.47735, 84.42956, 84.41548], [87.785495, 87.94473, 87.917885, 87.85411, 87.85009, 87.89284, 87.7071, 87.817355, 87.620415], [137.558715, 139.435005, 137.164855, 138.214455, 137.973, 136.72782, 137.733825, 138.08198, 138.077565], [144.32578, 143.57524, 140.051335, 144.40661, 147.982095, 143.695205, 138.21154, 139.499335, 145.431115]]
round 1 N=112 d0 exit 0: RAW [[50.438715, 50.56438, 50.53763, 50.46492, 50.389365, 50.358935, 50.396655, 50.400845, 50.43046], [53.41233, 53.456675, 53.40954, 53.42259, 53.582015, 53.59441, 53.57119, 53.594995, 53.513755], [83.77786, 83.767085, 83.6303, 83.49058, 83.605625, 83.56997, 83.525545, 83.566345, 83.55137], [86.62966, 86.72459, 86.61098, 86.58384, 86.694205, 86.70516, 86.736875, 86.7703, 86.71116], [132.74976, 131.48884, 131.33452, 131.508855, 132.055145, 131.667595, 132.151415, 133.478565, 132.30558], [143.733055, 142.162335, 145.594905, 144.038965, 143.340095, 142.69851, 144.415265, 144.904095, 142.69711]]
round 2 N=112 d0 exit 0: RAW [[51.555465, 51.197205, 51.29528, 51.19508, 51.239105, 51.272215, 51.414365, 51.41139, 51.509515], [54.93081, 54.722205, 54.835915, 54.862505, 54.811335, 54.87844, 54.662005, 54.727715, 54.734055], [83.70521, 83.60447, 83.645555, 83.68182, 83.526975, 83.57099, 83.600025, 83.45538, 83.47856], [86.60351, 86.49207, 86.555035, 86.687265, 86.54852, 86.550655, 86.518045, 86.508245, 86.47545], [131.95862, 133.31781, 132.731945, 132.595555, 131.88982, 131.763715, 132.26731, 133.348275, 131.81987], [143.185705, 143.45809, 143.335465, 141.937215, 142.525575, 144.274995, 143.56495, 142.73261, 144.594805]]
round 2 N=112 s exit 0: RAW [[50.739635, 50.683925, 50.605865, 50.617845, 50.59294, 50.57401, 50.55386, 50.606195, 50.6347], [52.985555, 53.034185, 54.04521, 52.85716, 52.79871, 52.817615, 52.651565, 52.736945, 52.78903], [84.65186, 84.47102, 84.4393, 84.336285, 84.460545, 84.544065, 84.506945, 84.36193, 84.407225], [87.804485, 87.82976, 87.88706, 87.797985, 87.617905, 87.76813, 87.847375, 87.91388, 87.6836], [137.229495, 138.87781, 136.81472, 138.206255, 137.83729, 139.237155, 136.890295, 139.358065, 139.02699], [141.17471, 145.430155, 143.244405, 146.83972, 139.767815, 143.36849, 144.913255, 145.545255, 141.65669]]
round 2 N=96 s exit 0: RAW [[50.73035, 50.85149, 50.692665, 50.76402, 50.62114, 50.56791, 50.56672, 50.636515, 51.059785], [53.614335, 53.704245, 53.686545, 53.65869, 53.66904, 53.736835, 53.66154, 53.70511, 53.718115], [84.772345, 84.588, 84.63922, 85.756145, 84.83945, 84.56638, 84.588235, 84.592705, 84.365145], [87.61093, 87.733165, 87.5895, 87.831705, 87.78384, 87.76096, 87.755405, 87.770075, 87.68082], [137.96615, 136.171025, 136.318605, 137.6849, 137.66781, 136.22834, 136.219975, 136.855665, 136.226985], [140.765945, 139.8625, 142.399925, 142.432425, 141.23192, 145.90763, 142.629805, 139.56159, 142.294775]]
round 2 N=96 d0 exit 0: RAW [[50.630895, 50.546305, 50.44543, 50.50474, 50.432865, 50.5119, 50.470385, 50.48344, 50.561745], [53.24438, 54.79889, 54.78023, 54.89604, 54.86867, 53.26767, 53.37766, 53.308055, 53.379685], [84.377795, 83.73168, 83.643845, 83.6459, 83.6702, 83.6531, 83.6069, 83.57828, 83.61923], [89.414895, 86.550885, 86.621775, 86.49925, 86.584315, 86.54904, 86.684905, 86.540435, 86.5244], [134.17589, 136.30891, 132.63152, 134.03715, 133.79006, 133.68843, 131.99564, 132.190695, 132.85668], [147.93811, 144.51573, 146.0689, 146.6009, 146.374255, 149.018255, 149.173355, 148.13193, 145.16714]]
round 2 N=80 d0 exit 0: RAW [[51.29542, 50.534135, 50.945925, 50.393095, 51.02796, 50.484945, 51.119325, 50.37593, 51.044885], [54.242565, 53.567795, 54.254095, 53.55726, 54.396775, 53.678395, 54.17647, 53.478165, 54.196355], [83.787975, 83.74059, 83.72819, 83.671855, 83.58113, 83.68323, 83.8091, 83.86778, 83.76235], [86.59032, 86.62615, 87.057235, 86.71933, 86.715895, 86.675445, 86.697705, 86.618795, 86.57028], [141.435675, 139.4927, 140.407925, 137.431235, 134.29951, 135.88312, 137.56202, 139.788935, 140.741355], [150.387505, 152.63698, 151.852305, 149.76101, 152.617715, 151.795605, 151.727995, 149.849815, 151.493635]]
round 2 N=80 s exit 0: RAW [[50.695225, 50.636775, 50.63828, 50.599215, 50.63791, 50.741485, 50.7131, 50.75915, 50.73606], [53.727785, 53.67355, 53.601635, 53.66611, 53.726135, 53.57646, 53.49514, 53.547025, 53.575675], [84.73345, 84.705175, 84.57661, 84.655005, 84.607545, 84.55432, 84.78343, 84.47934, 84.546105], [87.675645, 87.7728, 87.6979, 87.777415, 87.75022, 87.655615, 87.597805, 88.25847, 87.78876], [139.8713, 139.763715, 136.114405, 136.883895, 139.63981, 139.61658, 137.543805, 136.444385, 139.12281], [145.375535, 140.94456, 143.434795, 145.138225, 142.04131, 140.93803, 142.753705, 142.90425, 142.213255]]
round 2 N=64 s exit 0: RAW [[50.544065, 50.479865, 50.45394, 50.459815, 50.468525, 50.419, 50.465135, 50.449955, 50.447045], [53.09505, 53.063935, 53.11917, 53.14933, 53.059055, 53.03921, 53.13571, 53.097525, 53.129475], [84.497275, 84.55766, 84.333935, 84.33487, 84.41057, 84.380485, 84.380815, 84.45196, 84.40944], [87.520435, 87.531735, 87.277075, 87.41976, 87.658665, 87.736645, 87.595165, 87.731655, 87.666835], [138.635165, 138.840275, 138.176805, 139.26754, 139.80915, 138.34798, 138.79346, 140.66056, 136.03395], [147.33751, 149.11632, 151.045845, 145.672125, 149.83883, 148.88673, 147.544165, 147.130385, 146.9008]]
round 2 N=64 d0 exit 0: RAW [[50.748495, 50.70687, 50.47839, 50.393915, 50.455245, 50.491635, 50.28933, 50.453005, 50.48467], [53.34924, 53.40304, 53.36832, 53.351395, 53.27068, 53.31801, 53.304085, 53.382715, 53.424315], [83.720225, 83.76438, 83.78359, 83.677885, 83.85343, 83.74256, 83.735545, 83.654285, 83.718645], [86.74496, 86.768515, 86.68582, 86.637675, 86.677155, 86.75303, 86.71858, 86.737305, 86.847125], [133.41649, 132.27765, 132.17864, 135.13332, 134.101165, 133.93598, 132.73052, 133.738665, 134.33331], [146.736105, 146.846595, 148.86214, 147.26783, 148.95989, 149.540025, 149.55745, 144.508905, 147.03884]]
round 2 N=48 d0 exit 0: RAW [[50.500505, 50.745905, 50.56771, 50.55031, 51.68297, 50.719875, 50.46608, 50.526385, 50.47469], [53.502375, 53.65762, 53.561435, 53.47343, 53.626085, 53.516955, 53.699495, 53.77354, 53.48099], [83.636955, 83.625255, 83.49013, 83.52791, 83.51988, 83.64255, 83.400165, 83.63394, 83.612065], [86.616125, 86.545935, 86.59101, 86.45789, 86.55731, 86.47017, 86.433265, 86.462325, 86.46181], [131.19106, 131.476075, 133.5318, 131.972465, 133.09093, 131.05839, 133.641185, 133.39164, 132.27113], [142.718295, 142.91451, 141.618085, 145.366885, 142.851765, 142.93304, 142.48556, 140.742405, 143.604565]]
round 2 N=48 s exit 0: RAW [[50.70613, 50.62358, 50.70144, 50.614595, 50.646065, 50.65238, 50.665865, 50.610815, 50.619305], [52.91871, 52.82973, 52.88929, 52.91513, 52.73424, 52.84261, 52.947225, 53.927005, 52.9419], [84.4719, 84.452065, 84.43833, 84.358585, 84.466915, 84.42645, 84.46874, 84.40043, 84.516275], [87.838135, 87.92006, 87.78203, 87.781055, 87.88084, 87.808135, 87.76199, 88.036625, 87.93427], [135.91743, 137.058365, 136.454425, 135.53068, 136.040805, 136.131295, 133.937965, 134.77349, 137.395375], [144.240315, 140.975635, 142.953155, 142.64797, 142.67681, 140.10387, 143.091955, 141.886485, 140.0997]]
round 2 N=32 s exit 0: RAW [[51.16612, 50.39877, 51.0661, 50.418845, 51.0857, 50.430825, 51.00397, 50.39864, 51.0618], [54.186005, 53.54263, 54.179215, 54.08953, 54.17682, 53.494985, 54.061035, 53.44615, 54.066745], [84.536645, 84.541835, 84.371755, 84.503465, 84.507465, 84.494025, 84.536965, 85.96796, 84.591365], [87.76484, 87.73645, 87.649955, 87.646315, 87.714075, 87.759615, 87.65882, 87.80785, 87.723005], [133.426365, 132.345345, 134.574035, 133.718415, 134.618315, 132.724535, 132.50989, 133.315055, 133.507045], [139.40196, 139.3669, 140.824155, 139.58396, 138.699765, 139.6915, 139.776795, 138.876625, 140.263865]]
round 2 N=32 d0 exit 0: RAW [[50.679595, 50.474065, 50.602835, 50.585655, 50.478735, 50.463845, 50.47685, 50.522885, 50.595455], [53.38846, 53.309915, 53.3396, 53.394995, 53.43888, 53.345065, 53.333165, 53.299005, 53.44241], [83.546645, 83.609825, 84.05138, 83.543445, 83.70931, 83.678445, 83.55424, 83.590005, 83.63462], [86.618805, 86.628955, 86.688235, 87.831355, 86.8581, 86.488405, 86.4508, 86.66954, 86.568105], [134.225945, 132.388825, 134.262885, 131.8976, 130.833325, 131.64197, 132.10173, 131.840505, 131.0964], [146.4261, 145.3551, 142.523755, 143.892665, 147.402125, 146.227555, 142.71146, 143.27562, 142.77482]]
round 2 N=16 d0 exit 0: RAW [[50.65875, 50.551985, 50.464305, 50.47233, 50.51455, 50.4859, 50.51304, 50.531875, 50.5865], [53.569265, 53.54379, 53.56191, 53.5912, 53.70272, 53.66553, 53.60185, 53.507305, 53.43057], [83.629945, 83.56665, 83.45543, 83.5571, 83.5631, 83.50418, 83.52099, 83.4714, 83.44435], [86.987485, 86.509095, 86.41494, 86.476035, 86.376535, 86.430085, 86.538325, 86.45355, 86.402105], [136.56655, 135.588655, 137.28181, 132.09651, 136.419475, 133.376025, 138.041075, 131.982485, 133.660245], [151.470195, 151.45003, 150.23421, 151.04734, 152.20999, 150.602255, 149.31588, 152.48545, 151.271275]]
round 2 N=16 s exit 0: RAW [[50.280445, 50.28215, 50.381865, 50.267205, 50.223435, 50.19233, 50.23297, 50.363065, 50.414675], [53.28631, 53.362645, 53.36194, 53.342355, 53.36958, 53.16607, 53.297355, 53.27322, 53.122635], [84.50706, 84.40583, 84.52547, 84.516635, 84.27684, 84.48875, 84.25955, 84.357115, 84.46374], [87.587955, 87.387455, 87.69162, 87.67542, 87.65413, 87.70227, 87.669735, 87.57569, 87.67029], [138.945155, 137.57669, 137.51159, 133.805915, 136.48946, 136.811415, 137.4352, 132.872915, 134.00759], [139.639455, 138.445675, 139.232685, 141.44367, 142.212735, 141.643325, 139.09453, 140.161115, 141.176475]]
round 2 N=0 s exit 0: RAW [[50.584035, 50.616775, 50.52265, 50.491575, 50.510265, 50.515865, 50.571555, 50.590685, 50.485845], [53.19203, 53.171195, 53.12637, 53.241095, 53.254145, 53.107745, 53.12561, 53.10881, 53.23605], [84.590995, 84.548365, 84.33445, 84.44605, 84.43587, 84.42041, 84.376625, 84.36607, 84.311405], [87.634165, 87.608715, 87.746915, 87.622445, 87.603015, 87.742745, 87.71872, 87.690445, 87.65361], [137.711475, 136.67071, 137.38553, 134.802435, 138.08264, 136.263, 136.39731, 136.35964, 137.566195], [149.127365, 146.351235, 147.6204, 144.930545, 146.82478, 148.8507, 146.836445, 146.292135, 147.519185]]
round 2 N=0 d0 exit 0: RAW [[50.556785, 50.557185, 50.43262, 50.42496, 50.3582, 50.44933, 50.461795, 50.388185, 50.5026], [53.429485, 53.482155, 53.529155, 53.58732, 53.533205, 53.531065, 53.565435, 53.55762, 53.41905], [83.608775, 83.66832, 83.497705, 83.56507, 83.433485, 83.52023, 83.48745, 83.459095, 83.49837], [86.45668, 86.558185, 86.509255, 86.576115, 86.562145, 86.5661, 86.54511, 86.48569, 86.500175], [134.310845, 134.225165, 132.975785, 132.788615, 132.897885, 133.721665, 134.272075, 133.88372, 133.87879], [147.282385, 145.020015, 145.21607, 145.73943, 147.24118, 140.441135, 144.55137, 148.60585, 148.137745]]
round 3 N=16 d0 exit 0: RAW [[50.70516, 50.277745, 50.35728, 50.39683, 50.446475, 50.57014, 50.5932, 50.56724, 50.517], [53.493685, 53.428205, 53.573, 53.570215, 53.47033, 53.640385, 53.636215, 53.514925, 53.487515], [83.65887, 83.600075, 83.528365, 83.47064, 83.59688, 83.558315, 83.589245, 83.62336, 83.621195], [86.64902, 86.418905, 86.44557, 86.395675, 86.439695, 86.612965, 86.67842, 86.749575, 86.6249], [134.2019, 135.66688, 137.694485, 135.876865, 134.869925, 135.658795, 135.013275, 135.25361, 133.956755], [150.93062, 152.129515, 151.080065, 150.0695, 151.11219, 151.26903, 151.40737, 151.695145, 152.75196]]
round 3 N=16 s exit 0: RAW [[50.362555, 50.32386, 50.38346, 50.28898, 50.225575, 50.15639, 50.30245, 50.16814, 50.123155], [54.346975, 53.309845, 53.0556, 53.15275, 53.18562, 53.174935, 53.316245, 53.34076, 53.30619], [84.5909, 84.646915, 84.549815, 84.56996, 84.606565, 84.598465, 84.45269, 84.340655, 84.60262], [87.74087, 87.599875, 87.60217, 87.702765, 87.55533, 87.80785, 87.396035, 87.55014, 87.514585], [135.36955, 135.93192, 136.45326, 138.93686, 135.17536, 136.527845, 137.639685, 137.60739, 132.754345], [143.226805, 141.25939, 142.82918, 138.72315, 141.469675, 141.935895, 139.870855, 141.87796, 141.15933]]
round 3 N=48 s exit 0: RAW [[50.731215, 50.63954, 50.678775, 50.636265, 50.67174, 50.652775, 50.632505, 50.65586, 50.634085], [53.274855, 52.886805, 52.80321, 52.70069, 52.812455, 52.789845, 52.955785, 52.79074, 52.924945], [84.51546, 84.59008, 85.90745, 84.54637, 84.565365, 84.60084, 84.487445, 84.47308, 84.5482], [87.96679, 88.00714, 87.84603, 87.953525, 87.915555, 87.837865, 87.843215, 87.935115, 88.007705], [136.75443, 135.78219, 135.600155, 134.788755, 135.859055, 135.571755, 134.49981, 134.08832, 134.853655], [142.862145, 141.54217, 143.020775, 142.6522, 143.720965, 143.093085, 142.94215, 143.99158, 143.500795]]
round 3 N=48 d0 exit 0: RAW [[50.523645, 50.51304, 50.386065, 50.428595, 50.395975, 50.48771, 50.35804, 50.372085, 50.35207], [53.302115, 53.911525, 53.5689, 53.503445, 53.563685, 53.49809, 53.62565, 53.573435, 53.56479], [83.51888, 83.59764, 83.449075, 83.574925, 83.4597, 83.54267, 84.64659, 83.757695, 83.45588], [86.53633, 86.544365, 86.562195, 86.66072, 86.624815, 86.56923, 86.41101, 86.605595, 86.533025], [132.08579, 132.184385, 133.688515, 133.176435, 132.308295, 132.181135, 132.976365, 132.8649, 132.045035], [143.126365, 145.46055, 142.83255, 141.096625, 142.882845, 142.912, 142.027745, 142.920035, 145.11817]]
round 3 N=80 d0 exit 0: RAW [[50.55796, 50.54577, 50.409055, 50.37592, 50.37322, 50.409655, 50.476255, 50.38803, 50.457195], [53.56217, 53.605435, 53.62762, 53.614575, 53.71588, 53.617915, 53.55386, 53.587895, 53.69634], [84.264395, 83.6481, 83.639075, 83.595255, 83.58963, 83.68227, 83.62367, 83.51714, 83.550065], [86.44019, 86.561795, 87.62358, 86.684945, 86.430765, 86.405805, 86.407155, 86.415475, 86.463965], [142.994815, 141.5119, 143.752785, 139.589805, 143.41198, 141.605025, 140.03321, 138.648045, 140.312605], [152.27448, 151.14491, 151.000545, 152.445645, 152.81751, 149.792165, 151.99469, 151.77959, 151.05045]]
round 3 N=80 s exit 0: RAW [[50.430755, 50.500645, 50.4737, 50.402935, 50.62236, 50.35695, 50.41914, 50.257105, 50.278415], [53.324545, 53.12275, 53.171365, 53.15575, 53.293335, 53.443325, 53.367145, 53.53643, 53.860105], [84.565015, 84.697235, 84.577145, 84.50371, 84.6354, 84.51211, 84.29857, 84.96565, 84.40642], [87.68947, 87.69149, 87.642775, 87.6985, 87.725805, 87.650345, 87.637225, 87.69517, 87.60537], [139.63626, 141.756445, 138.342545, 137.678075, 138.972435, 138.82268, 139.2421, 139.666155, 136.967125], [146.119705, 144.851825, 148.286895, 142.39023, 144.97085, 145.20237, 145.891895, 143.363445, 145.66079]]
round 3 N=112 s exit 0: RAW [[50.669185, 50.7618, 50.639525, 50.645425, 50.707935, 50.63874, 50.629645, 50.598095, 50.629355], [52.923355, 52.74445, 52.82466, 53.051845, 52.9952, 52.89685, 52.947525, 52.790425, 52.933755], [84.475185, 84.50251, 84.43461, 84.42011, 84.478225, 84.40885, 84.44829, 84.446265, 84.392765], [87.807865, 87.983275, 87.879625, 88.7381, 88.17443, 87.89146, 87.892575, 87.909015, 87.94664], [139.005075, 137.353135, 139.02094, 136.604375, 137.722185, 137.329765, 138.258995, 138.38656, 137.3479], [145.505885, 140.286695, 146.376915, 147.1537, 142.14343, 143.085555, 147.150755, 144.22925, 143.42025]]
round 3 N=112 d0 exit 0: RAW [[50.60315, 50.65104, 50.582405, 50.44214, 50.649245, 50.43547, 50.38346, 50.43112, 50.421215], [53.341245, 53.5072, 53.542315, 53.55376, 53.47551, 53.489115, 53.49401, 53.537225, 53.388415], [83.580025, 83.715395, 83.649615, 83.566805, 83.498445, 83.556465, 83.43956, 83.478905, 83.421695], [86.40132, 86.48621, 86.35272, 86.41033, 86.369375, 86.48287, 86.50817, 86.56872, 86.430425], [131.87905, 132.57139, 130.90272, 132.419765, 132.107865, 132.248915, 131.78262, 133.38486, 131.363705], [143.929915, 142.387335, 143.320875, 143.649235, 142.10988, 143.7167, 142.59917, 144.54379, 141.230155]]
round 3 N=0 d0 exit 0: RAW [[50.59078, 50.478835, 50.44015, 50.54449, 50.54762, 50.48829, 50.49718, 50.543235, 50.499945], [53.432425, 54.84283, 53.272305, 54.62802, 53.343565, 54.57737, 53.63779, 54.746925, 53.481025], [83.82789, 83.7142, 83.638085, 83.97501, 83.622215, 83.46595, 83.52218, 83.63376, 83.56306], [86.592765, 86.625605, 86.575005, 86.634745, 86.59522, 86.53084, 86.602155, 86.528085, 86.465055], [132.82472, 132.09586, 131.806565, 133.055755, 132.060085, 133.13133, 132.077785, 132.383775, 132.63737], [144.42589, 148.929015, 146.31094, 148.439105, 144.2077, 147.418205, 146.765715, 146.04283, 145.212075]]
round 3 N=0 s exit 0: RAW [[50.594015, 50.736945, 50.605, 50.52076, 50.59533, 50.57611, 50.523915, 50.463825, 50.48069], [53.200565, 53.208295, 53.216015, 53.19482, 53.218995, 53.302535, 53.20442, 53.234605, 53.2533], [84.589065, 84.5378, 84.437785, 84.46288, 84.38893, 84.46773, 84.39188, 84.491785, 84.39015], [87.68339, 87.814035, 87.668775, 87.652875, 87.485905, 87.5846, 87.584435, 87.55103, 87.560155], [134.8022, 136.449765, 137.01905, 135.306495, 135.04126, 135.50405, 136.08241, 134.586435, 134.080485], [146.89719, 147.74568, 146.891275, 145.155265, 145.48261, 147.68139, 147.55147, 143.665805, 145.62869]]
round 3 N=32 s exit 0: RAW [[50.479825, 50.53426, 50.446725, 50.334605, 50.319035, 50.31526, 51.55534, 50.62302, 50.38618], [53.510325, 53.428735, 53.447515, 53.456915, 53.21893, 53.272115, 53.25528, 53.30744, 53.229595], [84.60717, 84.555015, 84.66458, 84.606275, 84.712425, 84.561745, 84.703645, 84.73085, 84.731275], [87.619535, 87.63995, 87.571955, 87.675115, 87.81091, 87.61189, 87.748185, 87.970965, 87.638185], [134.367755, 135.898535, 135.54073, 135.670135, 137.29787, 135.447215, 132.938645, 134.193635, 135.111015], [140.813635, 141.33826, 140.660455, 142.32991, 140.15043, 140.990715, 142.072235, 142.142015, 140.86579]]
round 3 N=32 d0 exit 0: RAW [[50.826995, 50.59202, 50.67313, 50.65932, 51.1096, 50.553225, 50.545245, 50.693155, 50.631355], [53.475085, 53.41295, 53.32107, 53.34348, 53.46824, 53.294375, 53.325915, 53.55106, 53.39838], [84.91077, 83.970285, 83.96083, 83.77942, 83.77674, 83.61338, 83.54118, 83.51047, 83.636515], [86.705595, 86.737955, 86.799055, 86.65872, 86.54193, 86.74059, 86.692435, 86.722145, 86.77563], [133.00848, 132.63669, 134.796665, 132.32775, 133.191895, 132.638565, 131.83473, 131.398975, 131.403145], [145.99595, 145.136095, 141.81786, 141.80021, 146.38458, 146.542295, 145.169395, 144.46078, 141.22079]]
round 3 N=64 d0 exit 0: RAW [[50.648415, 50.5412, 50.39821, 50.561355, 50.432565, 50.53393, 50.38249, 50.45559, 50.5556], [53.388695, 53.501875, 53.45278, 53.98143, 53.15785, 53.28531, 53.29749, 53.42015, 53.42506], [83.783905, 83.79139, 83.716965, 83.661405, 84.832965, 83.826285, 83.521905, 83.581245, 83.609815], [86.72587, 86.67359, 86.746065, 86.612945, 86.537455, 86.725935, 86.535525, 86.57871, 86.508885], [133.026455, 132.884635, 130.778935, 132.01558, 131.948945, 131.67541, 131.35618, 135.14608, 137.22594], [142.46237, 145.83075, 148.9906, 145.831145, 141.876945, 147.23901, 147.58283, 145.915805, 147.78532]]
round 3 N=64 s exit 0: RAW [[51.96765, 51.17519, 50.90291, 50.920575, 50.856995, 51.22969, 50.722365, 50.96462, 50.78324], [53.57932, 53.464715, 53.52548, 53.5541, 53.521465, 53.48502, 53.566645, 53.440995, 53.609925], [84.516905, 84.540405, 84.42615, 84.427135, 84.490905, 84.52594, 84.547665, 84.397175, 84.33679], [87.51327, 87.716985, 87.60413, 87.56469, 87.681665, 87.672325, 87.56812, 87.639885, 87.674975], [139.75727, 138.781825, 137.89427, 137.61542, 137.753485, 172.309965, 138.15072, 139.026485, 136.99087], [149.309695, 149.27759, 147.995285, 147.70545, 147.679835, 146.01716, 146.85568, 149.291785, 184.224325]]
round 3 N=96 s exit 0: RAW [[50.46731, 50.96004, 50.184355, 50.916625, 50.22894, 50.8831, 75.86641, 51.032755, 50.365855], [53.4854, 54.109465, 53.525095, 54.11655, 53.35733, 54.183815, 53.54678, 54.194935, 53.50878], [84.658225, 84.63044, 84.66621, 84.562225, 84.611115, 84.552435, 84.57889, 84.625305, 117.46073], [88.702515, 87.88807, 87.669895, 87.83223, 87.8002, 87.777405, 88.532665, 87.77092, 87.77432], [137.30121, 136.440925, 136.72129, 136.654475, 139.10425, 136.516685, 176.49095, 154.99633, 136.76313], [147.51294, 145.434415, 149.55101, 148.148015, 146.7649, 148.0537, 147.88069, 148.34199, 150.75819]]
round 3 N=96 d0 exit 0: RAW [[51.50713, 50.7246, 50.559325, 50.61875, 50.661355, 50.603035, 50.560185, 50.557365, 50.53413], [53.250225, 53.295975, 53.250525, 53.25792, 53.22373, 53.18576, 53.24143, 54.500265, 53.555485], [83.8991, 83.8706, 83.85317, 83.831425, 83.902345, 83.87738, 83.78226, 83.848995, 83.896165], [86.873395, 86.782865, 86.882275, 86.76259, 86.901925, 86.71082, 86.844585, 86.853095, 86.824155], [133.3656, 133.28389, 134.49024, 133.782715, 132.934645, 133.50069, 134.233645, 132.884115, 133.204925], [148.00016, 148.75745, 146.47252, 149.708265, 149.929425, 200.12337, 235.734435, 147.328555, 149.85325]]
end 2026-11-30T09:26:24+08:00 load 7.06 5.69 9.84
```

### Test 2 processes in run order (`r13-pad-measure2.txt`, with each process's `RAW` line)

Each `RAW` inner list is one row's batch medians in ns/call, in the order 4 repeat, 4 alternate, 16 repeat, 16 alternate, 32 repeat, 32 alternate.

```text
gpu-lock: GPU 6
start 2026-11-30T09:53:51+08:00 load 1.05 1.74 3.61 HIP_VISIBLE_DEVICES=6
round 1 N=0 d0 exit 0: RAW [[50.27832, 50.37532, 50.21183, 50.26871, 50.16514, 50.140745, 50.12897, 50.101305, 50.34056], [53.35141, 53.4059, 53.41893, 53.458935, 53.390975, 53.400045, 53.43299, 53.36893, 53.40721], [84.00024, 83.828295, 83.85107, 83.810035, 83.834295, 83.79516, 83.820825, 83.83589, 83.868585], [86.92345, 86.865535, 86.91666, 86.83424, 86.72669, 86.84408, 86.80026, 86.811575, 86.769795], [133.529945, 134.302375, 134.80125, 132.2105, 133.071395, 131.941665, 134.346095, 131.682525, 134.61692], [149.18913, 148.197945, 146.140775, 143.925115, 148.864915, 146.891785, 143.122325, 146.817295, 147.390075]]
round 1 N=0 s exit 0: RAW [[50.83657, 50.709115, 50.61166, 50.71369, 50.644265, 50.66514, 50.655425, 50.66219, 50.5878], [53.443615, 53.426555, 53.453135, 53.376485, 53.37993, 53.295225, 53.386255, 53.522605, 53.46011], [84.48943, 84.64474, 84.63088, 84.461365, 84.442615, 84.504865, 84.467255, 84.475365, 84.42286], [87.72223, 87.649905, 87.659255, 87.610965, 87.786605, 87.68337, 87.77149, 87.80506, 87.902815], [133.159745, 134.689635, 134.39894, 137.454545, 135.09497, 135.326895, 135.474785, 136.31566, 135.05111], [149.484925, 145.831015, 147.434735, 147.53402, 147.513085, 146.933155, 144.70495, 148.324275, 146.948595]]
round 1 N=272 s exit 0: RAW [[50.35272, 51.10825, 50.938105, 51.028915, 50.966655, 50.49413, 50.355125, 50.469025, 50.500715], [54.005135, 53.379935, 53.416855, 53.4145, 53.368935, 53.89233, 53.76173, 53.91622, 53.870955], [84.26058, 84.599375, 84.531145, 84.60497, 84.52507, 84.468335, 84.40342, 84.43748, 84.48204], [87.73452, 87.622215, 87.419925, 87.627765, 87.6613, 87.628995, 87.780565, 87.628405, 87.62945], [132.72597, 134.06192, 132.02647, 131.611775, 133.190415, 132.55122, 131.5158, 132.524815, 132.67228], [150.16502, 148.95075, 151.388045, 150.384075, 147.87014, 148.884165, 151.03375, 151.752795, 147.75825]]
round 1 N=272 d0 exit 0: RAW [[50.526875, 50.476385, 51.620355, 50.68339, 50.369325, 50.420925, 50.400675, 50.424205, 50.46155], [53.310615, 53.36317, 53.27347, 53.347625, 53.41881, 53.5949, 53.35299, 53.28208, 53.301955], [83.83287, 83.755845, 83.666255, 83.78087, 83.74924, 83.72452, 83.67104, 83.817205, 83.72138], [86.659565, 86.707045, 86.579935, 86.65078, 86.78755, 86.726745, 86.610545, 86.51321, 86.70756], [142.526335, 142.101565, 142.62137, 142.347595, 142.112425, 143.010965, 142.748115, 142.57449, 142.36543], [150.86481, 151.18279, 150.40427, 150.215245, 150.81057, 151.314255, 149.79218, 151.51356, 152.09208]]
round 1 N=544 d0 exit 0: RAW [[50.605655, 50.39028, 50.49693, 50.422595, 50.37706, 50.45412, 50.361765, 50.36863, 50.47865], [54.216695, 53.5076, 53.30826, 53.08658, 53.255445, 53.296815, 53.24438, 53.285485, 53.315385], [83.704475, 83.568025, 83.5131, 83.539305, 83.487335, 83.524, 83.48793, 83.62391, 83.51103], [86.69999, 86.626945, 86.711145, 86.667995, 86.601465, 86.60218, 86.583075, 86.679685, 86.58063], [132.48165, 130.89896, 131.557955, 131.547245, 132.09365, 131.46837, 131.36314, 133.25774, 131.4698], [149.26709, 145.474905, 146.632215, 147.959175, 146.25994, 145.34773, 147.4922, 148.007405, 143.676025]]
round 1 N=544 s exit 0: RAW [[50.50666, 50.405935, 50.417365, 50.397465, 50.43062, 50.385655, 50.9693, 50.246735, 50.313815], [53.473615, 53.334135, 53.752955, 53.718055, 53.42807, 53.44796, 53.345365, 53.536975, 53.612555], [84.92274, 86.17689, 85.05744, 84.824315, 84.71509, 84.640525, 84.68195, 84.61255, 84.60683], [87.92952, 87.900435, 87.78415, 87.95429, 87.829745, 87.85116, 87.74369, 87.932165, 88.061545], [144.26564, 144.406295, 139.19272, 142.30349, 144.077695, 142.28556, 141.45395, 138.155615, 139.09267], [147.49387, 147.00847, 148.85006, 148.885945, 146.3358, 149.45748, 147.996765, 148.71835, 144.369865]]
round 1 N=816 s exit 0: RAW [[50.67437, 50.601185, 50.57546, 50.57358, 50.547345, 50.544105, 50.537355, 50.592165, 50.485775], [52.811715, 52.82244, 52.96725, 52.81357, 52.92315, 53.34841, 52.959795, 52.993675, 53.01355], [84.48778, 84.53555, 84.34279, 84.323545, 84.33182, 85.65953, 84.63418, 84.44229, 84.53209], [88.095115, 88.09508, 88.043855, 87.857625, 88.01994, 87.961105, 87.871735, 87.94866, 87.740995], [135.29935, 132.55456, 133.34032, 132.2614, 134.22759, 132.235055, 132.592835, 131.78665, 133.21194], [138.029725, 137.28546, 138.361035, 136.247725, 137.37587, 137.14831, 139.22551, 137.752715, 137.838765]]
round 1 N=816 d0 exit 0: RAW [[50.430775, 50.28959, 50.2769, 50.295635, 50.470765, 50.354565, 50.25446, 50.34312, 50.33137], [53.24371, 53.170775, 53.208525, 53.277645, 53.23089, 53.241665, 53.28667, 53.276335, 53.257815], [83.382515, 83.57253, 83.33743, 83.405915, 83.926735, 83.393375, 83.41223, 83.39501, 83.36562], [86.54971, 86.47727, 86.463215, 87.7865, 86.463245, 86.530015, 86.51535, 86.538215, 86.58317], [136.373835, 136.950635, 137.72861, 134.87627, 135.885055, 136.45575, 136.35803, 135.2966, 138.72705], [143.792255, 145.599325, 142.954445, 144.79775, 145.266625, 144.84274, 144.202895, 144.069745, 146.930095]]
round 1 N=1088 d0 exit 0: RAW [[50.43928, 50.506305, 50.331505, 50.293565, 50.311885, 50.08449, 50.23539, 50.205225, 50.256695], [53.239305, 53.28715, 53.31226, 53.362305, 53.35979, 53.40479, 53.57837, 53.568495, 53.34689], [83.63588, 83.540265, 83.63077, 83.568115, 83.585015, 83.57951, 83.493615, 83.57113, 83.5255], [86.98894, 86.622025, 86.55124, 86.536595, 86.484065, 86.542085, 86.547515, 87.811485, 86.705525], [136.10321, 140.42803, 137.34886, 136.57145, 137.667455, 139.648605, 135.124715, 136.991025, 137.96544], [143.76729, 139.708985, 140.67296, 141.70775, 140.677195, 139.704235, 142.79945, 143.16203, 142.35716]]
round 1 N=1088 s exit 0: RAW [[50.705365, 50.33255, 50.504455, 50.52081, 50.466915, 50.533965, 50.55559, 50.59282, 50.621275], [53.12466, 53.32808, 53.22674, 53.247805, 53.211475, 53.271215, 53.10794, 53.17436, 53.224905], [84.46957, 84.478445, 84.35231, 84.496715, 84.29104, 84.27171, 84.378375, 84.27649, 84.45664], [87.559415, 87.630985, 87.730225, 87.53491, 88.03432, 87.605755, 87.676565, 87.650105, 87.68194], [143.430415, 142.706075, 142.985915, 144.61988, 142.555155, 141.39483, 140.852215, 140.367785, 142.016955], [151.87231, 149.797655, 150.475695, 152.00612, 151.863435, 150.325955, 151.369225, 151.866745, 150.32827]]
round 1 N=1360 s exit 0: RAW [[50.792685, 50.71753, 50.618935, 50.61653, 50.69693, 50.747675, 50.700645, 50.673155, 50.62202], [53.517685, 55.01637, 55.08144, 55.010645, 55.025305, 53.704015, 53.78672, 53.70477, 53.732035], [84.83965, 84.689265, 85.00047, 84.74072, 84.80592, 84.7299, 84.65773, 92.88262, 84.751255], [87.75973, 87.87207, 87.762735, 87.812755, 87.7251, 87.749625, 87.638565, 88.350385, 87.86056], [139.9807, 140.735975, 139.227565, 141.06068, 140.834465, 141.791465, 139.228895, 140.19067, 141.29458], [148.52358, 149.345835, 146.21828, 148.407115, 149.952, 148.473035, 148.739265, 149.27667, 148.986405]]
round 1 N=1360 d0 exit 0: RAW [[51.556165, 50.574425, 51.60172, 50.373825, 51.58086, 50.40702, 51.59101, 50.320475, 51.571325], [53.617885, 53.60116, 53.77154, 53.745035, 53.67506, 53.64038, 53.759325, 53.56313, 53.70737], [83.69954, 83.53417, 83.581415, 83.493045, 83.614335, 83.481395, 83.56484, 83.58385, 83.576185], [86.50566, 86.49892, 86.566875, 86.630045, 86.539535, 86.508645, 86.53553, 86.568555, 86.578175], [137.841155, 136.67617, 137.047135, 136.85796, 140.12829, 138.11262, 137.34465, 137.81167, 137.06851], [150.167165, 148.960675, 149.44637, 150.954565, 150.25284, 148.22894, 149.3325, 149.99533, 149.691525]]
round 1 N=1632 d0 exit 0: RAW [[50.779965, 51.83046, 50.620415, 51.81081, 50.61333, 51.73542, 50.589755, 51.693295, 50.539815], [54.514135, 53.154805, 54.369655, 53.279475, 54.54171, 53.27608, 54.435945, 53.246875, 54.342005], [85.188865, 83.70713, 83.76219, 83.647025, 83.623775, 85.03014, 85.09989, 85.03862, 85.20363], [88.147125, 86.767605, 86.818635, 86.714395, 86.64352, 88.17683, 88.146075, 88.0822, 88.19345], [136.932965, 140.62443, 140.07669, 141.89156, 137.50149, 142.32414, 140.576735, 139.70329, 139.331495], [149.52993, 150.583905, 147.97261, 149.628635, 149.191755, 148.781315, 149.61591, 149.878415, 148.72631]]
round 1 N=1632 s exit 0: RAW [[50.367325, 50.478875, 50.52134, 50.40538, 50.412305, 50.5064, 50.42562, 50.453395, 50.48643], [53.47198, 53.46543, 53.463775, 53.33976, 53.3407, 53.366825, 53.32726, 53.39356, 53.39809], [84.717095, 84.720995, 84.584035, 84.58856, 84.694835, 84.565665, 84.574345, 84.63547, 84.684105], [87.730295, 87.72914, 87.97152, 87.70628, 87.81382, 87.71258, 87.761065, 87.7668, 87.803935], [132.99418, 132.273015, 132.43184, 133.04156, 132.963165, 131.944505, 133.45176, 132.609885, 132.13951], [147.32373, 144.143855, 145.067055, 144.37378, 148.303945, 146.48888, 144.43595, 146.63424, 147.324315]]
round 1 N=1904 s exit 0: RAW [[50.934775, 50.90993, 50.87067, 50.82139, 50.881495, 50.78891, 50.799065, 50.79002, 50.800185], [53.29903, 53.343, 53.197675, 53.269155, 53.033255, 53.28702, 53.11634, 53.045415, 53.15458], [84.614625, 84.50474, 84.457605, 84.42989, 84.468095, 84.434125, 84.531755, 84.330955, 84.269385], [87.902995, 87.8591, 87.75704, 87.945935, 87.96854, 87.978215, 88.068415, 87.974375, 87.924565], [133.66191, 133.71359, 134.90962, 134.740635, 132.741675, 134.72877, 135.01643, 133.85651, 133.03426], [139.48113, 138.71175, 138.631625, 138.748785, 139.772855, 138.813935, 137.791855, 137.95005, 139.963525]]
round 1 N=1904 d0 exit 0: RAW [[50.399465, 50.882575, 50.27165, 50.843915, 50.249535, 50.86694, 50.168585, 50.87838, 51.349235], [53.447075, 53.913705, 53.15747, 54.151155, 53.479625, 54.024965, 53.476975, 54.11639, 53.363935], [83.50564, 83.49247, 83.397855, 83.36171, 83.42311, 83.3252, 83.450435, 83.40004, 83.41532], [86.558655, 86.65116, 86.592465, 86.6439, 86.523655, 86.527495, 86.38542, 86.396275, 86.345865], [137.021075, 135.670495, 137.89802, 137.75102, 136.13481, 135.395765, 133.68376, 134.20256, 134.26269], [146.051025, 146.22124, 146.75511, 143.01389, 145.09258, 146.163665, 146.188585, 142.442405, 146.31279]]
round 1 N=2176 d0 exit 0: RAW [[50.28323, 50.147705, 50.282985, 50.749605, 50.12523, 50.04996, 50.10749, 50.113675, 50.03067], [53.20732, 53.22059, 53.28062, 53.222885, 53.377865, 53.28762, 53.268385, 53.2755, 54.45744], [83.59605, 83.579595, 83.493295, 83.602615, 83.524855, 83.569945, 83.401805, 83.393205, 83.41498], [86.68087, 86.654505, 86.532425, 86.65009, 86.61958, 86.642545, 86.628255, 86.658015, 86.39385], [136.108285, 136.80621, 137.10036, 133.230055, 133.049615, 133.50101, 132.91403, 136.210745, 134.09203], [148.44862, 147.351795, 149.393765, 144.07558, 146.349155, 146.63978, 146.41043, 145.014005, 148.74048]]
round 1 N=2176 s exit 0: RAW [[50.429525, 50.513265, 50.59412, 50.650875, 50.43986, 50.599605, 50.52299, 50.52337, 50.69443], [53.168485, 53.19168, 53.239905, 53.219555, 53.17546, 53.336745, 53.798525, 53.27377, 53.25742], [84.50608, 85.170735, 84.325965, 85.004285, 84.38716, 85.006615, 85.758665, 84.98287, 84.380535], [87.684005, 88.472425, 87.60596, 88.267555, 87.581835, 88.19668, 87.692925, 88.39006, 87.77814], [145.117725, 142.65368, 144.615965, 143.836885, 142.34268, 143.379385, 144.3447, 145.919615, 144.033265], [151.22181, 152.05635, 151.58975, 150.2013, 150.830725, 151.062275, 150.828615, 150.02106, 151.51688]]
round 1 N=2448 s exit 0: RAW [[50.41808, 50.48917, 50.54705, 50.43033, 50.472275, 50.3756, 50.438225, 50.369905, 50.35053], [53.261865, 53.207145, 53.225475, 53.281405, 53.23653, 53.237805, 53.305225, 53.27153, 53.318105], [84.769945, 85.332755, 84.65883, 84.632205, 84.399965, 84.404935, 84.378745, 84.44962, 84.42904], [89.095945, 87.86076, 87.702945, 87.772695, 87.693005, 87.90401, 87.66888, 87.76321, 87.77548], [142.564645, 142.66384, 135.89071, 138.69818, 139.209985, 140.794565, 137.73697, 140.8059, 141.28406], [145.50711, 139.91219, 145.640585, 144.43604, 145.55221, 141.19401, 145.974515, 146.014035, 145.09273]]
round 1 N=2448 d0 exit 0: RAW [[50.640545, 50.690285, 50.4397, 50.3542, 50.156475, 50.412565, 50.2126, 50.445395, 50.210525], [53.349235, 53.47579, 53.17208, 53.773835, 53.38453, 53.76955, 53.39145, 53.635435, 53.572075], [83.87946, 83.68878, 83.726075, 83.522585, 83.59342, 84.0873, 83.634715, 83.62601, 83.61084], [86.49985, 86.6891, 86.345665, 87.63955, 86.69407, 86.44801, 86.64626, 86.59138, 86.455325], [145.12341, 140.223215, 140.377605, 144.529495, 145.55503, 142.94205, 142.400165, 142.97696, 144.550085], [151.32154, 150.5605, 152.04129, 152.084075, 150.576565, 152.21853, 151.98562, 151.312045, 150.311025]]
round 1 N=2720 d0 exit 0: RAW [[52.28863, 50.69802, 50.55066, 50.672745, 50.46169, 52.089635, 51.92977, 52.209235, 51.940025], [53.349145, 53.636755, 53.225955, 53.563105, 53.28153, 53.60027, 53.24894, 53.561215, 53.30005], [83.613905, 83.62295, 83.49007, 83.47089, 83.452875, 83.48805, 84.027225, 83.522025, 83.566725], [86.523455, 86.627405, 86.61562, 86.66108, 86.5513, 86.599615, 86.52522, 87.6132, 86.746415], [139.070565, 139.202575, 139.903755, 141.104965, 136.173185, 138.86818, 141.12749, 141.68337, 134.625655], [146.52394, 143.644375, 143.11652, 140.2161, 144.867605, 143.28541, 146.44986, 141.853905, 146.49594]]
round 1 N=2720 s exit 0: RAW [[50.59971, 50.394175, 50.383085, 50.31056, 50.390215, 50.3907, 50.3272, 50.387825, 50.2392], [53.401095, 53.4667, 53.4388, 53.40176, 53.445815, 53.50658, 53.382225, 53.396075, 53.39833], [84.659775, 85.101635, 84.57854, 84.631025, 84.57138, 84.436915, 84.500365, 84.53259, 84.612905], [87.64312, 87.66955, 87.678565, 88.238555, 87.798335, 87.788375, 87.80478, 87.82343, 87.565595], [132.63029, 132.99774, 133.77501, 132.874455, 131.94783, 131.7511, 133.70611, 132.01211, 134.3854], [136.683355, 137.13637, 137.38486, 138.231135, 137.677315, 138.134445, 136.64636, 138.17003, 136.789815]]
round 1 N=2992 s exit 0: RAW [[50.714145, 50.80577, 50.685575, 50.6352, 50.68715, 50.72532, 50.60644, 50.665675, 50.64781], [52.958075, 52.91807, 53.11689, 53.02474, 53.00676, 53.0738, 53.024895, 52.903405, 52.901345], [84.748615, 84.776455, 85.024985, 85.12724, 84.840325, 84.965825, 84.862, 84.56702, 84.65445], [88.964265, 88.340675, 88.45489, 88.686935, 88.237915, 88.46427, 88.26873, 88.77815, 88.44876], [135.388085, 136.88999, 135.565265, 136.055635, 134.758655, 136.44157, 135.583575, 137.21403, 135.93292], [142.94169, 143.03419, 142.32135, 141.648145, 141.789725, 141.362575, 142.093035, 142.08111, 141.45186]]
round 1 N=2992 d0 exit 0: RAW [[50.444125, 50.425875, 50.364685, 50.60225, 50.396195, 50.417405, 50.465415, 50.4092, 50.46079], [53.36805, 53.364675, 53.471635, 53.5011, 53.437785, 53.53239, 53.516825, 53.60141, 53.518825], [83.706305, 83.611675, 83.673915, 83.656005, 83.600715, 83.661355, 83.60167, 83.693125, 83.64181], [86.6223, 86.52864, 86.698485, 86.776905, 86.73584, 86.621755, 86.697745, 86.700435, 86.75947], [131.811875, 133.66855, 131.96333, 132.66083, 134.009605, 132.612075, 131.79865, 132.045225, 131.964235], [143.719635, 144.376335, 148.364645, 144.67839, 143.54141, 145.110735, 145.4002, 143.929375, 144.04581]]
round 1 N=3264 d0 exit 0: RAW [[50.231195, 50.460435, 50.21799, 50.21979, 50.49104, 50.516805, 50.306455, 50.307565, 50.349925], [53.1404, 53.14434, 53.329975, 53.220255, 53.187845, 53.17686, 53.112295, 53.244825, 53.046805], [83.644525, 83.698115, 83.67536, 83.775705, 83.78709, 83.786065, 83.713285, 83.691265, 83.771635], [86.838515, 86.89178, 86.847745, 86.80125, 86.77134, 86.585715, 86.7026, 86.777765, 86.765325], [133.3113, 132.610385, 131.32253, 132.83837, 135.09, 132.834295, 131.974845, 130.43613, 132.945975], [143.297155, 143.721025, 145.331085, 147.788015, 145.806435, 142.244625, 143.01169, 144.19113, 145.71741]]
round 1 N=3264 s exit 0: RAW [[50.60544, 51.146265, 51.174745, 51.06715, 51.19704, 50.343595, 50.45102, 50.45064, 50.471315], [53.81573, 53.35117, 53.363205, 53.2765, 53.34797, 53.86284, 53.82552, 53.87103, 53.68704], [84.49092, 84.44255, 84.419045, 84.478715, 84.356005, 84.281095, 84.404335, 84.43805, 84.465345], [87.609065, 87.599525, 87.608565, 87.56791, 87.700905, 87.687895, 87.627745, 87.58794, 87.619605], [136.54157, 137.24807, 140.37846, 137.678345, 136.07664, 138.413035, 139.05808, 137.104155, 137.076345], [150.527805, 150.321105, 150.76159, 149.644965, 149.903265, 150.199555, 146.552135, 149.570165, 151.19993]]
round 1 N=3536 s exit 0: RAW [[50.500945, 50.6691, 50.52788, 50.77219, 50.597795, 50.71174, 51.72558, 50.80818, 50.418385], [53.560015, 53.48589, 53.49605, 53.326495, 53.40454, 53.455705, 53.71008, 53.38398, 53.512865], [84.744815, 84.697755, 84.6622, 84.686775, 84.49752, 84.540085, 84.554805, 84.506725, 84.62637], [87.82562, 87.77597, 87.79336, 87.82266, 87.823745, 87.897825, 87.692865, 87.47994, 87.785755], [138.79069, 137.26959, 137.9084, 137.458425, 138.863875, 136.091955, 134.658805, 137.20224, 137.975705], [147.96087, 145.97717, 146.333515, 147.367255, 147.968795, 146.460425, 146.51791, 144.4636, 147.896025]]
round 1 N=3536 d0 exit 0: RAW [[50.31563, 50.510965, 50.3445, 50.33938, 50.36521, 50.36504, 50.469, 50.35417, 50.332405], [53.539955, 53.64864, 53.72477, 53.661295, 53.737695, 53.60009, 53.63691, 53.649015, 53.534945], [83.85943, 84.02477, 83.89555, 83.88081, 83.86374, 83.644485, 83.73085, 83.815615, 83.79283], [86.74655, 86.67242, 139.78938, 144.657335, 86.75049, 86.562035, 86.7271, 86.65946, 86.58359], [135.07751, 134.71398, 132.67522, 136.250035, 135.597285, 132.957925, 134.38135, 134.333775, 136.04397], [149.88066, 148.766405, 150.60201, 150.237925, 149.43611, 150.229095, 149.9706, 149.665165, 149.098225]]
round 1 N=3808 d0 exit 0: RAW [[50.702545, 50.558645, 50.621905, 50.545015, 50.500485, 50.437035, 50.599495, 50.43966, 50.395725], [53.79045, 53.108855, 53.13747, 53.167105, 53.062115, 53.12496, 53.0504, 53.186095, 53.353855], [84.322265, 84.05944, 83.98569, 84.704285, 85.25212, 84.101105, 83.74242, 83.89509, 83.907975], [86.8571, 87.042385, 87.809225, 86.79588, 87.280115, 87.13701, 87.533995, 87.353465, 87.299425], [162.082175, 137.9236, 136.836355, 135.22826, 136.701005, 134.97477, 138.016535, 138.364445, 137.504005], [183.994325, 148.24789, 148.96512, 149.058695, 147.02448, 147.61615, 151.14075, 149.469425, 148.8565]]
round 1 N=3808 s exit 0: RAW [[52.23078, 52.40188, 52.17804, 52.321665, 52.206945, 52.26081, 52.088405, 52.13257, 52.047175], [55.23965, 55.140535, 55.16938, 55.16706, 55.324645, 55.18066, 55.16808, 55.235675, 55.466395], [86.43305, 86.52456, 86.39226, 86.35016, 86.403295, 86.36545, 86.304725, 86.32759, 86.39667], [89.351825, 89.552005, 89.30615, 89.20889, 89.348795, 89.35395, 89.384645, 89.346975, 89.308055], [136.18525, 136.30566, 135.653605, 136.204495, 136.632595, 137.298085, 136.69976, 134.54625, 135.712895], [149.57116, 148.700345, 148.78251, 149.754445, 149.53128, 145.625515, 149.594545, 151.13556, 148.515755]]
round 1 N=4080 s exit 0: RAW [[50.7836, 50.78189, 50.695425, 50.77689, 50.674355, 50.68543, 50.655935, 50.694085, 50.65353], [53.04272, 53.11646, 53.00245, 53.00933, 52.99981, 53.12478, 52.97393, 52.97545, 52.892235], [84.554275, 84.506315, 84.558535, 84.49584, 84.496995, 84.70108, 84.56078, 85.255945, 84.45544], [87.93259, 88.02144, 87.87169, 87.92687, 87.739785, 87.931565, 88.93924, 88.15587, 87.9789], [133.02295, 133.20276, 134.405615, 132.10479, 131.39109, 132.226, 132.688005, 132.34117, 132.083995], [138.804935, 139.35351, 139.004135, 139.32953, 140.29023, 138.824455, 139.32768, 139.554145, 139.14025]]
round 1 N=4080 d0 exit 0: RAW [[50.348585, 50.534165, 50.40474, 50.581635, 50.601925, 50.49614, 50.44018, 50.4927, 50.396575], [53.588275, 53.377745, 53.298765, 53.37706, 53.49287, 53.73613, 53.59408, 53.83153, 54.578185], [83.566145, 83.95344, 84.129935, 83.43584, 83.291255, 83.322475, 83.42445, 83.49154, 83.421645], [87.76428, 86.894535, 86.62636, 86.666325, 86.513695, 86.48733, 86.524095, 86.6416, 86.527945], [132.09752, 131.017295, 132.259935, 131.95944, 131.282415, 131.4972, 131.677845, 131.246305, 131.304505], [144.48642, 142.972925, 143.373915, 142.113285, 143.67745, 145.01013, 142.197455, 142.40209, 144.72332]]
round 2 N=4080 d0 exit 0: RAW [[50.872055, 50.505275, 50.778955, 50.408305, 50.643165, 50.312185, 50.667145, 50.25649, 50.43404], [53.34701, 53.340235, 53.33908, 53.338705, 53.25315, 53.33861, 53.27472, 53.321345, 53.382285], [83.488915, 83.528615, 84.228515, 83.54366, 83.476535, 83.491225, 83.539095, 83.50532, 83.465255], [87.834005, 86.83327, 86.62451, 86.66553, 86.50741, 86.567215, 86.676635, 86.593745, 86.61625], [132.75425, 132.12311, 131.666425, 131.77689, 131.098425, 132.93086, 131.358745, 131.8213, 132.59286], [141.28654, 144.24548, 146.350585, 142.55605, 143.42638, 142.276325, 142.327165, 142.02424, 143.279205]]
round 2 N=4080 s exit 0: RAW [[51.007655, 51.70521, 51.502495, 51.48247, 51.556, 50.845755, 50.852545, 50.933725, 50.839135], [53.65389, 53.069495, 52.961105, 53.07065, 53.18858, 53.829065, 53.95817, 54.47789, 53.767285], [84.70283, 116.111355, 84.77578, 84.658125, 84.55104, 84.54954, 84.596195, 84.65466, 84.56022], [89.46789, 88.220625, 88.03145, 87.965955, 88.204265, 88.21657, 88.20063, 88.21254, 129.987615], [133.39066, 133.19695, 131.249425, 131.74364, 132.48247, 131.30546, 131.3839, 132.477005, 132.389755], [137.234015, 140.411325, 185.019685, 136.33139, 137.42433, 136.98146, 136.62262, 136.37744, 136.27861]]
round 2 N=3808 s exit 0: RAW [[50.581265, 50.64625, 50.434905, 50.58679, 50.443825, 50.49802, 50.33246, 50.481615, 50.301015], [53.54921, 53.39897, 82.48025, 127.480695, 58.714325, 53.487095, 53.60672, 53.50609, 53.683115], [84.641, 84.568365, 84.583115, 84.442985, 84.448855, 84.490035, 84.459065, 84.64502, 84.55273], [87.76769, 87.741915, 87.891095, 87.831055, 87.832475, 87.905925, 87.775685, 87.73788, 87.58196], [133.927445, 136.18825, 136.11017, 135.788655, 134.707115, 133.67517, 133.4478, 134.637205, 133.803865], [260.66905, 147.75096, 145.971315, 148.537505, 148.110505, 146.26551, 145.88758, 147.9015, 148.92714]]
round 2 N=3808 d0 exit 0: RAW [[50.86165, 51.004525, 50.72035, 50.72926, 50.62252, 50.574585, 50.56371, 50.63056, 50.69649], [53.371415, 53.430375, 53.543685, 53.48657, 53.50583, 53.537, 53.51225, 53.48537, 53.492975], [84.27493, 84.30258, 84.042095, 84.29851, 83.947, 84.24446, 83.97264, 84.06679, 84.12683], [88.564185, 87.3843, 87.7458, 87.4627, 87.5056, 87.22623, 156.34189, 123.93627, 87.664475], [139.284225, 138.519945, 137.26318, 138.239555, 136.308825, 138.995275, 139.23147, 136.66556, 136.555425], [152.455105, 151.47562, 148.335105, 149.774135, 151.90436, 151.151605, 149.685825, 151.63549, 149.351425]]
round 2 N=3536 d0 exit 0: RAW [[51.663075, 51.70432, 51.61968, 51.487665, 52.908725, 51.81741, 51.582545, 51.54248, 51.54535], [53.775375, 53.70274, 53.754015, 53.735215, 53.724025, 53.760395, 53.70651, 53.653425, 53.754925], [84.44005, 84.42481, 84.472485, 84.45893, 84.364175, 84.345715, 84.379155, 84.45218, 84.5444], [87.391435, 87.439305, 87.558015, 87.60604, 87.64143, 87.54561, 87.533, 87.29623, 87.228465], [136.655895, 134.314715, 135.74671, 134.42295, 134.4934, 134.54469, 136.94657, 136.300595, 133.868095], [151.053085, 152.51643, 151.56417, 152.661315, 150.793395, 151.60549, 152.571135, 150.89398, 152.11283]]
round 2 N=3536 s exit 0: RAW [[50.463485, 50.447855, 50.475095, 50.386655, 50.44186, 50.405875, 50.52158, 50.42788, 50.431965], [53.247215, 66.49483, 53.336565, 53.343495, 53.397755, 53.312495, 53.45605, 53.29908, 53.269045], [84.8841, 84.673015, 93.42075, 84.67253, 84.68973, 84.585915, 84.5529, 84.56896, 84.583515], [87.62479, 87.72765, 95.50465, 87.628525, 87.619975, 87.773765, 87.747695, 87.541195, 87.672965], [139.482065, 136.451755, 135.62651, 138.93955, 140.165155, 137.146275, 136.63831, 138.02545, 139.079055], [145.182325, 146.364205, 148.24765, 149.979465, 148.485635, 149.202715, 149.5737, 241.846775, 255.58226]]
round 2 N=3264 s exit 0: RAW [[51.67601, 50.89466, 51.475075, 50.864985, 51.411035, 50.868825, 51.429685, 50.71394, 51.38741], [53.95804, 53.5747, 54.223675, 53.439995, 54.023025, 53.48731, 54.0891, 53.47348, 54.12835], [84.73133, 84.707955, 84.52446, 84.52654, 84.68706, 84.60509, 84.57898, 84.5703, 84.709565], [87.778125, 87.783645, 87.792085, 87.722755, 87.607045, 87.69849, 87.63204, 87.67187, 87.596065], [140.52969, 139.58616, 141.173655, 136.7934, 138.29416, 140.997055, 138.036185, 137.0514, 139.43828], [150.374915, 149.77033, 150.99474, 150.47696, 150.930615, 149.866765, 150.01494, 150.23047, 150.3296]]
round 2 N=3264 d0 exit 0: RAW [[50.45752, 50.46214, 50.455265, 50.38876, 50.2768, 50.39046, 50.404915, 50.41581, 50.437725], [53.12063, 53.072275, 53.025775, 53.09791, 53.242995, 53.168825, 53.120315, 53.01442, 53.155545], [83.81321, 83.665755, 83.57211, 83.519655, 83.638555, 83.69488, 83.61591, 83.603045, 83.56644], [86.631385, 86.550665, 86.62106, 86.619955, 86.6536, 86.564045, 86.52587, 86.58524, 86.451025], [133.33306, 134.77426, 133.721885, 131.5548, 131.55585, 134.893805, 134.98765, 131.83589, 133.760625], [145.06603, 144.93347, 145.62643, 147.89011, 146.29394, 144.73897, 142.867855, 147.089135, 146.170425]]
round 2 N=2992 d0 exit 0: RAW [[51.981235, 51.21776, 50.397525, 51.14039, 50.59395, 52.606495, 51.90205, 52.63335, 51.968715], [53.64619, 54.27623, 53.563055, 54.385945, 53.70199, 54.3219, 53.540315, 54.266255, 53.617575], [83.595775, 83.6971, 83.797775, 83.577495, 83.53979, 83.48207, 83.627415, 83.589335, 83.61671], [86.581435, 86.51282, 86.44681, 86.50799, 86.470295, 86.63138, 86.64413, 86.98862, 86.531265], [132.60801, 131.70405, 132.220255, 133.070535, 131.84283, 131.19282, 131.998665, 132.22102, 132.09546], [146.446045, 144.46792, 145.639895, 144.4877, 144.450245, 146.566325, 149.367865, 144.99918, 143.95882]]
round 2 N=2992 s exit 0: RAW [[50.94676, 50.90961, 50.83871, 50.777745, 50.815855, 52.000815, 50.970145, 50.87143, 50.749765], [53.101275, 53.14177, 53.27846, 53.18063, 53.068025, 53.01379, 52.94004, 53.08668, 53.013025], [86.567665, 85.039515, 85.21371, 85.11925, 85.116385, 86.239795, 86.321615, 86.47017, 86.62518], [90.109045, 88.553225, 88.442325, 88.786815, 88.75373, 90.432655, 89.964045, 90.20487, 89.6934], [136.140915, 136.79621, 137.16704, 137.6434, 135.603105, 136.2665, 135.643785, 135.15143, 136.37552], [142.608085, 143.316645, 142.171475, 142.05469, 143.376135, 141.349185, 142.344705, 141.881235, 142.67323]]
round 2 N=2720 s exit 0: RAW [[50.538805, 50.45861, 51.2867, 50.27491, 50.37207, 50.343195, 50.382215, 50.46416, 50.36792], [53.375, 53.428485, 53.376745, 53.31771, 53.262265, 53.357595, 54.542715, 53.518375, 53.264535], [84.40177, 84.57255, 84.480245, 84.38003, 84.397475, 84.399145, 84.406495, 84.4918, 84.49028], [87.715825, 87.540365, 87.486185, 87.552755, 87.592785, 87.65343, 87.65516, 87.447575, 87.613115], [134.17468, 132.193265, 132.556695, 132.36991, 132.69805, 131.66796, 133.20327, 132.132825, 132.405045], [139.275095, 136.24382, 137.916255, 137.37145, 137.279025, 136.25799, 136.650865, 136.873055, 136.28383]]
round 2 N=2720 d0 exit 0: RAW [[50.60006, 50.368945, 50.46082, 50.351385, 50.36097, 50.41354, 50.40219, 50.449095, 50.44474], [53.25986, 53.30185, 53.234085, 53.524485, 53.265995, 53.38796, 53.351495, 53.366045, 53.35949], [83.856835, 83.640685, 83.58888, 83.643355, 84.68621, 83.75951, 83.523895, 83.60546, 83.597655], [86.69047, 86.62208, 86.605655, 86.65807, 86.616065, 86.598505, 86.7548, 86.693965, 86.70705], [141.25069, 134.820685, 138.656015, 140.052525, 140.183365, 136.87202, 138.854845, 140.834345, 139.459735], [141.630735, 142.34625, 143.39808, 143.848935, 140.171215, 143.97283, 146.196695, 145.866225, 140.9491]]
round 2 N=2448 d0 exit 0: RAW [[50.514455, 50.97971, 50.955555, 50.99177, 50.91202, 50.30719, 50.43432, 50.121755, 50.200665], [53.93518, 53.27563, 53.320045, 53.40594, 53.319405, 53.81539, 54.030185, 53.951685, 54.111305], [84.57842, 83.57681, 84.193515, 83.41149, 83.93372, 83.478175, 84.112475, 83.49036, 85.14224], [87.33706, 86.63282, 87.14144, 86.3573, 86.977525, 86.32773, 86.97222, 86.31169, 86.991125], [145.831515, 145.137285, 145.22129, 141.82048, 143.910435, 144.14197, 144.894395, 141.55819, 143.113795], [152.63742, 152.08687, 149.133295, 152.53719, 152.629215, 150.75618, 152.53414, 152.458515, 152.337635]]
round 2 N=2448 s exit 0: RAW [[50.58809, 50.53868, 50.540905, 50.414955, 50.31781, 50.399085, 50.43798, 50.41747, 50.441355], [53.266605, 53.26332, 53.40091, 53.32099, 53.339915, 53.370815, 53.227155, 53.11884, 53.26206], [84.962735, 84.67463, 84.893005, 84.83676, 84.81955, 85.57717, 84.982915, 85.021295, 85.031385], [88.09813, 87.868585, 87.875965, 88.92518, 88.045715, 87.964, 88.22655, 88.08875, 88.05612], [141.920165, 141.983315, 139.07449, 140.876245, 142.272305, 141.52813, 139.67024, 141.502595, 140.69849], [145.47688, 142.820295, 146.045795, 146.36514, 144.392295, 143.832935, 146.81099, 146.829905, 144.87379]]
round 2 N=2176 s exit 0: RAW [[50.68489, 50.569055, 50.601995, 50.53353, 50.620955, 50.40601, 50.39501, 50.3943, 50.534855], [53.312825, 53.135435, 53.200815, 53.239675, 53.25851, 53.265905, 53.166425, 53.164855, 53.16813], [84.50415, 84.47116, 84.461525, 84.522265, 84.40896, 84.394775, 84.505355, 84.34566, 84.79816], [87.675335, 87.624825, 87.680185, 87.706395, 87.740185, 87.569335, 87.608455, 87.511375, 87.70747], [145.639625, 142.502345, 144.8034, 144.63332, 143.25992, 143.416685, 144.431325, 144.93057, 143.157755], [152.315365, 152.371755, 152.24958, 150.365525, 152.484955, 151.88676, 152.2588, 149.979315, 152.16009]]
round 2 N=2176 d0 exit 0: RAW [[50.64526, 50.350275, 50.41945, 50.366325, 50.48469, 50.142255, 50.281435, 50.25826, 50.205555], [53.00994, 53.028135, 53.091295, 53.17726, 53.06312, 53.153565, 53.27821, 53.30009, 53.258285], [83.907195, 83.7668, 83.672235, 83.688285, 83.6692, 83.59291, 83.60994, 83.64573, 83.577], [86.645785, 86.814365, 86.74215, 86.829665, 87.142115, 86.800045, 86.756065, 86.91188, 86.68299], [134.417405, 136.08371, 136.461975, 134.08748, 134.14482, 134.4841, 135.44796, 134.189445, 134.324955], [150.37312, 149.338405, 145.38936, 148.71053, 149.17974, 146.243745, 146.53587, 149.501765, 148.33837]]
round 2 N=1904 d0 exit 0: RAW [[50.735825, 50.528995, 50.413365, 58.748475, 50.38097, 50.297725, 50.27572, 50.24695, 50.23428], [53.273945, 53.41296, 53.344715, 53.432975, 53.36907, 53.380165, 53.33025, 53.28409, 53.29458], [83.70845, 83.80869, 83.595905, 83.58451, 83.55818, 83.49492, 83.58838, 83.739595, 83.51585], [86.516375, 86.489905, 86.4934, 86.579165, 86.592355, 86.66092, 86.521635, 86.65667, 86.631355], [135.35769, 134.226195, 135.174395, 134.804635, 136.29536, 138.521845, 136.593515, 136.400315, 138.74979], [144.46561, 143.192725, 145.408045, 146.90138, 144.29659, 143.53203, 145.54754, 146.7255, 143.58902]]
round 2 N=1904 s exit 0: RAW [[50.75367, 50.625965, 50.59459, 50.56157, 50.603455, 50.629995, 50.636615, 50.56285, 50.535545], [52.950095, 53.009395, 52.90924, 52.94608, 53.14553, 52.960545, 52.799015, 52.944975, 52.89485], [84.655715, 84.478935, 84.462665, 84.465735, 84.397075, 84.524085, 84.54862, 84.416425, 84.47013], [87.95418, 87.87067, 87.941005, 87.838815, 87.74195, 87.72729, 87.79687, 87.9565, 87.833585], [133.002655, 133.58431, 134.02508, 134.54361, 132.54802, 133.261185, 134.10265, 133.493835, 132.23582], [138.276465, 138.46776, 138.059135, 136.823795, 139.841785, 138.952265, 139.27416, 137.32708, 138.46219]]
round 2 N=1632 s exit 0: RAW [[50.543755, 50.66341, 50.548105, 50.460165, 50.58893, 50.524505, 50.49693, 50.507615, 50.547005], [53.62531, 53.561525, 53.603375, 53.640205, 53.570395, 53.54972, 53.529985, 53.56542, 53.562685], [84.766845, 84.681945, 84.595815, 84.528665, 84.734505, 84.4291, 84.491275, 84.43288, 84.532405], [87.57292, 87.671045, 87.73376, 87.86161, 87.61473, 87.59873, 87.639785, 87.627615, 87.6939], [132.78894, 133.5098, 133.45542, 132.1708, 133.37208, 133.68947, 133.11831, 133.912655, 133.32967], [149.489995, 145.158325, 146.08185, 147.6506, 145.143215, 145.80953, 147.87661, 147.2977, 143.082315]]
round 2 N=1632 d0 exit 0: RAW [[50.606735, 50.721015, 50.57589, 50.51213, 50.479635, 50.45528, 50.489675, 50.5387, 50.453695], [53.26004, 53.47396, 53.42027, 53.46079, 53.537515, 53.497775, 53.478165, 53.353765, 53.5143], [83.90045, 83.577885, 83.622705, 83.64114, 83.694945, 83.74651, 83.69338, 83.657805, 83.638135], [86.716795, 86.697115, 86.69897, 86.836195, 86.866935, 86.610915, 86.806585, 86.778255, 86.735405], [137.345575, 140.85397, 141.525125, 140.393495, 139.05674, 140.29132, 142.028385, 140.235245, 141.028965], [149.867355, 150.36152, 148.66587, 150.164475, 149.49751, 151.357655, 148.9415, 149.789205, 149.43459]]
round 2 N=1360 d0 exit 0: RAW [[50.51447, 50.459115, 50.45309, 50.461395, 50.521945, 50.45518, 50.538855, 50.39033, 50.47819], [53.269225, 53.36857, 53.353925, 53.517145, 53.34155, 53.48799, 53.31666, 53.312955, 53.431585], [83.593935, 83.558085, 83.480775, 83.558575, 83.512925, 83.542855, 83.579815, 83.512235, 83.613575], [86.50689, 86.495615, 86.4875, 86.553995, 86.48329, 86.37379, 86.404635, 86.42325, 86.45198], [133.503175, 140.91432, 137.91695, 139.32811, 137.67636, 136.075335, 134.60427, 135.701345, 136.77015], [150.21112, 150.703255, 148.395685, 151.316725, 151.20859, 150.45537, 150.13711, 151.49861, 148.58003]]
round 2 N=1360 s exit 0: RAW [[50.78423, 50.626815, 50.735225, 50.668835, 50.666555, 50.6409, 50.670245, 51.84153, 50.801], [53.448605, 53.619395, 53.628035, 53.535325, 53.711005, 53.69478, 53.745935, 53.686825, 53.71103], [84.527255, 84.6001, 84.493075, 84.508065, 84.63615, 84.65652, 84.56102, 84.51618, 84.516755], [87.582755, 87.687275, 87.70873, 87.713725, 87.737745, 87.66451, 87.67388, 87.70209, 87.43542], [139.745715, 140.544135, 138.9642, 139.903755, 140.14663, 141.40329, 138.81943, 141.007725, 141.884725], [148.38147, 146.992045, 149.00353, 148.603505, 147.17335, 147.048315, 149.44892, 148.39801, 147.680855]]
round 2 N=1088 s exit 0: RAW [[50.709645, 50.52397, 50.534785, 50.57153, 50.575665, 50.45356, 50.56027, 50.522275, 50.52094], [53.25642, 53.1162, 53.20989, 54.440825, 53.31361, 53.176125, 53.09011, 53.169675, 53.08407], [84.47957, 84.4619, 84.536125, 84.504085, 84.403225, 84.3893, 84.416665, 84.408615, 84.5059], [87.665615, 87.610055, 87.766315, 87.648315, 87.597945, 87.565335, 87.61442, 87.50004, 87.707705], [141.175675, 144.139105, 140.6701, 142.468475, 142.641655, 142.33279, 141.271585, 142.79486, 142.700745], [151.51016, 150.06954, 151.10098, 151.11982, 149.44686, 151.40544, 151.868315, 150.72256, 150.48839]]
round 2 N=1088 d0 exit 0: RAW [[53.013035, 53.1308, 53.151385, 53.065325, 52.862375, 53.904695, 53.118435, 52.703525, 52.95866], [56.005765, 55.854395, 55.970585, 55.871925, 55.893395, 55.900945, 55.94592, 55.903095, 56.927145], [86.47051, 86.52632, 86.305755, 86.34393, 86.40734, 86.262325, 86.32702, 86.281595, 86.351455], [89.64099, 89.60216, 89.431125, 89.287875, 89.498645, 89.338165, 89.48035, 89.49333, 89.547385], [142.14446, 141.46856, 140.596335, 139.38623, 140.347795, 140.06214, 139.23775, 141.473245, 142.82094], [145.69088, 142.99096, 146.408695, 145.985575, 145.18854, 143.59047, 146.72459, 146.19555, 144.27214]]
round 2 N=816 d0 exit 0: RAW [[50.661075, 50.42816, 50.35205, 50.355255, 50.39881, 50.368265, 50.378515, 50.3261, 50.30416], [53.82405, 53.36219, 53.488085, 53.496665, 53.50968, 53.476475, 53.466045, 53.412425, 53.20711], [83.462575, 84.61145, 83.5388, 83.39565, 83.41951, 83.56791, 83.40682, 83.47285, 83.48115], [86.51959, 86.44136, 86.48999, 86.534195, 86.467485, 86.464265, 86.47282, 86.396255, 86.262065], [135.80124, 138.107065, 137.801125, 135.62451, 134.49986, 137.43227, 135.7742, 136.13283, 135.49327], [141.61601, 143.438065, 143.203585, 141.16631, 141.51294, 142.81852, 143.713885, 140.23979, 140.421085]]
round 2 N=816 s exit 0: RAW [[50.76651, 50.82542, 50.6897, 50.71739, 50.695655, 50.639545, 50.69601, 50.59874, 50.728055], [52.820735, 52.90439, 52.816215, 52.86734, 52.912035, 53.550585, 52.86071, 52.828135, 52.97716], [84.477475, 84.544835, 84.481965, 84.509965, 84.45268, 84.445275, 84.407435, 85.597895, 84.64448], [88.115975, 87.759615, 87.933305, 88.013585, 87.79515, 87.92302, 88.237555, 88.054595, 88.038185], [132.26834, 133.15548, 132.47072, 133.15999, 133.546465, 132.09375, 131.955485, 133.226535, 132.95822], [137.51803, 136.402535, 136.36963, 137.485145, 136.58284, 136.49391, 136.551095, 137.81708, 137.2627]]
round 2 N=544 s exit 0: RAW [[50.7414, 50.740275, 50.72098, 50.644015, 50.695835, 50.682495, 50.70699, 50.645545, 50.698095], [53.66645, 53.80676, 53.5883, 53.421135, 53.568005, 53.66241, 53.68156, 53.55007, 53.532325], [84.52227, 84.57302, 84.32807, 84.33753, 84.321885, 84.96706, 84.548225, 84.362915, 84.57182], [87.64408, 87.694405, 87.82048, 87.713715, 87.78615, 87.814695, 89.08212, 87.802845, 87.766245], [142.313305, 140.05404, 140.3845, 142.5091, 143.182285, 139.026795, 142.61557, 143.03069, 144.08045], [142.661715, 147.072665, 147.17064, 148.967675, 144.842895, 149.535555, 148.67958, 144.589725, 144.83632]]
round 2 N=544 d0 exit 0: RAW [[50.65304, 50.498125, 50.471955, 50.46803, 50.38342, 50.566845, 50.456485, 50.373045, 50.441385], [53.005395, 53.154355, 53.151115, 52.962405, 53.076915, 53.02575, 52.99677, 53.181805, 53.25889], [83.71824, 83.66647, 83.54452, 83.543845, 83.608875, 83.689775, 83.63632, 83.679835, 83.684585], [86.63996, 87.31465, 86.78603, 86.55152, 86.599215, 86.56104, 86.48089, 86.50164, 86.714845], [132.925205, 135.113715, 131.369755, 131.88076, 132.062625, 132.25356, 132.05641, 132.432915, 132.051975], [148.456185, 146.65375, 145.95642, 145.087035, 147.35431, 148.197055, 142.02337, 145.843685, 148.88213]]
round 2 N=272 d0 exit 0: RAW [[50.350545, 50.207405, 50.281285, 50.17198, 50.23173, 50.285755, 50.283965, 50.283635, 50.359675], [53.7512, 53.423605, 53.5464, 53.60008, 53.4972, 53.44727, 53.604105, 53.546965, 53.622675], [83.45875, 83.454455, 83.319575, 83.59797, 83.504, 83.52952, 83.40318, 83.433395, 83.378845], [86.511455, 86.427275, 86.48559, 86.408865, 86.5703, 87.28772, 86.719255, 86.606335, 86.507505], [143.24565, 143.176925, 141.03375, 143.14048, 143.13807, 142.50866, 143.82695, 144.047675, 144.95279], [150.479915, 151.5842, 151.52781, 150.905435, 151.2394, 151.80289, 152.067785, 151.23659, 150.63112]]
round 2 N=272 s exit 0: RAW [[50.4869, 50.56899, 50.46303, 50.469465, 50.367775, 50.43091, 50.51626, 50.430965, 50.46908], [53.331925, 53.425775, 53.38363, 53.360775, 53.396285, 53.482745, 53.377555, 53.40073, 53.44485], [84.624065, 84.548755, 84.476295, 84.464585, 84.5265, 84.576605, 84.56144, 84.457505, 84.5136], [87.72689, 87.869215, 87.79332, 87.762085, 87.59509, 87.648285, 87.8261, 87.819985, 87.71302], [134.04341, 133.47966, 133.368665, 132.035025, 131.69378, 134.66633, 134.32725, 133.413605, 132.72505], [151.347425, 150.691185, 148.4357, 150.399735, 149.345535, 148.80828, 149.07716, 149.706825, 149.766445]]
round 2 N=0 s exit 0: RAW [[50.581135, 50.62241, 50.541105, 50.64389, 50.531115, 50.671025, 50.455235, 50.597945, 50.553095], [53.27025, 53.30071, 53.33673, 53.31878, 53.32844, 53.24987, 53.22895, 53.410635, 53.163295], [84.502595, 84.60363, 84.494005, 84.475705, 84.442845, 84.507975, 84.41544, 84.4883, 84.43965], [87.79135, 87.752975, 87.78872, 87.749205, 87.679325, 87.60017, 87.66834, 87.7377, 87.79425], [136.84122, 134.061025, 137.35647, 135.75206, 136.113915, 136.16038, 133.97955, 135.27313, 138.11975], [146.084665, 146.177205, 145.7224, 146.146585, 146.856115, 144.947195, 146.20505, 146.83284, 145.182455]]
round 2 N=0 d0 exit 0: RAW [[51.99722, 50.390015, 50.4367, 50.454555, 50.601365, 51.768765, 51.82785, 51.808445, 51.743705], [53.47153, 53.58505, 53.529255, 53.502835, 53.59843, 53.461755, 53.487405, 53.560175, 53.462065], [83.669205, 83.877255, 83.7923, 83.73483, 83.748985, 83.69132, 83.700405, 83.850995, 83.64563], [87.08836, 86.970295, 86.90194, 86.928175, 87.04352, 86.85391, 86.70145, 86.92337, 86.82869], [132.31121, 132.242165, 131.72488, 132.697795, 133.491945, 132.118775, 133.594025, 132.83144, 133.204435], [145.132265, 149.65111, 149.432575, 145.414745, 146.65243, 147.982995, 148.33025, 145.200015, 146.997425]]
round 3 N=0 d0 exit 0: RAW [[50.51766, 50.226, 50.36611, 50.145255, 50.231585, 50.178945, 50.22189, 50.30085, 50.184705], [53.104615, 53.106975, 53.111375, 53.04717, 53.197645, 53.01187, 53.165185, 53.074935, 53.07438], [83.61243, 83.5844, 83.5044, 83.59524, 83.54082, 83.538515, 83.566365, 83.532355, 83.47229], [86.62654, 86.498095, 86.473255, 86.579195, 86.65349, 86.49715, 86.513795, 86.479065, 86.4445], [132.702005, 133.036105, 131.50362, 133.40592, 131.395885, 132.337275, 131.27676, 133.2105, 132.875495], [148.791565, 144.08174, 146.569845, 147.103455, 149.06883, 143.445425, 146.641215, 146.01986, 143.015595]]
round 3 N=0 s exit 0: RAW [[52.296155, 52.136065, 52.094665, 52.0155, 52.01401, 52.12286, 52.051425, 52.07224, 52.090295], [54.046625, 53.683085, 53.75534, 53.767745, 53.780525, 53.833465, 53.8153, 53.94092, 53.79922], [85.04212, 85.175735, 85.002385, 85.064115, 85.000535, 85.016835, 85.0978, 85.034915, 85.361195], [88.35519, 88.2375, 88.22883, 88.537855, 88.163375, 88.101, 88.189, 88.208245, 88.215465], [137.468155, 136.68389, 134.329735, 135.772895, 139.04311, 137.94335, 138.58502, 138.13685, 134.74683], [150.112105, 144.04257, 144.04472, 144.624155, 149.185355, 150.719725, 149.690515, 150.423335, 148.210525]]
round 3 N=544 s exit 0: RAW [[50.55845, 50.408695, 50.297, 50.28336, 51.262855, 50.496375, 50.55961, 50.48806, 50.599615], [53.466195, 53.442005, 53.45593, 53.47722, 53.478665, 53.529665, 53.396445, 53.47839, 53.487125], [84.61742, 84.528585, 84.61753, 84.420125, 84.425775, 84.36929, 84.346845, 84.425245, 84.46875], [87.5774, 87.65033, 87.64547, 87.74322, 87.67239, 87.634475, 87.63974, 87.59693, 87.766745], [144.37148, 141.410395, 143.53183, 140.030315, 143.67244, 144.08619, 142.15517, 142.903295, 143.85195], [147.806465, 144.95437, 143.369995, 147.73409, 148.59859, 145.08467, 146.411845, 149.082345, 148.384025]]
round 3 N=544 d0 exit 0: RAW [[51.10091, 50.47796, 50.39012, 50.59958, 50.47214, 50.52093, 50.533705, 50.594115, 50.54225], [53.19455, 53.232895, 53.29535, 54.4618, 53.499465, 53.30012, 53.10622, 53.073645, 53.050755], [83.63248, 83.73837, 83.638185, 83.728725, 83.691205, 83.634275, 83.626825, 83.70571, 83.629685], [86.770265, 86.69804, 86.629645, 86.72373, 86.72121, 86.61604, 86.60396, 86.51322, 86.655505], [132.19595, 132.731555, 131.61548, 131.626535, 132.03187, 133.03348, 131.499865, 131.61016, 132.54084], [148.21756, 145.745195, 146.623735, 146.949575, 147.66695, 143.880105, 146.77569, 149.1605, 146.38734]]
round 3 N=1088 d0 exit 0: RAW [[50.662955, 50.4598, 50.288025, 50.24149, 50.342765, 50.999115, 50.35508, 50.3205, 50.38734], [53.34045, 53.176815, 53.188215, 53.326695, 53.23612, 53.26733, 53.360385, 53.402315, 53.340115], [83.89257, 83.67077, 84.716255, 83.67056, 83.651075, 83.77132, 83.72428, 83.68393, 83.617425], [86.70731, 86.631035, 86.61899, 86.67949, 86.54802, 86.80956, 86.66955, 86.74073, 86.921815], [140.19694, 140.55077, 135.51663, 137.40612, 139.538545, 138.925235, 135.491555, 138.43764, 140.55805], [143.665215, 140.705755, 143.278365, 144.10596, 142.232945, 142.861605, 143.352995, 143.01682, 141.913065]]
round 3 N=1088 s exit 0: RAW [[51.158635, 51.123895, 51.109125, 51.014775, 50.88867, 50.694305, 51.199215, 50.948175, 51.03231], [53.62485, 53.756, 53.67462, 53.69799, 54.500675, 53.743795, 53.74933, 53.732945, 53.67564], [84.730975, 84.767385, 84.64595, 84.616655, 84.66914, 84.75919, 85.793565, 84.84333, 84.598755], [87.85285, 88.04475, 88.147825, 88.04191, 88.010425, 87.91648, 88.133655, 88.09798, 88.22388], [145.60519, 143.975505, 144.29535, 140.90993, 143.282105, 143.76294, 143.00178, 139.88488, 141.9542], [151.802395, 151.61213, 149.769415, 150.897075, 151.67798, 150.29999, 151.41914, 151.96177, 150.67932]]
round 3 N=1632 s exit 0: RAW [[50.63698, 50.472255, 50.35634, 50.38571, 50.43394, 50.423625, 50.413675, 50.36528, 50.35999], [53.362775, 53.432255, 53.28265, 53.29443, 53.310005, 53.292515, 53.305405, 53.33357, 53.395485], [84.622895, 84.68152, 85.50459, 84.6839, 84.720965, 84.695605, 84.694955, 84.69156, 84.76007], [87.91066, 87.75829, 88.14916, 88.96894, 87.84335, 87.68566, 87.666195, 87.752545, 87.631955], [132.35618, 131.786155, 132.39996, 131.983145, 133.447375, 131.67686, 131.97248, 133.403795, 132.426035], [140.972625, 144.495945, 144.99385, 146.85139, 140.877285, 145.97823, 147.44593, 146.570345, 144.82226]]
round 3 N=1632 d0 exit 0: RAW [[50.92004, 50.482805, 50.653, 50.407685, 50.69734, 50.45993, 50.644205, 50.5905, 50.65284], [53.245585, 53.27003, 53.318365, 53.19463, 53.396175, 53.10639, 53.27909, 53.17418, 53.463245], [83.8093, 83.77411, 83.57697, 83.565475, 83.510665, 83.64903, 83.5761, 83.78081, 84.200275], [86.655285, 86.84986, 86.74997, 86.70875, 86.702465, 86.79895, 86.814785, 86.835725, 88.02211], [139.33054, 141.107735, 141.3595, 139.82555, 139.14904, 138.322895, 137.53105, 140.809245, 139.05554], [150.266865, 150.05814, 148.09501, 148.767675, 149.81554, 149.87276, 147.469225, 150.00528, 150.465905]]
round 3 N=2176 d0 exit 0: RAW [[50.39645, 50.546135, 50.495625, 50.3728, 50.244455, 50.38904, 50.391395, 50.42156, 50.458485], [53.46025, 53.23887, 53.16134, 53.205285, 53.39606, 53.265225, 53.216055, 53.32301, 53.30099], [83.47473, 83.49302, 83.589595, 83.470195, 83.480005, 83.51222, 83.474185, 83.499125, 83.452215], [86.744415, 86.62721, 86.666615, 86.640675, 87.319905, 86.68554, 86.693035, 86.68386, 86.713605], [135.328815, 135.410685, 135.99059, 134.687525, 134.84563, 135.090635, 135.002295, 136.24372, 135.97045], [146.306145, 148.76628, 149.648845, 149.475705, 146.75464, 148.83951, 148.90972, 147.80439, 148.524895]]
round 3 N=2176 s exit 0: RAW [[52.921945, 53.086365, 53.01112, 53.06907, 52.95979, 53.01161, 52.887545, 52.894865, 52.828935], [55.715375, 55.670735, 55.67076, 55.53383, 55.637495, 55.59115, 55.71256, 55.672505, 55.624], [87.423895, 87.41425, 87.44393, 87.39701, 87.276035, 87.293745, 87.388905, 87.36553, 87.459225], [90.607645, 90.51642, 90.447215, 90.492255, 90.628835, 90.51054, 90.587735, 90.383465, 91.127605], [147.29648, 144.2969, 146.048225, 148.64947, 146.888075, 144.85565, 147.715275, 148.82121, 146.165995], [153.625025, 154.809465, 153.0073, 154.292785, 154.948685, 154.17363, 154.874695, 154.073625, 154.725095]]
round 3 N=2720 s exit 0: RAW [[50.841065, 50.969365, 50.71968, 50.76872, 50.87023, 50.802715, 50.78984, 50.830905, 50.80831], [53.675255, 53.85059, 53.863355, 53.74119, 53.760145, 53.864785, 53.82489, 53.76423, 53.89041], [84.565165, 84.509725, 84.55807, 84.57311, 84.73016, 84.775905, 84.634835, 84.499825, 84.527195], [87.73586, 87.608475, 87.73857, 87.516255, 87.553755, 87.632245, 87.68839, 87.55585, 87.66563], [134.27823, 134.113905, 133.308795, 132.216465, 132.669325, 132.46654, 134.9543, 132.962225, 132.666455], [138.913695, 138.0073, 137.406085, 137.01314, 137.07115, 137.030485, 136.91091, 137.106485, 137.73127]]
round 3 N=2720 d0 exit 0: RAW [[50.67534, 50.48525, 50.56023, 50.6488, 50.569555, 50.611205, 50.559465, 50.50661, 50.57506], [53.22302, 53.310415, 53.276105, 53.373525, 53.259395, 53.311045, 53.237465, 53.250365, 53.271715], [83.62954, 83.663035, 83.55124, 83.60811, 83.501535, 83.62789, 83.66602, 83.63882, 83.61559], [86.74194, 86.71634, 86.650955, 86.58084, 86.703325, 86.66221, 86.59942, 86.46311, 86.436885], [142.344795, 142.468545, 136.95337, 138.126245, 140.902845, 140.26112, 138.109185, 138.407425, 142.065265], [144.486655, 144.966375, 145.66967, 143.571625, 142.558525, 142.815195, 145.275585, 145.2881, 141.75149]]
round 3 N=3264 d0 exit 0: RAW [[50.523395, 50.578955, 50.322625, 50.34708, 50.305795, 50.468425, 50.523655, 50.39952, 50.35309], [53.21184, 53.23254, 53.27618, 53.351955, 53.207275, 53.1352, 53.2486, 53.12644, 53.185285], [83.82881, 84.462575, 84.377635, 84.35327, 84.4253, 83.771935, 83.66169, 83.62564, 83.71343], [86.72797, 87.445975, 87.421955, 87.501695, 87.32981, 86.807925, 86.696345, 86.89051, 86.646455], [133.31365, 131.44805, 131.89491, 130.99431, 133.381605, 134.72386, 133.61394, 131.18052, 131.465425], [146.42229, 142.9808, 145.159035, 146.207055, 145.35963, 142.17944, 141.95338, 145.277825, 145.175715]]
round 3 N=3264 s exit 0: RAW [[50.655915, 50.6527, 50.58413, 50.506815, 50.485735, 50.50147, 50.550175, 50.50223, 50.5969], [53.09303, 53.22471, 53.219355, 53.15157, 53.20961, 53.24132, 53.0686, 53.13178, 53.177145], [84.515745, 84.50519, 84.442395, 84.412725, 84.427805, 84.4668, 84.59715, 84.4441, 84.56884], [87.7449, 87.552155, 87.63698, 87.67857, 87.629775, 87.605215, 87.68409, 87.674235, 87.560715], [138.72112, 139.31253, 138.62971, 138.542895, 137.97881, 140.96016, 139.926035, 137.2885, 137.442445], [151.04383, 151.30816, 149.113325, 149.900115, 151.00217, 150.09576, 150.97765, 150.12317, 150.40478]]
round 3 N=3808 s exit 0: RAW [[50.537545, 50.53316, 50.353005, 50.338555, 50.379085, 51.519325, 50.477555, 50.38589, 50.441695], [53.49024, 53.37211, 53.36377, 53.437105, 53.557315, 53.34585, 53.269825, 53.33761, 53.40719], [84.46867, 84.461665, 84.436945, 84.58606, 84.44387, 84.36685, 84.403675, 84.368355, 84.39714], [87.65114, 87.78302, 87.609545, 87.67544, 87.684435, 87.703325, 87.63625, 87.80893, 87.711425], [135.55607, 133.743935, 134.23108, 133.262475, 133.32587, 132.902365, 133.198755, 132.896015, 132.427405], [147.69693, 145.435255, 145.26244, 148.392815, 148.66815, 147.04566, 146.396665, 148.34911, 148.083545]]
round 3 N=3808 d0 exit 0: RAW [[50.54966, 50.46528, 50.45558, 50.42015, 50.46507, 50.433905, 50.4167, 50.52601, 50.4427], [53.270035, 53.35518, 53.41194, 53.32731, 53.39953, 54.559475, 53.656365, 53.418135, 53.41264], [83.99871, 83.94629, 84.262045, 84.39254, 83.843385, 83.82024, 83.546465, 83.77994, 83.670865], [87.32861, 87.047105, 86.991255, 86.82303, 86.86349, 86.924895, 87.413715, 86.971605, 86.8051], [138.323805, 135.97502, 138.15903, 134.416555, 135.98422, 136.36017, 135.634305, 133.0371, 136.405345], [149.807395, 150.27159, 146.45368, 147.80333, 150.110055, 148.545365, 147.16799, 148.809975, 149.888045]]
round 3 N=272 d0 exit 0: RAW [[50.70854, 50.43091, 50.37308, 50.51146, 50.455965, 50.384125, 50.279675, 50.91022, 50.43336], [53.530145, 54.01767, 54.221215, 54.29515, 54.02851, 53.42434, 53.60851, 53.44639, 53.468345], [83.69102, 83.69385, 84.80185, 84.033795, 83.697145, 83.59896, 83.690425, 83.621165, 83.69525], [86.555985, 86.543205, 86.490045, 86.48518, 86.51807, 86.530165, 86.746765, 86.72855, 86.573025], [142.667685, 141.578665, 142.941155, 143.390805, 141.83263, 142.88818, 142.683255, 143.137945, 142.67608], [149.72129, 150.19854, 151.194945, 149.634965, 150.722775, 150.67053, 152.034125, 150.216505, 151.24734]]
round 3 N=272 s exit 0: RAW [[50.991815, 50.814765, 50.750795, 50.800955, 50.64787, 50.54526, 50.578435, 50.63695, 50.56219], [53.46923, 53.530915, 53.45126, 53.572105, 54.53568, 53.7429, 53.60986, 53.70831, 53.667615], [84.59973, 84.613415, 84.473075, 84.68561, 84.49249, 84.52335, 86.058725, 89.324205, 84.59773], [87.875095, 87.79268, 87.699035, 87.78737, 87.744405, 87.56335, 87.622935, 87.785165, 87.570065], [132.585285, 133.340815, 131.710515, 132.948555, 133.25182, 133.617205, 131.46728, 132.999205, 132.0257], [151.393685, 149.514795, 149.467245, 150.013435, 149.4216, 148.47687, 150.24105, 150.44058, 148.49821]]
round 3 N=816 s exit 0: RAW [[52.67417, 50.675935, 51.963115, 50.61948, 51.93204, 51.253325, 52.51376, 51.21779, 52.535525], [54.076875, 53.69697, 54.64665, 53.407845, 54.77346, 52.87673, 54.544935, 52.722065, 54.110565], [85.03982, 84.51533, 84.929725, 84.42917, 84.30936, 84.94793, 85.00269, 85.01762, 84.94737], [88.51021, 88.05996, 89.39278, 88.294775, 88.15346, 88.53451, 88.383195, 88.42687, 88.498425], [132.536455, 132.5228, 132.779745, 132.51233, 132.40208, 132.146365, 133.192295, 132.4696, 132.35597], [139.31819, 136.722695, 139.30255, 136.94262, 137.22379, 138.44996, 138.93197, 137.866175, 137.492145]]
round 3 N=816 d0 exit 0: RAW [[50.461075, 50.587965, 50.39047, 50.32781, 50.33308, 50.390015, 50.29802, 50.416985, 50.59346], [53.39026, 53.507845, 53.476455, 53.514435, 53.480195, 53.53188, 53.47227, 53.51607, 53.524145], [83.68568, 83.780795, 83.68263, 83.67846, 83.61853, 83.790375, 83.72731, 83.697015, 84.85445], [86.76898, 86.890575, 86.80101, 86.78119, 86.89712, 86.70776, 86.716855, 87.891665, 86.994945], [136.389485, 138.94086, 138.30949, 137.18371, 138.08329, 139.6006, 138.2991, 136.256845, 137.95636], [142.409675, 143.02001, 141.36358, 141.51142, 144.516465, 141.28005, 143.395795, 142.02294, 144.037935]]
round 3 N=1360 d0 exit 0: RAW [[50.42256, 50.402345, 50.400455, 50.39743, 50.293045, 50.465045, 50.43375, 50.473215, 50.410015], [53.46553, 53.47349, 53.417645, 53.48602, 53.49606, 53.499945, 53.56605, 53.61385, 53.471425], [85.184875, 83.81812, 85.13318, 83.74338, 85.069365, 83.66837, 85.08974, 83.65307, 85.019145], [87.986515, 86.646385, 87.961245, 86.40483, 88.527885, 86.461835, 87.80495, 86.593155, 87.93801], [135.790735, 134.69967, 135.82504, 136.64585, 138.05854, 137.97811, 137.250755, 136.358355, 136.542115], [149.90711, 150.023155, 150.132395, 149.891055, 150.385235, 150.33935, 150.03385, 150.051365, 149.804425]]
round 3 N=1360 s exit 0: RAW [[50.387615, 50.456725, 50.404895, 50.525385, 50.472485, 50.377235, 50.478595, 50.478285, 50.46384], [53.36366, 53.388435, 53.416655, 53.4275, 53.43217, 53.46009, 53.4166, 53.42135, 53.3428], [85.125, 84.88235, 85.07237, 84.96769, 84.901945, 84.93537, 84.845615, 84.89175, 84.957785], [88.12076, 88.09766, 88.058785, 88.10401, 88.133485, 88.140285, 88.13955, 88.10327, 88.033615], [140.866585, 140.070645, 138.898865, 140.086355, 141.051615, 140.599495, 139.50002, 140.057405, 140.76758], [146.695445, 148.364305, 149.00451, 148.86, 145.752925, 147.84535, 148.673795, 147.97155, 148.08881]]
round 3 N=1904 s exit 0: RAW [[50.72445, 50.63912, 50.76922, 50.617455, 50.538505, 50.6458, 50.595875, 50.64051, 50.608425], [52.804355, 53.051085, 53.007395, 53.073125, 52.81832, 53.04098, 52.894225, 52.98255, 53.021675], [84.588, 84.60621, 84.5223, 84.573595, 84.38609, 84.479115, 84.39115, 84.460745, 84.35477], [87.944095, 88.039835, 87.80958, 87.976465, 87.97084, 87.92625, 88.189615, 88.07798, 88.23422], [132.43379, 133.9213, 131.942455, 133.33741, 132.94379, 132.6912, 132.713885, 133.416615, 132.46837], [137.80382, 137.02387, 137.413225, 137.96439, 139.91978, 138.111135, 137.389795, 138.212945, 138.293145]]
round 3 N=1904 d0 exit 0: RAW [[51.39986, 51.204455, 51.31458, 55.9377, 51.25433, 51.18778, 51.200655, 51.10876, 51.24571], [54.65502, 54.647795, 54.530185, 54.441505, 54.552295, 54.52941, 54.462765, 54.613465, 54.582355], [83.70572, 83.699545, 83.66964, 83.522765, 83.60621, 83.665465, 83.599455, 83.59869, 83.581155], [86.585985, 86.593225, 86.647355, 86.51224, 86.52885, 86.585355, 86.61404, 86.46686, 86.59831], [137.28519, 136.429095, 136.494685, 133.614095, 135.027135, 136.865335, 137.66298, 134.21743, 133.990385], [146.37276, 145.53265, 144.8692, 146.24814, 145.76285, 147.1441, 142.87983, 145.595435, 146.44349]]
round 3 N=2448 d0 exit 0: RAW [[50.52073, 50.427465, 50.478945, 50.40104, 50.42386, 50.501625, 50.45869, 50.444725, 50.33458], [53.42618, 53.53928, 53.568755, 53.45921, 53.48451, 53.39422, 53.39936, 53.34013, 53.53084], [83.490095, 83.599095, 83.43927, 83.47747, 83.40545, 83.41923, 83.463205, 83.5033, 83.431475], [86.364105, 86.42209, 86.518265, 86.478935, 86.388795, 86.42936, 86.563415, 86.438065, 86.442685], [145.16794, 143.37965, 143.711575, 144.768025, 144.275005, 142.52474, 141.95227, 145.34159, 143.95497], [151.764435, 152.54557, 152.50723, 151.990755, 151.452, 151.969665, 152.717785, 150.600305, 152.977675]]
round 3 N=2448 s exit 0: RAW [[50.82979, 50.822015, 50.80626, 50.894345, 50.87113, 50.891855, 50.80699, 50.716065, 50.813895], [53.770785, 53.68306, 53.728355, 53.671805, 53.67615, 53.707105, 53.7028, 53.599495, 53.66616], [85.41805, 84.785055, 85.16352, 84.542985, 85.117485, 84.501505, 85.22072, 84.460745, 85.11393], [88.311475, 87.79894, 88.345025, 87.8618, 88.333775, 87.742145, 88.29393, 87.593895, 88.3023], [141.8861, 138.967585, 140.81104, 141.531465, 139.73153, 139.61434, 140.88165, 141.68511, 140.025015], [147.288025, 145.19432, 145.652415, 142.54905, 145.526255, 145.612815, 147.035525, 145.05488, 145.58447]]
round 3 N=2992 s exit 0: RAW [[51.48531, 50.72089, 51.705955, 50.84305, 50.61562, 51.247775, 51.18272, 51.27419, 51.2855], [53.11933, 52.95156, 52.90151, 53.03136, 53.27389, 52.934635, 52.990155, 53.200875, 53.12655], [84.786055, 84.89328, 84.635135, 84.953965, 84.82266, 84.9048, 84.90513, 84.71976, 84.67722], [87.99552, 88.42199, 88.51399, 88.53202, 88.31645, 88.13324, 88.287945, 88.11511, 88.544745], [135.99037, 135.825955, 136.36896, 136.109505, 136.974975, 137.14434, 135.41826, 135.047475, 135.04621], [142.24814, 141.3628, 141.15346, 141.99688, 142.938505, 141.77952, 143.01436, 142.42017, 142.11832]]
round 3 N=2992 d0 exit 0: RAW [[50.682095, 50.402365, 50.134875, 50.22209, 50.21776, 50.28345, 50.236125, 50.20358, 51.412965], [53.77227, 53.386055, 53.332525, 53.49635, 53.550815, 53.593665, 53.5151, 53.56156, 53.51491], [83.65507, 83.737855, 83.63122, 83.596495, 83.54951, 83.65087, 83.674085, 83.655525, 83.610995], [86.66275, 86.598945, 86.62786, 86.57885, 86.66364, 86.653445, 86.69214, 86.549775, 86.60912], [132.65087, 131.760945, 131.546575, 133.743135, 131.46161, 131.556175, 131.09507, 131.459865, 132.00794], [144.19517, 144.02824, 145.810035, 144.84902, 142.297535, 143.89108, 144.8147, 143.827435, 144.3903]]
round 3 N=3536 d0 exit 0: RAW [[51.175455, 50.413035, 50.484895, 50.35675, 50.35062, 50.418325, 50.39287, 50.43285, 50.44669], [53.097715, 53.176985, 53.21153, 53.19459, 53.3262, 53.232325, 54.32424, 53.36706, 53.169475], [83.54652, 83.65855, 83.51164, 83.532795, 83.501045, 83.456225, 83.59451, 83.534015, 83.388045], [86.46491, 86.336935, 86.365685, 86.29347, 86.31762, 86.20269, 86.346215, 86.31841, 86.438195], [134.717715, 135.650185, 133.80563, 132.868245, 134.25151, 133.30065, 136.33844, 133.665645, 135.01835], [149.5774, 150.39619, 150.88918, 149.716, 150.654305, 150.126555, 149.944065, 148.24377, 150.235195]]
round 3 N=3536 s exit 0: RAW [[50.58587, 50.455565, 50.4189, 50.425805, 50.355825, 50.481525, 50.513, 50.422645, 50.42659], [53.33877, 53.443455, 53.942375, 53.361415, 53.35363, 53.37625, 53.226985, 53.251785, 53.177955], [84.66589, 84.63849, 84.550275, 84.564795, 85.987105, 84.62214, 84.564095, 84.59747, 84.853495], [87.816465, 87.676335, 87.724825, 87.62303, 87.616735, 87.828925, 87.685335, 88.02424, 87.61834], [137.116475, 138.24751, 135.51415, 137.561155, 138.951515, 138.713895, 136.09059, 139.00356, 138.899535], [146.657255, 146.46142, 148.69666, 146.51487, 147.191995, 148.638215, 148.559965, 148.298585, 146.84628]]
round 3 N=4080 s exit 0: RAW [[50.806835, 50.833795, 50.735665, 50.670055, 50.705235, 50.63644, 50.663405, 50.69828, 50.725585], [53.038635, 52.9986, 53.05047, 52.79252, 52.832285, 52.788745, 52.857785, 52.867115, 52.836285], [92.759275, 93.34679, 92.496805, 92.2728, 92.27813, 92.24289, 92.277865, 92.532155, 92.522675], [96.975395, 95.815345, 95.70582, 95.794215, 95.61772, 95.73361, 95.88551, 95.60812, 95.62335], [132.22559, 133.29127, 132.52289, 132.72848, 133.27637, 133.253955, 134.15841, 133.03715, 132.54263], [136.89218, 136.915375, 136.398495, 136.67933, 139.208305, 137.455495, 136.83918, 137.00256, 137.20287]]
round 3 N=4080 d0 exit 0: RAW [[50.47376, 50.54126, 50.408785, 50.35019, 50.326955, 50.63455, 50.4852, 50.488345, 50.3983], [53.483135, 53.556835, 53.438385, 53.597595, 53.40567, 53.44836, 53.3803, 53.335305, 53.296675], [83.56563, 83.528335, 83.424895, 83.430025, 83.68995, 84.210325, 83.53078, 83.51042, 83.56771], [86.53125, 86.719865, 86.59938, 86.819915, 87.715045, 86.83933, 86.59841, 86.51951, 86.51921], [132.611525, 132.20397, 131.840485, 131.657025, 131.881695, 131.381115, 131.09668, 131.822725, 131.864355], [144.2309, 142.12795, 144.01179, 144.196305, 141.92665, 141.971275, 143.40276, 141.45797, 141.113545]]
end 2026-11-30T10:11:23+08:00 load 1.15 1.50 2.44
exit 0
```

### One complete process output (test 2, round 1, N=0, s)

```text
INTJ_FILE /tmp/intj-bis/s/intj/__init__.py
mode=last-key; host-only; 200000 calls × 9 batches; median ns/call
count     pattern    ns/call
    4      repeat       50.7
    4   alternate       53.4
   16      repeat       84.5
   16   alternate       87.7
   32      repeat      135.1
   32   alternate      147.4
RAW [[50.83657, 50.709115, 50.61166, 50.71369, 50.644265, 50.66514, 50.655425, 50.66219, 50.5878], [53.443615, 53.426555, 53.453135, 53.376485, 53.37993, 53.295225, 53.386255, 53.522605, 53.46011], [84.48943, 84.64474, 84.63088, 84.461365, 84.442615, 84.504865, 84.467255, 84.475365, 84.42286], [87.72223, 87.649905, 87.659255, 87.610965, 87.786605, 87.68337, 87.77149, 87.80506, 87.902815], [133.159745, 134.689635, 134.39894, 137.454545, 135.09497, 135.326895, 135.474785, 136.31566, 135.05111], [149.484925, 145.831015, 147.434735, 147.53402, 147.513085, 146.933155, 144.70495, 148.324275, 146.948595]]
intj /tmp/intj-bis/s/intj/__init__.py
mapped 0affcc9fdb18b15f /tmp/intj-lay2/home-s-0/.triton/intj/13ed35a3aa3fb01f7fb1bf41d8588c7e5ed58d01c2f0ebb558ec11366a849082/args_4/noop.cpython-312-x86_64-linux-gnu.so
mapped 9330d3d21c99fa8e /tmp/intj-lay2/home-s-0/.triton/intj/6718559402806c50cb30691b7f5090076e9dcb792d22c13e8216a14b0a1ed2c5/args_32/noop.cpython-312-x86_64-linux-gnu.so
mapped cf9dbeec45c8350a /tmp/intj-lay2/home-s-0/.triton/intj/89ed3fa9f8f505679fd02bf6992297de738538e8dfd4925a8ff3e018b4642636/args_16/noop.cpython-312-x86_64-linux-gnu.so
```

### Counters (`r13-counters-d0-s.txt`)

```text
gpu-lock: GPU 6
== round 1 d0
          branches    332.00   instr  1927.0 cycles  358.1
          br_taken     65.00   instr  1927.0 cycles  357.5
           br_misp      0.00   instr  1927.0 cycles  357.3
  ld_store_fwd_blk      0.00   instr  1927.0 cycles  357.4
       ld_4k_alias      0.00   instr  1927.0 cycles  357.7
       split_loads      0.00   instr  1927.0 cycles  358.2
      split_stores     -0.00   instr  1927.0 cycles  357.8
         all_loads    391.00   instr  1927.0 cycles  356.2
        all_stores    146.00   instr  1927.0 cycles  356.0
          l1d_repl      0.00   instr  1927.0 cycles  357.9
      idq_dsb_uops   1606.56   instr  1927.0 cycles  357.0
     idq_mite_uops     72.98   instr  1927.0 cycles  357.0
       idq_ms_uops      0.02   instr  1927.0 cycles  355.8
          lsd_uops      0.00   instr  1927.0 cycles  356.6
  dsb2mite_pen_cyc      0.24   instr  1927.0 cycles  355.2
 icache_data_stall      0.00   instr  1927.0 cycles  358.5
       uops_issued   1739.01   instr  1927.0 cycles  357.5
       resteer_cyc      0.01   instr  1927.0 cycles  356.4
   bound_on_stores      0.00   instr  1927.0 cycles  357.3
        rs_sb_full      0.00   instr  1927.0 cycles  356.8
      mc_mem_order      0.00   instr  1927.0 cycles  357.6
    stall_l1d_miss      0.00   instr  1927.0 cycles  359.6
== round 1 s
          branches    332.00   instr  1927.0 cycles  363.6
          br_taken     65.00   instr  1927.0 cycles  365.3
           br_misp      0.00   instr  1927.0 cycles  366.6
  ld_store_fwd_blk      0.00   instr  1927.0 cycles  364.2
       ld_4k_alias     -0.00   instr  1927.0 cycles  364.2
       split_loads      0.00   instr  1927.0 cycles  364.7
      split_stores     -0.00   instr  1927.0 cycles  365.9
         all_loads    391.00   instr  1927.0 cycles  363.6
        all_stores    146.00   instr  1927.0 cycles  364.7
          l1d_repl      0.00   instr  1927.0 cycles  365.7
      idq_dsb_uops   1510.01   instr  1927.0 cycles  363.8
     idq_mite_uops    224.27   instr  1927.0 cycles  365.2
       idq_ms_uops      0.02   instr  1927.0 cycles  364.8
          lsd_uops      0.00   instr  1927.0 cycles  363.3
  dsb2mite_pen_cyc      1.66   instr  1927.0 cycles  366.1
 icache_data_stall      0.01   instr  1927.0 cycles  364.4
       uops_issued   1738.61   instr  1927.0 cycles  364.1
       resteer_cyc      0.00   instr  1927.0 cycles  362.9
   bound_on_stores      0.00   instr  1927.0 cycles  363.6
        rs_sb_full      0.00   instr  1927.0 cycles  361.6
      mc_mem_order      0.00   instr  1927.0 cycles  364.4
    stall_l1d_miss      0.00   instr  1927.0 cycles  365.7
== round 2 d0
          branches    332.00   instr  1927.0 cycles  356.3
          br_taken     65.00   instr  1927.0 cycles  356.3
           br_misp      0.00   instr  1927.0 cycles  356.3
  ld_store_fwd_blk      0.00   instr  1927.0 cycles  356.7
       ld_4k_alias     -0.00   instr  1927.0 cycles  357.9
       split_loads      0.00   instr  1927.0 cycles  355.5
      split_stores     -0.00   instr  1927.0 cycles  356.3
         all_loads    391.00   instr  1927.0 cycles  355.0
        all_stores    146.00   instr  1927.0 cycles  357.3
          l1d_repl      0.00   instr  1927.0 cycles  357.1
      idq_dsb_uops   1624.52   instr  1927.0 cycles  355.6
     idq_mite_uops     54.44   instr  1927.0 cycles  355.5
       idq_ms_uops      0.02   instr  1927.0 cycles  357.7
          lsd_uops      0.00   instr  1927.0 cycles  356.2
  dsb2mite_pen_cyc      0.82   instr  1927.0 cycles  357.3
 icache_data_stall      0.01   instr  1927.0 cycles  359.0
       uops_issued   1738.61   instr  1927.0 cycles  354.1
       resteer_cyc      0.00   instr  1927.0 cycles  356.6
   bound_on_stores      0.00   instr  1927.0 cycles  357.7
        rs_sb_full      0.00   instr  1927.0 cycles  356.4
      mc_mem_order      0.00   instr  1927.0 cycles  354.7
    stall_l1d_miss      0.00   instr  1927.0 cycles  356.3
== round 2 s
          branches    332.00   instr  1927.0 cycles  364.3
          br_taken     65.00   instr  1927.0 cycles  363.0
           br_misp      0.00   instr  1927.0 cycles  363.5
  ld_store_fwd_blk      0.00   instr  1927.0 cycles  365.1
       ld_4k_alias     -0.75   instr  1927.0 cycles  365.4
       split_loads      0.00   instr  1927.0 cycles  365.2
      split_stores     -0.00   instr  1927.0 cycles  364.5
         all_loads    391.00   instr  1927.0 cycles  366.3
        all_stores    146.00   instr  1927.0 cycles  362.5
          l1d_repl      0.00   instr  1927.0 cycles  365.7
      idq_dsb_uops   1407.74   instr  1927.0 cycles  367.9
     idq_mite_uops    106.60   instr  1927.0 cycles  361.2
       idq_ms_uops      0.01   instr  1927.0 cycles  362.6
          lsd_uops      0.00   instr  1927.0 cycles  391.2
  dsb2mite_pen_cyc      1.61   instr  1927.0 cycles  365.4
 icache_data_stall      0.01   instr  1927.0 cycles  365.7
       uops_issued   1738.60   instr  1927.0 cycles  365.0
       resteer_cyc      0.01   instr  1927.0 cycles  365.4
   bound_on_stores      0.00   instr  1927.0 cycles  364.2
        rs_sb_full      0.00   instr  1927.0 cycles  361.9
      mc_mem_order      0.00   instr  1927.0 cycles  363.9
    stall_l1d_miss      0.00   instr  1927.0 cycles  364.1
```

### Front-end counters (`r13-counters-fe.txt`)

```text
gpu-lock: GPU 1
== round 1 d0 pad 0
      idq_dsb_uops   1593.70   instr  1927.0 cycles  357.0
     idq_mite_uops     72.05   instr  1927.0 cycles  357.2
  dsb2mite_pen_cyc      1.46   instr  1927.0 cycles  359.0
== round 1 s pad 0
      idq_dsb_uops   1466.07   instr  1927.0 cycles  360.3
     idq_mite_uops    158.57   instr  1927.0 cycles  357.8
  dsb2mite_pen_cyc      1.57   instr  1927.0 cycles  360.6
== round 1 d0 pad 16
      idq_dsb_uops   1497.39   instr  1927.0 cycles  365.1
     idq_mite_uops    192.13   instr  1927.0 cycles  361.4
  dsb2mite_pen_cyc      5.01   instr  1927.0 cycles  365.2
== round 1 s pad 16
      idq_dsb_uops   1364.10   instr  1927.0 cycles  368.0
     idq_mite_uops    323.11   instr  1927.0 cycles  367.2
  dsb2mite_pen_cyc      7.89   instr  1927.0 cycles  368.9
== round 1 d0 pad 32
      idq_dsb_uops   1609.50   instr  1927.0 cycles  363.8
     idq_mite_uops    142.28   instr  1927.0 cycles  365.9
  dsb2mite_pen_cyc      0.81   instr  1927.0 cycles  362.7
== round 1 s pad 32
      idq_dsb_uops   1516.17   instr  1927.0 cycles  360.4
     idq_mite_uops    188.37   instr  1927.0 cycles  362.4
  dsb2mite_pen_cyc      4.43   instr  1927.0 cycles  359.3
== round 1 d0 pad 48
      idq_dsb_uops   1641.95   instr  1927.0 cycles  355.9
     idq_mite_uops     42.82   instr  1927.0 cycles  356.0
  dsb2mite_pen_cyc      0.38   instr  1927.0 cycles  356.3
== round 1 s pad 48
      idq_dsb_uops   1468.46   instr  1927.0 cycles  358.2
     idq_mite_uops    133.77   instr  1927.0 cycles  355.6
  dsb2mite_pen_cyc      4.59   instr  1927.0 cycles  358.9
== round 1 d0 pad 64
      idq_dsb_uops   1581.26   instr  1927.0 cycles  361.1
     idq_mite_uops     51.23   instr  1927.0 cycles  358.9
  dsb2mite_pen_cyc      1.05   instr  1927.0 cycles  361.0
== round 1 s pad 64
      idq_dsb_uops   1359.10   instr  1927.0 cycles  369.3
     idq_mite_uops    303.31   instr  1927.0 cycles  371.2
  dsb2mite_pen_cyc     10.96   instr  1927.0 cycles  369.8
== round 1 d0 pad 80
      idq_dsb_uops   1363.97   instr  1927.0 cycles  368.9
     idq_mite_uops    307.03   instr  1927.0 cycles  368.2
  dsb2mite_pen_cyc      5.11   instr  1927.0 cycles  368.9
== round 1 s pad 80
      idq_dsb_uops   1093.81   instr  1927.0 cycles  380.2
     idq_mite_uops    535.58   instr  1927.0 cycles  377.5
  dsb2mite_pen_cyc     12.80   instr  1927.0 cycles  382.2
== round 1 d0 pad 96
      idq_dsb_uops   1489.26   instr  1927.0 cycles  361.2
     idq_mite_uops    142.07   instr  1927.0 cycles  359.4
  dsb2mite_pen_cyc      2.23   instr  1927.0 cycles  358.7
== round 1 s pad 96
      idq_dsb_uops   1201.31   instr  1927.0 cycles  371.6
     idq_mite_uops    468.02   instr  1927.0 cycles  371.9
  dsb2mite_pen_cyc     11.52   instr  1927.0 cycles  371.6
== round 1 d0 pad 112
      idq_dsb_uops   1630.39   instr  1927.0 cycles  355.3
     idq_mite_uops     49.02   instr  1927.0 cycles  355.7
  dsb2mite_pen_cyc      0.69   instr  1927.0 cycles  355.6
== round 1 s pad 112
      idq_dsb_uops   1170.62   instr  1927.0 cycles  372.6
     idq_mite_uops    490.65   instr  1927.0 cycles  371.2
  dsb2mite_pen_cyc      8.68   instr  1927.0 cycles  372.2
== round 1 t1
      idq_dsb_uops   1573.66   instr  1927.0 cycles  357.1
     idq_mite_uops    103.49   instr  1927.0 cycles  357.3
  dsb2mite_pen_cyc      0.88   instr  1927.0 cycles  357.6
== round 1 t2
      idq_dsb_uops   1105.65   instr  1927.0 cycles  380.5
     idq_mite_uops    555.17   instr  1927.0 cycles  380.1
  dsb2mite_pen_cyc      4.82   instr  1927.0 cycles  382.3
== round 2 d0 pad 0
      idq_dsb_uops   1573.29   instr  1927.0 cycles  357.8
     idq_mite_uops    107.94   instr  1927.0 cycles  357.3
  dsb2mite_pen_cyc      0.64   instr  1927.0 cycles  356.3
== round 2 s pad 0
      idq_dsb_uops   1491.90   instr  1927.0 cycles  363.3
     idq_mite_uops    199.40   instr  1927.0 cycles  364.0
  dsb2mite_pen_cyc      1.78   instr  1927.0 cycles  364.9
== round 2 d0 pad 16
      idq_dsb_uops   1427.77   instr  1927.0 cycles  364.5
     idq_mite_uops    240.33   instr  1927.0 cycles  364.5
  dsb2mite_pen_cyc      6.60   instr  1927.0 cycles  369.6
== round 2 s pad 16
      idq_dsb_uops   1372.17   instr  1927.0 cycles  365.8
     idq_mite_uops    257.70   instr  1927.0 cycles  364.1
  dsb2mite_pen_cyc      5.44   instr  1927.0 cycles  361.7
== round 2 d0 pad 32
      idq_dsb_uops   1590.13   instr  1927.0 cycles  356.7
     idq_mite_uops    144.11   instr  1927.0 cycles  359.2
  dsb2mite_pen_cyc      1.00   instr  1927.0 cycles  356.1
== round 2 s pad 32
      idq_dsb_uops   1490.06   instr  1927.0 cycles  360.9
     idq_mite_uops    158.60   instr  1927.0 cycles  360.3
  dsb2mite_pen_cyc      4.48   instr  1927.0 cycles  359.4
== round 2 d0 pad 48
      idq_dsb_uops   1655.94   instr  1927.0 cycles  354.6
     idq_mite_uops     32.58   instr  1927.0 cycles  355.8
  dsb2mite_pen_cyc      0.47   instr  1927.0 cycles  355.7
== round 2 s pad 48
      idq_dsb_uops   1364.75   instr  1927.0 cycles  365.1
     idq_mite_uops    266.38   instr  1927.0 cycles  363.1
  dsb2mite_pen_cyc      5.96   instr  1927.0 cycles  365.6
== round 2 d0 pad 64
      idq_dsb_uops   1615.51   instr  1927.0 cycles  355.4
     idq_mite_uops     73.59   instr  1927.0 cycles  356.5
  dsb2mite_pen_cyc      1.07   instr  1927.0 cycles  357.8
== round 2 s pad 64
      idq_dsb_uops   1370.99   instr  1927.0 cycles  368.6
     idq_mite_uops    369.16   instr  1927.0 cycles  371.8
  dsb2mite_pen_cyc     11.50   instr  1927.0 cycles  370.2
== round 2 d0 pad 80
      idq_dsb_uops   1250.31   instr  1927.0 cycles  373.5
     idq_mite_uops    319.35   instr  1927.0 cycles  369.0
  dsb2mite_pen_cyc      6.14   instr  1927.0 cycles  371.3
== round 2 s pad 80
      idq_dsb_uops   1182.77   instr  1927.0 cycles  376.1
     idq_mite_uops    547.65   instr  1927.0 cycles  378.6
  dsb2mite_pen_cyc     12.73   instr  1927.0 cycles  379.8
== round 2 d0 pad 96
      idq_dsb_uops   1621.23   instr  1927.0 cycles  355.4
     idq_mite_uops    111.33   instr  1927.0 cycles  358.2
  dsb2mite_pen_cyc      1.57   instr  1927.0 cycles  357.5
== round 2 s pad 96
      idq_dsb_uops   1238.47   instr  1927.0 cycles  371.5
     idq_mite_uops    452.34   instr  1927.0 cycles  372.2
  dsb2mite_pen_cyc     11.29   instr  1927.0 cycles  372.1
== round 2 d0 pad 112
      idq_dsb_uops   1637.86   instr  1927.0 cycles  355.7
     idq_mite_uops     33.41   instr  1927.0 cycles  355.3
  dsb2mite_pen_cyc      0.36   instr  1927.0 cycles  355.3
== round 2 s pad 112
      idq_dsb_uops   1203.95   instr  1927.0 cycles  372.3
     idq_mite_uops    482.66   instr  1927.0 cycles  372.3
  dsb2mite_pen_cyc      9.13   instr  1927.0 cycles  373.9
== round 2 t1
      idq_dsb_uops   1664.02   instr  1927.0 cycles  355.0
     idq_mite_uops     87.80   instr  1927.0 cycles  357.4
  dsb2mite_pen_cyc      0.73   instr  1927.0 cycles  356.6
== round 2 t2
      idq_dsb_uops   1067.87   instr  1927.0 cycles  382.9
     idq_mite_uops    545.64   instr  1927.0 cycles  379.9
  dsb2mite_pen_cyc      4.21   instr  1927.0 cycles  378.3
```

### Sampling (`r13-mite-sample.txt`)

```text
gpu-lock: GPU 3
== d0 pad 0
samples 1421 lost 0 period 3000017 -> MITE uops/call ~ 71
  file  95.4% noop.cpython-312-x86_64-linux-gnu.so
  file   4.6% python3.12
  sym   95.4% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
== d0 pad 80
samples 5852 lost 0 period 3000017 -> MITE uops/call ~ 293
  file  90.2% noop.cpython-312-x86_64-linux-gnu.so
  file   9.8% python3.12
  file   0.0% _intj_launcher_base.cpython-312-x86_64-linux-gnu.so
  sym   90.0% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
  sym    0.2% _ZL16intj_bound_entryP7_objectPKS0_l
== s pad 0
samples 2253 lost 0 period 3000017 -> MITE uops/call ~ 113
  file  98.8% noop.cpython-312-x86_64-linux-gnu.so
  file   1.2% python3.12
  sym   98.8% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
  sym    0.0% _ZL16intj_bound_entryP7_objectPKS0_l
== s pad 80
samples 7848 lost 0 period 3000017 -> MITE uops/call ~ 392
  file  88.9% noop.cpython-312-x86_64-linux-gnu.so
  file  11.0% python3.12
  file   0.1% _intj_launcher_base.cpython-312-x86_64-linux-gnu.so
  sym   88.6% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
  sym    0.3% _ZL16intj_bound_entryP7_objectPKS0_l
== t1
samples 1284 lost 0 period 3000017 -> MITE uops/call ~ 64
  file  95.5% noop.cpython-312-x86_64-linux-gnu.so
  file   4.4% python3.12
  file   0.1% _intj_launcher_base.cpython-312-x86_64-linux-gnu.so
  sym   95.3% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
  sym    0.2% _ZL16intj_bound_entryP7_objectPKS0_l
== t2
samples 8638 lost 0 period 3000017 -> MITE uops/call ~ 432
  file  96.5% noop.cpython-312-x86_64-linux-gnu.so
  file   3.5% python3.12
  sym   96.5% _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0
```

## Scripts

Invocations:
- test 1: `r13_pad_build.sh`, then `r13_pad_verify.sh`;
- test 2: `PADS='272 544 … 4080' r13_pad_build2.sh` (N = 0 reused from test 1), then
  `PADS=… r13_pad_verify.sh`;
- the timing scripts, each under `gpu-lock.sh`.

`r13_counters.py` gained its optional event filter after the first counters run, which
counted every event: the default.

`pad_N.h` for each N: `printf '__asm__(".text\\n\\t.skip %d, 0xcc\\n");\n' N > pad_N.h`.

`r13_pad_build.sh`:

```bash
#!/usr/bin/env bash
# Builds each side's --last-key modules at 8 placements (r13_pad_design.md), unlocked.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
build() { # side pad
  local home=/tmp/intj-lay2/home-$1-$2 extra=""
  [ "$2" != 0 ] && extra="-include /tmp/intj-lay2/pad_$2.h"
  rm -rf "$home"; mkdir -p "$home"
  (cd /tmp/intj-bis/$1 && R13_EXTRA="$extra" TRITON_HOME=$home PYTHONPATH=$PWD \
    $V/bin/python $W/r13_layout_build.py > $home.log 2>&1)
  echo "$1 $2 exit $?"
}
for side in d0 s; do for pad in 0 16 32 48 64 80 96 112; do build $side $pad & done; done
wait
```

`r13_pad_build2.sh`:

```bash
#!/usr/bin/env bash
# Builds each side's --last-key modules at the placements in $PADS (r13_pad_design.md), unlocked.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
build() { # side pad
  local home=/tmp/intj-lay2/home-$1-$2 extra=""
  [ "$2" != 0 ] && extra="-include /tmp/intj-lay2/pad_$2.h"
  rm -rf "$home"; mkdir -p "$home"
  (cd /tmp/intj-bis/$1 && R13_EXTRA="$extra" TRITON_HOME=$home PYTHONPATH=$PWD \
    $V/bin/python $W/r13_layout_build.py > $home.log 2>&1)
  echo "$1 $2 exit $?"
}
for side in d0 s; do for pad in $PADS; do build $side $pad & done; done
wait
```

`r13_pad_verify.sh`:

```bash
#!/usr/bin/env bash
# Checks each padded 32-argument module against its side's N = 0 build and the bisect's module.
so32() { find "$1/.triton/intj" -path '*args_32/noop*.so'; }
syms() { nm -n --defined-only "$1" | awk '$2 ~ /^[tT]$/ && $3 !~ /\.cold$/ {print $3, $1}' | sort; }
for side in d0 s; do
  base=$(so32 /tmp/intj-lay2/home-$side-0); bis=$(so32 /tmp/intj-bis/home-$side)
  echo "$side N=0 $(sha256sum < "$base" | cut -c1-16) bisect $(sha256sum < "$bis" | cut -c1-16)"
  for pad in ${PADS:-16 32 48 64 80 96 112}; do
    so=$(so32 /tmp/intj-lay2/home-$side-$pad)
    shifts=$(join <(syms "$base") <(syms "$so") | awk '{print strtonum("0x"$3)-strtonum("0x"$2)}' | sort -u | tr '\n' ' ')
    entry=$(nm "$so" | awk '/intj_bound_entry/ && !/cold/ {print $1}')
    echo "$side N=$pad shifts={ $shifts} $(join <(syms "$base") <(syms "$so") | wc -l) syms, entry %64=$(( 0x$entry % 64 )) sha $(sha256sum < "$so" | cut -c1-16)"
  done
done
```

`r13_pad_driver.py`:

```python
"""Runs `benchmarks/bench_launch.py` with its own argv, then names the modules it mapped.

Run from an export's root with PYTHONPATH set to it. After the benchmark, prints
`intj.__file__` and the sha256 (first 16 hex digits) of every mapped `noop` module.
"""

import hashlib
import runpy
import sys

sys.argv = ["benchmarks/bench_launch.py", *sys.argv[1:]]
runpy.run_path("benchmarks/bench_launch.py", run_name="__main__")

import intj  # noqa: E402

paths = sorted(
    {line.split()[-1] for line in open("/proc/self/maps") if "/noop." in line and line.rstrip().endswith(".so")}
)
print("intj", intj.__file__)
for path in paths:
    with open(path, "rb") as f:
        print("mapped", hashlib.sha256(f.read()).hexdigest()[:16], path)
```

`r13_pad_measure.sh`:

```bash
#!/usr/bin/env bash
# Times --last-key for both sides at 8 placements, 3 rounds, inside one GPU lock (r13_pad_design.md).
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
O=/tmp/intj-lay2/out; mkdir -p $O
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
k=0
for round in 1 2 3; do
  case $round in
    1) pads="0 16 32 48 64 80 96 112" ;;
    2) pads="112 96 80 64 48 32 16 0" ;;
    3) pads="16 48 80 112 0 32 64 96" ;;
  esac
  for pad in $pads; do
    if (( k % 2 )); then sides="s d0"; else sides="d0 s"; fi
    k=$((k + 1))
    for side in $sides; do
      cd /tmp/intj-bis/$side
      TRITON_HOME=/tmp/intj-lay2/home-$side-$pad PYTHONPATH=$PWD taskset -c 0 \
        $V/bin/python $W/r13_pad_driver.py --last-key --iters 100000 --batches 9 \
        > $O/$side-$pad-$round.txt 2>&1
      echo "$round $pad $side exit $? $(grep -E '^ +32 +repeat' $O/$side-$pad-$round.txt)"
    done
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`r13_pad_measure2.sh`:

```bash
#!/usr/bin/env bash
# Times --last-key for both sides at the 16 page-wide placements, 3 rounds, inside one GPU lock (r13_pad_design.md, second test).
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
O=/tmp/intj-lay2/out2; mkdir -p $O
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
k=0
for round in 1 2 3; do
  case $round in
    1) pads="0 272 544 816 1088 1360 1632 1904 2176 2448 2720 2992 3264 3536 3808 4080" ;;
    2) pads="4080 3808 3536 3264 2992 2720 2448 2176 1904 1632 1360 1088 816 544 272 0" ;;
    3) pads="0 544 1088 1632 2176 2720 3264 3808 272 816 1360 1904 2448 2992 3536 4080" ;;
  esac
  for pad in $pads; do
    if (( k % 2 )); then sides="s d0"; else sides="d0 s"; fi
    k=$((k + 1))
    for side in $sides; do
      cd /tmp/intj-bis/$side
      TRITON_HOME=/tmp/intj-lay2/home-$side-$pad PYTHONPATH=$PWD taskset -c 0 \
        $V/bin/python $W/r13_pad_driver.py --last-key --iters 100000 --batches 9 \
        > $O/$side-$pad-$round.txt 2>&1
      echo "$round $pad $side exit $? $(grep -E '^ +32 +repeat' $O/$side-$pad-$round.txt)"
    done
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`r13_pad_compare.py`:

```python
"""Compares the placement runs (r13_pad_design.md): per-placement medians, D and B.

Usage: r13_pad_compare.py OUTDIR VERIFY.txt [VERIFY2.txt ...]
Reads OUTDIR/<side>-<pad>-<round>.txt. Checks each process mapped the 32-argument
module the verify listing names for that home and imported its export's intj, then
prints, per row, each placement's 3-round medians, the deltas, and D against B.
"""

import collections
import glob
import json
import os
import re
import statistics
import sys

ROWS = ["4 repeat", "4 alternate", "16 repeat", "16 alternate", "32 repeat", "32 alternate"]
out, verify = sys.argv[1], sys.argv[2:]
want = {}
for path in verify:
    for line in open(path):
        m = re.match(r"(\S+) N=(\d+) .*?(?:sha )?([0-9a-f]{16})(?: bisect [0-9a-f]{16})?$", line.strip())
        if m:
            want[(m.group(1), int(m.group(2)))] = m.group(3)
data = collections.defaultdict(dict)  # (side, pad) -> round -> [row medians]
problems = []
for path in sorted(glob.glob(os.path.join(out, "*.txt"))):
    side, pad, rnd = re.match(r"(\w+)-(\d+)-(\d)\.txt", os.path.basename(path)).groups()
    pad = int(pad)
    text = open(path).read()
    raw = json.loads(re.search(r"^RAW (.*)$", text, re.M).group(1))
    data[(side, pad)][int(rnd)] = [statistics.median(r) for r in raw]
    mapped = re.findall(r"^mapped ([0-9a-f]{16}) .*args_32/", text, re.M)
    if mapped != [want[(side, pad)]]:
        problems.append(f"{path}: mapped {mapped}, want {want[(side, pad)]}")
    if f"intj /tmp/intj-bis/{side}/intj/__init__.py" not in text:
        problems.append(f"{path}: wrong intj")
print(f"processes {sum(len(v) for v in data.values())}, provenance problems {len(problems)}")
for p in problems:
    print("  ", p)
pads = sorted({p for _, p in data})
for i, row in enumerate(ROWS):
    med = {k: statistics.median(v[r][i] for r in v) for k, v in data.items()}
    md = statistics.median(med[("d0", p)] for p in pads)
    ms = statistics.median(med[("s", p)] for p in pads)
    band = 0.02 * md if md > 100 else 2.0
    deltas = [med[("s", p)] - med[("d0", p)] for p in pads]
    slower = sum(d > 0 for d in deltas)
    print(f"\n{row}: develop {md:.2f}  simplified {ms:.2f}  D {ms - md:+.2f}  B {band:.2f}  "
          f"{'inside' if abs(ms - md) <= band else 'OUTSIDE'}; simplified slower at {slower}/{len(pads)}")
    if row.startswith("32 repeat"):
        print(f"{'pad':>5} {'develop':>9} {'simplified':>10} {'delta':>7}")
        for p, d in zip(pads, deltas):
            print(f"{p:5d} {med[('d0', p)]:9.2f} {med[('s', p)]:10.2f} {d:+7.2f}")
```

`r13_counters.py`:

```python
"""Counts user-space PMU events per --last-key call (Round 13 regression search).

Run from an export's root with PYTHONPATH set to it and TRITON_HOME holding its
modules. Usage: r13_counters.py COUNT PATTERN [EVENT,...]. For each event, counts it together
with instructions and cycles over N pairs of calls (bench_pair's pattern), minus an
empty loop, and keeps the best of 5 runs by cycles. Raw configs are Sapphire Rapids
`umask << 8 | event` (`cmask << 24` where given).
"""

import ctypes
import importlib.util
import os
import pathlib
import struct
import sys
import tempfile

import triton  # noqa: F401

from intj import make_launcher

_libc = ctypes.CDLL(None, use_errno=True)
HW, RAW = 0, 4
EVENTS = [
    ("branches", HW, 4),
    ("br_taken", RAW, 0x20C4),
    ("br_misp", HW, 5),
    ("ld_store_fwd_blk", RAW, 0x8203),
    ("ld_4k_alias", RAW, 0x0403),
    ("split_loads", RAW, 0x41D0),
    ("split_stores", RAW, 0x42D0),
    ("all_loads", RAW, 0x81D0),
    ("all_stores", RAW, 0x82D0),
    ("l1d_repl", RAW, 0x0151),
    ("idq_dsb_uops", RAW, 0x0879),
    ("idq_mite_uops", RAW, 0x0479),
    ("idq_ms_uops", RAW, 0x2079),
    ("lsd_uops", RAW, 0x01A8),
    ("dsb2mite_pen_cyc", RAW, 0x0261),
    ("icache_data_stall", RAW, 0x0480),
    ("uops_issued", RAW, 0x01AE),
    ("resteer_cyc", RAW, 0x80AD),
    ("bound_on_stores", RAW, 0x40A6),
    ("rs_sb_full", RAW, 0x08A2),
    ("mc_mem_order", RAW, 0x02C3),
    ("stall_l1d_miss", RAW, 0x0C000CA3),
]


def counter(kind, config):
    attr = bytearray(128)
    struct.pack_into("IIQ", attr, 0, kind, 128, config)
    struct.pack_into("Q", attr, 40, (1 << 0) | (1 << 5) | (1 << 6))
    buf = ctypes.create_string_buffer(bytes(attr), 128)
    fd = _libc.syscall(298, buf, 0, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), f"perf_event_open {kind}:{config:#x}")
    return fd


def measure(fn, n, fds):
    for fd in fds:
        _libc.ioctl(fd, 0x2403, 0)
    for fd in fds:
        _libc.ioctl(fd, 0x2400, 0)
    fn(n)
    for fd in fds:
        _libc.ioctl(fd, 0x2401, 0)
    return [struct.unpack("Q", os.read(fd, 8))[0] for fd in fds]


def main():
    count, pattern = int(sys.argv[1]), sys.argv[2]
    n = 200000
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / f"args_{count}.py"
        names = ", ".join(f"x{i}" for i in range(count))
        path.write_text(f"import triton\n\n@triton.jit\ndef noop({names}):\n    pass\n")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        launcher = make_launcher(module.noop, no_gpu=True)
        first = (0, 0, (1,)) + (17,) * count
        other = first if pattern == "repeat" else first[:-1] + (16,)

        def calls(k, a=first, b=other):
            for _ in range(k):
                launcher(*a)
                launcher(*b)

        def empty(k):
            for _ in range(k):
                pass

        calls(1000)
        base_fds = [counter(HW, 1), counter(HW, 0)]
        wanted = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        for name, kind, config in EVENTS:
            if wanted and name not in wanted:
                continue
            fds = base_fds + [counter(kind, config)]
            best = None
            for _ in range(5):
                full = measure(calls, n, fds)
                zero = measure(empty, n, fds)
                per = [(f - z) / (2 * n) for f, z in zip(full, zero)]
                best = per if best is None or per[1] < best[1] else best
            os.close(fds[2])
            print(f"{name:>18} {best[2]:9.2f}   instr {best[0]:7.1f} cycles {best[1]:6.1f}")


if __name__ == "__main__":
    main()
```

`r13_counters.sh`:

```bash
#!/usr/bin/env bash
# Runs r13_counters.py for 32 repeat on the given trees (pad 0 or bisect homes), two rounds.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
for round in 1 2; do
  for t in "$@"; do
    home=/tmp/intj-bis/home-$t
    echo "== round $round $t"
    cd /tmp/intj-bis/$t && TRITON_HOME=$home PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_counters.py 32 repeat 2>&1
  done
done
```

`r13_counters_fe.sh`:

```bash
#!/usr/bin/env bash
# Front-end counters for 32 repeat: d0 and s at the 8 placements, then t1 and t2 (bisect homes), two rounds.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
EV=idq_dsb_uops,idq_mite_uops,dsb2mite_pen_cyc
run() { # tree home label
  echo "== $3"
  cd /tmp/intj-bis/$1 && TRITON_HOME=$2 PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_counters.py 32 repeat $EV 2>&1
}
for round in 1 2; do
  for pad in 0 16 32 48 64 80 96 112; do
    for side in d0 s; do run $side /tmp/intj-lay2/home-$side-$pad "round $round $side pad $pad"; done
  done
  for t in t1 t2; do run $t /tmp/intj-bis/home-$t "round $round $t"; done
done
```

`r13_mite_sample.py`:

```python
"""Samples where legacy-decoder (MITE) uops are delivered during --last-key 32 repeat (Round 13).

Run from an export's root with PYTHONPATH set to it and TRITON_HOME holding its
modules. Samples IDQ.MITE_UOPS (raw 0x0479, user space, non-precise: a few
instructions of skid) by IP over N pairs of calls (usage: r13_mite_sample.py PERIOD N; keep the rate under
perf_event_max_sample_rate, 2000/s here), then prints the share of
samples per mapped file and, for the noop module, per symbol.
"""

import bisect
import collections
import ctypes
import importlib.util
import mmap
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import triton  # noqa: F401

from intj import make_launcher

_libc = ctypes.CDLL(None, use_errno=True)
PAGES = 1 << 10


def sampler(config, period):
    attr = bytearray(128)
    struct.pack_into("IIQQQ", attr, 0, 4, 128, config, period, 1)  # sample_type = IP
    struct.pack_into("Q", attr, 40, (1 << 0) | (1 << 5) | (1 << 6))
    buf = ctypes.create_string_buffer(bytes(attr), 128)
    fd = _libc.syscall(298, buf, 0, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    ring = mmap.mmap(fd, (PAGES + 1) * mmap.PAGESIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return fd, ring


def samples(ring):
    head = struct.unpack_from("Q", ring, 1024)[0]
    offset, size = struct.unpack_from("QQ", ring, 1040)
    data = ring[offset : offset + size]
    out, pos, lost = [], 0, 0
    if head > size:
        raise RuntimeError("ring wrapped; raise the period")
    while pos < head:
        kind, _misc, length = struct.unpack_from("IHH", data, pos)
        if kind == 9:
            out.append(struct.unpack_from("Q", data, pos + 8)[0])
        elif kind == 2:
            lost += struct.unpack_from("Q", data, pos + 16)[0]
        pos += length
    return out, lost


def maps():
    regions = []
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and "x" in parts[1]:
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            regions.append((lo, hi, int(parts[2], 16), parts[5]))
    return sorted(regions)


def symbols(path):
    # file offset == vaddr for these shared objects' text (checked by caller output)
    out = subprocess.run(["nm", "-n", "--defined-only", path], capture_output=True, text=True).stdout
    syms = [(int(a, 16), n) for a, t, n in (l.split()[:3] for l in out.splitlines() if len(l.split()) >= 3) if t in "tT"]
    return syms


def main():
    count, n, period = 32, int(sys.argv[2]), int(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / f"args_{count}.py"
        names = ", ".join(f"x{i}" for i in range(count))
        path.write_text(f"import triton\n\n@triton.jit\ndef noop({names}):\n    pass\n")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        launcher = make_launcher(module.noop, no_gpu=True)
        first = (0, 0, (1,)) + (17,) * count

        def calls(k, a=first):
            for _ in range(k):
                launcher(*a)
                launcher(*a)

        calls(1000)
        fd, ring = sampler(0x0479, period)
        _libc.ioctl(fd, 0x2400, 0)
        calls(n)
        _libc.ioctl(fd, 0x2401, 0)
        ips, lost = samples(ring)
    regions = maps()
    starts = [r[0] for r in regions]
    by_file, by_sym = collections.Counter(), collections.Counter()
    cache = {}
    for ip in ips:
        i = bisect.bisect_right(starts, ip) - 1
        if i < 0 or ip >= regions[i][1]:
            by_file["?"] += 1
            continue
        lo, _hi, off, name = regions[i]
        short = name.rsplit("/", 1)[-1]
        by_file[short] += 1
        if short.startswith("noop."):
            if name not in cache:
                cache[name] = symbols(name)
            syms = cache[name]
            rel = ip - lo + off
            j = bisect.bisect_right([s[0] for s in syms], rel) - 1
            by_sym[syms[j][1] if j >= 0 else "?"] += 1
    total = len(ips)
    print(f"samples {total} lost {lost} period {period} -> MITE uops/call ~ {total * period / (2 * n):.0f}")
    for name, k in by_file.most_common(6):
        print(f"  file {k / total:6.1%} {name}")
    for name, k in by_sym.most_common(6):
        print(f"  sym  {k / total:6.1%} {name}")


if __name__ == "__main__":
    main()
```

`r13_mite_sample.sh`:

```bash
#!/usr/bin/env bash
# MITE-uop sampling for 32 repeat on d0/s at pad 0 and 80, and on t1/t2.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
run() { echo "== $3"; cd /tmp/intj-bis/$1 && TRITON_HOME=$2 PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_mite_sample.py 3000017 30000000 2>&1; }
for side in d0 s; do for pad in 0 80; do run $side /tmp/intj-lay2/home-$side-$pad "$side pad $pad"; done; done
for t in t1 t2; do run $t /tmp/intj-bis/home-$t "$t"; done
```
