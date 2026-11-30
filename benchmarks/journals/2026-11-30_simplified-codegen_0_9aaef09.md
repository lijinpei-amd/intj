# Simplified branch codegen correction: `develop` `376e6ca` vs `simplified` `9aaef09` (index 0)

This journal records the codegen correction for the `--last-key` 32 repeat row.
[`2026-11-30_simplified-placement_0_f1e460a.md`](2026-11-30_simplified-placement_0_f1e460a.md)
left that row 2.9–3.5 ns over develop in the default build. The Round 13 review
asked for a correction in normal build code generation. That correction is
`9aaef09`: `-freorder-blocks-algorithm=simple` in `digest_flags`. The rendered C is
unchanged.

**Result:**
- **Default build:** 32 repeat at 130.90 ns, against develop's 131.44 (−0.54, band
  2.63). Before the change it was 134.94.
- **Across the 16 placements of one 4 KB page:** 130.67–132.38 ns, against develop's
  131.55–142.34.
- **Every other `--last-key` row** is in band at default, except **32 alternate at
  −4.99 ns** (band 2.82). It is faster because develop's own default build pays the
  same front-end penalty on that row (below).

The default-build A/B of `9aaef09` itself is
[`2026-11-30_simplified-ab_0_9aaef09.md`](2026-11-30_simplified-ab_0_9aaef09.md).
The measurements here come from the investigation tree `s2`: `3dc984a` with the same
flag. Its 32-argument module compiles to the same machine code as `9aaef09`'s:
- the same section layout;
- `intj_call` at the same address;
- objdump with addresses and displacements removed differs in 0 lines.

The only other difference is the embedded `TRITON_HOME` path string.

## Root cause

- **Task 2 moved the code; it did not change it.** LBR sampling (`lbr-default.txt`)
  reconstructs the same 24 hot ranges of the 32-argument `intj_call` in d0, t1, t2
  and `s`, at the same offsets from the function's start. `intj_call` only moved,
  because Task 2 deleted `intj_key_chain` and shrank `intj_fill`. Its page offset is
  0xc30 in d0 and t1, 0x0b0 in t2 and 0xec0 in `s`.
- **One hot range is 0x10d3 bytes (4.3 KB) with no taken branch.** It decodes
  arguments ~14 to 31: GCC's default block layout (the trace algorithm) keeps the int
  path of each argument on the fall-through, with every other type's path out of line.
- **94–98 % of `intj_call`'s legacy-decoder (MITE) samples land inside that run**
  (`sample-default.txt`), and the rate rises along it.
  - Reading (an inference from the data, not checked against Intel documentation):
    after a uop-cache miss inside the run, the front end stays on the legacy decoder
    until the next taken branch. So one miss can cost 4.3 KB of legacy decoding.
  - How often misses happen depends on placement, which is why each side swings
    ~12 ns and develop's default placement happens to be a good one.
- **The diagnostic confirms it.** An inline-assembly `jmp` after every argument cuts
  the default build's MITE uops from 117–165 to 53. It is a test, not a fix.

## Variants (16 placements, `--last-key` 32 repeat, user-space counters)

Cycles per call over the 16 placements (`fe-sweep1-summary.txt`,
`fe-sweep2-summary.txt`):

| variant | instructions | cycles median [min, max] | outcome |
|---|---:|---|---|
| develop (d0) | 1927 | 364.0 [354.3, 401.5] | baseline |
| HEAD (`s0`) | 1927 | 360.3 [355.8, 385.1] | baseline |
| **`-freorder-blocks-algorithm=simple`** | 1946 | 353.9 [352.1, 358.2] | **chosen**: robust, and within develop's default |
| `Py_IS_TYPE(o, &PyBool_Type)` for the bool test | 1807 | 330.4 [326.8, 331.9] | robust, but 120 instructions less work: every row lands faster than develop, five of them outside the band |
| `cold`/`noinline` error helpers | 1943 | 367.5 [366.0, 384.7] | slower than HEAD |
| cold helpers + bool test | 1815 | 340.4 [338.8, 341.4] | faster than develop |
| bool test + `simple` | 1807 | 330.1 [328.6, 358.0] | two bad placements |

The bool-test rewrite is equivalent: `bool` cannot be subclassed and has two
instances. An 84-case check gives identical keys and errors (`semantic-s0.txt`,
`semantic-s1.txt`). It was not chosen, because it changes the work and moves every row
out of develop's band on the fast side.

## The chosen flag (`s2`): measurements

Each comparison ran under one `gpu-lock.sh` lock on `taskset -c 0`, with full-precision
`RAW` lines and fresh `TRITON_HOME`s. Every lock reported outside load on its GPU, and
machine load was 15–26 from other users, on cores other than CPU 0. The `--last-key`
rows and the counters run host-only.

### Default build, `--last-key --iters 100000 --batches 9`, 3 rounds (`s2-lastkey-default-compare.txt`)

Each value is the median of the 3 per-process medians:

| row | d0 | s0 | s2 | s2 − d0 | band | in band |
|---|---:|---:|---:|---:|---:|---|
| 4 repeat | 50.56 | 50.82 | 50.50 | −0.06 | 2.00 | yes |
| 4 alternate | 53.26 | 53.49 | 53.37 | +0.10 | 2.00 | yes |
| 16 repeat | 83.86 | 84.69 | 84.54 | +0.68 | 2.00 | yes |
| 16 alternate | 86.82 | 87.93 | 87.49 | +0.67 | 2.00 | yes |
| 32 repeat | 131.44 | 134.94 | 130.90 | −0.54 | 2.63 | yes |
| 32 alternate | 140.83 | 143.49 | 135.84 | −4.99 | 2.82 | **no, faster** |

### 16 placements, d0 vs s2, 3 rounds (`s2-pad-compare.txt`)

96 processes, 0 provenance problems, and every placement shift checked.

| row | d0 median [range] | s2 median [range] | D | band | s2 slower at |
|---|---|---|---:|---:|---:|
| 4 repeat | 50.54 [50.41, 51.01] | 50.67 [50.45, 51.04] | +0.13 | 2.00 | 11/16 |
| 4 alternate | 53.48 [53.31, 54.88] | 53.43 [52.90, 53.85] | −0.05 | 2.00 | 9/16 |
| 16 repeat | 83.74 [83.56, 83.92] | 84.50 [83.97, 84.99] | +0.76 | 2.00 | 16/16 |
| 16 alternate | 86.75 [86.58, 87.02] | 87.71 [87.40, 88.46] | +0.95 | 2.00 | 16/16 |
| 32 repeat | 134.34 [131.55, 142.34] | 131.55 [130.67, 132.38] | −2.79 | 2.69 | 2/16 |
| 32 alternate | 144.64 [140.75, 151.27] | 136.66 [135.55, 137.88] | −7.97 | 2.89 | 0/16 |

### Counters at default (`s2-counters.txt`)

| | d0 | s2 |
|---|---|---|
| 32 repeat instructions / cycles | 1927 / 354.5–357.4 | 1946 / 349.0–353.2 |
| 32 repeat MITE / DSB uops | 8, 80 / 1664, 1580 | 1.5, 2.4 / 1692, 1692 |
| branches / taken | 332 / 65 | 355 / 114 |
| 32 alternate instructions / cycles / MITE | 1994 / 382–397 / 335–536 | 2015 / 366–367 / 3–4 |

### `--readme` (`s2-readme-default-compare.txt`, flagged)

No GPU was idle during a 64-minute wait, so this ran on GPU 0 at a 0 %-busy moment,
with 37 GB of outside VRAM resident. Results:
- decode: d0 156.40 ns, s2 156.35;
- intj `grid=(0,)`: 44.70 against 44.44.

Both are in band. The intj `grid=(1,)` values swing 3.0–3.3 µs on every side, and
round 1 was contaminated, so they are not used. The A/B journal measures these rows on
`9aaef09`.

## The two-sided band

At develop's default placement, 32 alternate pays 335–536 legacy-decoder uops per call.
`s2` pays 3–4. So a layout that removes the long run makes this row faster than develop
(−4.99 ns at default, faster at all 16 placements). Making the row match develop would
mean recreating develop's front-end stall. That is the open question for AC-6, recorded
in the A/B journal and in the round summary.

## Raw data

### `s2-lastkey-default.txt`

```text
gpu-lock: GPU 0, WARNING: 0% busy, 40573 MiB VRAM used by processes outside gpu-lock; timings may be skewed
start 2026-11-30T12:51:58+08:00 load 24.36 25.65 25.30 HIP_VISIBLE_DEVICES=0
1 d0 exit 0    32      repeat      131.9
1 s0 exit 0    32      repeat      136.1
1 s2 exit 0    32      repeat      130.9
2 s2 exit 0    32      repeat      131.1
2 d0 exit 0    32      repeat      131.4
2 s0 exit 0    32      repeat      134.6
3 s0 exit 0    32      repeat      134.9
3 s2 exit 0    32      repeat      130.9
3 d0 exit 0    32      repeat      131.4
end 2026-11-30T12:53:38+08:00 load 25.27 26.14 25.54
```

### `s2-lastkey-default-compare.txt`

```text
processes 9, provenance problems 0
                   row        d0        s0        s2   per-round medians
              4 repeat     50.56     50.82     50.50   s0-d0 +0.26  s2-d0 -0.06  (B 2.00)   [d0: 50.87,50.56,50.39; s0: 50.82,50.93,50.66; s2: 50.50,50.60,50.50]
           4 alternate     53.26     53.49     53.37   s0-d0 +0.22  s2-d0 +0.10  (B 2.00)   [d0: 53.12,53.43,53.26; s0: 53.49,53.57,53.30; s2: 53.37,53.53,53.34]
             16 repeat     83.86     84.69     84.54   s0-d0 +0.83  s2-d0 +0.68  (B 2.00)   [d0: 83.93,83.86,83.62; s0: 84.58,84.77,84.69; s2: 84.54,84.54,84.56]
          16 alternate     86.82     87.93     87.49   s0-d0 +1.10  s2-d0 +0.67  (B 2.00)   [d0: 87.13,86.82,86.68; s0: 87.93,88.27,87.91; s2: 87.44,87.66,87.49]
             32 repeat    131.44    134.94    130.90   s0-d0 +3.50  s2-d0 -0.54  (B 2.63)   [d0: 131.92,131.41,131.44; s0: 136.08,134.60,134.94; s2: 130.90,131.08,130.90]
          32 alternate    140.83    143.49    135.84   s0-d0 +2.67  s2-d0 -4.99  (B 2.82)   [d0: 140.83,140.37,141.09; s0: 144.40,143.49,143.30; s2: 135.51,135.89,135.84]
```

### `s2-pad-measure.txt`

```text
gpu-lock: GPU 0, WARNING: 100% busy, 35878 MiB VRAM used by processes outside gpu-lock; timings may be skewed
start 2026-11-30T12:55:51+08:00 load 18.99 23.01 24.42 HIP_VISIBLE_DEVICES=0
1 0 d0 exit 0    32      repeat      132.3
1 0 s2 exit 0    32      repeat      130.6
1 272 s2 exit 0    32      repeat      130.8
1 272 d0 exit 0    32      repeat      142.6
1 544 d0 exit 0    32      repeat      132.8
1 544 s2 exit 0    32      repeat      131.9
1 816 s2 exit 0    32      repeat      131.9
1 816 d0 exit 0    32      repeat      137.5
1 1088 d0 exit 0    32      repeat      137.6
1 1088 s2 exit 0    32      repeat      130.5
1 1360 s2 exit 0    32      repeat      132.4
1 1360 d0 exit 0    32      repeat      136.2
1 1632 d0 exit 0    32      repeat      140.8
1 1632 s2 exit 0    32      repeat      132.2
1 1904 s2 exit 0    32      repeat      132.3
1 1904 d0 exit 0    32      repeat      134.7
1 2176 d0 exit 0    32      repeat      134.4
1 2176 s2 exit 0    32      repeat      131.1
1 2448 s2 exit 0    32      repeat      131.1
1 2448 d0 exit 0    32      repeat      142.3
1 2720 d0 exit 0    32      repeat      134.3
1 2720 s2 exit 0    32      repeat      132.4
1 2992 s2 exit 0    32      repeat      132.3
1 2992 d0 exit 0    32      repeat      131.4
1 3264 d0 exit 0    32      repeat      132.9
1 3264 s2 exit 0    32      repeat      130.8
1 3536 s2 exit 0    32      repeat      130.8
1 3536 d0 exit 0    32      repeat      134.5
1 3808 d0 exit 0    32      repeat      135.7
1 3808 s2 exit 0    32      repeat      131.8
1 4080 s2 exit 0    32      repeat      132.0
1 4080 d0 exit 0    32      repeat      131.6
2 4080 d0 exit 0    32      repeat      132.3
2 4080 s2 exit 0    32      repeat      133.3
2 3808 s2 exit 0    32      repeat      132.9
2 3808 d0 exit 0    32      repeat      133.7
2 3536 d0 exit 0    32      repeat      135.4
2 3536 s2 exit 0    32      repeat      130.8
2 3264 s2 exit 0    32      repeat      130.9
2 3264 d0 exit 0    32      repeat      132.6
2 2992 d0 exit 0    32      repeat      134.3
2 2992 s2 exit 0    32      repeat      132.3
2 2720 s2 exit 0    32      repeat      132.7
2 2720 d0 exit 0    32      repeat      137.6
2 2448 d0 exit 0    32      repeat      144.0
2 2448 s2 exit 0    32      repeat      130.8
2 2176 s2 exit 0    32      repeat      131.4
2 2176 d0 exit 0    32      repeat      133.5
2 1904 d0 exit 0    32      repeat      133.9
2 1904 s2 exit 0    32      repeat      132.2
2 1632 s2 exit 0    32      repeat      132.2
2 1632 d0 exit 0    32      repeat      136.3
2 1360 d0 exit 0    32      repeat      134.3
2 1360 s2 exit 0    32      repeat      131.0
2 1088 s2 exit 0    32      repeat      130.8
2 1088 d0 exit 0    32      repeat      135.6
2 816 d0 exit 0    32      repeat      135.1
2 816 s2 exit 0    32      repeat      132.2
2 544 s2 exit 0    32      repeat      132.0
2 544 d0 exit 0    32      repeat      132.5
2 272 d0 exit 0    32      repeat      141.9
2 272 s2 exit 0    32      repeat      131.6
2 0 s2 exit 0    32      repeat      130.7
2 0 d0 exit 0    32      repeat      131.5
3 0 d0 exit 0    32      repeat      131.4
3 0 s2 exit 0    32      repeat      131.0
3 544 s2 exit 0    32      repeat      132.2
3 544 d0 exit 0    32      repeat      132.0
3 1088 d0 exit 0    32      repeat      133.6
3 1088 s2 exit 0    32      repeat      131.0
3 1632 s2 exit 0    32      repeat      132.5
3 1632 d0 exit 0    32      repeat      136.6
3 2176 d0 exit 0    32      repeat      135.0
3 2176 s2 exit 0    32      repeat      131.2
3 2720 s2 exit 0    32      repeat      132.4
3 2720 d0 exit 0    32      repeat      134.6
3 3264 d0 exit 0    32      repeat      131.7
3 3264 s2 exit 0    32      repeat      130.8
3 3808 s2 exit 0    32      repeat      131.9
3 3808 d0 exit 0    32      repeat      133.2
3 272 d0 exit 0    32      repeat      140.8
3 272 s2 exit 0    32      repeat      130.8
3 816 s2 exit 0    32      repeat      131.9
3 816 d0 exit 0    32      repeat      134.9
3 1360 d0 exit 0    32      repeat      133.5
3 1360 s2 exit 0    32      repeat      130.7
3 1904 s2 exit 0    32      repeat      131.9
3 1904 d0 exit 0    32      repeat      134.2
3 2448 d0 exit 0    32      repeat      141.6
3 2448 s2 exit 0    32      repeat      130.9
3 2992 s2 exit 0    32      repeat      132.4
3 2992 d0 exit 0    32      repeat      131.7
3 3536 d0 exit 0    32      repeat      135.0
3 3536 s2 exit 0    32      repeat      131.4
3 4080 s2 exit 0    32      repeat      132.3
3 4080 d0 exit 0    32      repeat      131.4
end 2026-11-30T13:13:57+08:00 load 26.32 23.20 23.99
```

### `s2-pad-compare.txt`

```text
processes 96, provenance problems 0

4 repeat: d0 50.54 [50.41, 51.01]  s2 50.67 [50.45, 51.04]  D +0.13  B 2.00  inside; s2 slower at 11/16

4 alternate: d0 53.48 [53.31, 54.88]  s2 53.43 [52.90, 53.85]  D -0.05  B 2.00  inside; s2 slower at 9/16

16 repeat: d0 83.74 [83.56, 83.92]  s2 84.50 [83.97, 84.99]  D +0.76  B 2.00  inside; s2 slower at 16/16

16 alternate: d0 86.75 [86.58, 87.02]  s2 87.71 [87.40, 88.46]  D +0.95  B 2.00  inside; s2 slower at 16/16

32 repeat: d0 134.34 [131.55, 142.34]  s2 131.55 [130.67, 132.38]  D -2.79  B 2.69  OUTSIDE; s2 slower at 2/16
  pad        d0        s2   delta
    0    131.55    130.67   -0.87
  272    141.88    130.80  -11.08
  544    132.54    132.00   -0.55
  816    135.10    131.93   -3.16
 1088    135.59    130.79   -4.80
 1360    134.30    130.96   -3.34
 1632    136.62    132.23   -4.40
 1904    134.23    132.23   -2.00
 2176    134.37    131.24   -3.13
 2448    142.34    130.92  -11.42
 2720    134.56    132.38   -2.18
 2992    131.70    132.34   +0.65
 3264    132.57    130.82   -1.75
 3536    135.01    130.85   -4.16
 3808    133.66    131.85   -1.81
 4080    131.61    132.26   +0.65

32 alternate: d0 144.64 [140.75, 151.27]  s2 136.66 [135.55, 137.88]  D -7.97  B 2.89  OUTSIDE; s2 slower at 0/16
```

### `s2-counters.txt`

```text
gpu-lock: GPU 4, WARNING: 100% busy, 31389 MiB VRAM used by processes outside gpu-lock; timings may be skewed
start 2026-11-30T12:53:52+08:00 load 22.48 25.47 25.33 HIP_VISIBLE_DEVICES=4
== round 1 d0 32 repeat
          branches    332.00   instr  1927.0 cycles  355.4
          br_taken     65.00   instr  1927.0 cycles  355.4
      idq_dsb_uops   1664.27   instr  1927.0 cycles  355.1
     idq_mite_uops      8.35   instr  1927.0 cycles  354.5
  dsb2mite_pen_cyc      0.24   instr  1927.0 cycles  355.0
       uops_issued   1739.10   instr  1927.0 cycles  355.3
== round 1 d0 32 alternate
      idq_dsb_uops   1418.41   instr  1994.0 cycles  381.8
     idq_mite_uops    335.22   instr  1994.0 cycles  382.6
== round 1 s2 32 repeat
          branches    355.00   instr  1946.0 cycles  349.0
          br_taken    114.00   instr  1946.0 cycles  349.3
      idq_dsb_uops   1691.94   instr  1946.0 cycles  349.1
     idq_mite_uops      1.49   instr  1946.0 cycles  349.2
  dsb2mite_pen_cyc      0.13   instr  1946.0 cycles  349.4
       uops_issued   1759.09   instr  1946.0 cycles  349.6
== round 1 s2 32 alternate
      idq_dsb_uops   1764.43   instr  2015.0 cycles  365.8
     idq_mite_uops      2.90   instr  2015.0 cycles  366.2
== round 2 s2 32 repeat
          branches    355.00   instr  1946.0 cycles  352.5
          br_taken    114.00   instr  1946.0 cycles  352.6
      idq_dsb_uops   1691.53   instr  1946.0 cycles  353.0
     idq_mite_uops      2.36   instr  1946.0 cycles  352.7
  dsb2mite_pen_cyc      0.20   instr  1946.0 cycles  352.6
       uops_issued   1759.11   instr  1946.0 cycles  353.2
== round 2 s2 32 alternate
      idq_dsb_uops   1764.33   instr  2015.0 cycles  366.9
     idq_mite_uops      4.02   instr  2015.0 cycles  366.8
== round 2 d0 32 repeat
          branches    332.00   instr  1927.0 cycles  357.3
          br_taken     65.00   instr  1927.0 cycles  355.6
      idq_dsb_uops   1580.31   instr  1927.0 cycles  357.4
     idq_mite_uops     79.68   instr  1927.0 cycles  356.7
  dsb2mite_pen_cyc      0.59   instr  1927.0 cycles  356.7
       uops_issued   1739.00   instr  1927.0 cycles  357.3
== round 2 d0 32 alternate
      idq_dsb_uops   1152.67   instr  1994.0 cycles  396.7
     idq_mite_uops    536.06   instr  1994.0 cycles  395.3
end 2026-11-30T12:55:28+08:00 load 20.07 23.55 24.63
```

### `s2-readme-default.txt`

```text
previous job done 2026-11-30T13:14:16+08:00
waiter restarted 2026-11-30T13:15:54+08:00 (first waiter killed at ~13:16; budget 3300 s)
previous job done 2026-11-30T13:15:54+08:00
waiter killed (relative out path); restarted 2026-11-30T13:16:39+08:00 budget 3240 s
previous job done 2026-11-30T13:16:39+08:00
NO IDLE GPU within 3240 s 2026-11-30T14:10:45+08:00 (FLAGGED); waiting up to 600 s for one <= 5% busy, VRAM ignored
low-busy GPU 0 2026-11-30T14:11:56+08:00 (FLAGGED: VRAM used outside the lock)
GPU[0]		: GPU use (%): 0
GPU[1]		: GPU use (%): 7
GPU[2]		: GPU use (%): 7
GPU[3]		: GPU use (%): 6
GPU[4]		: GPU use (%): 6
GPU[5]		: GPU use (%): 7
GPU[6]		: GPU use (%): 0
GPU[7]		: GPU use (%): 6
GPU[0]		: GPU Memory Allocated (VRAM%): 18
GPU[1]		: GPU Memory Allocated (VRAM%): 15
GPU[2]		: GPU Memory Allocated (VRAM%): 15
GPU[3]		: GPU Memory Allocated (VRAM%): 15
GPU[4]		: GPU Memory Allocated (VRAM%): 15
GPU[5]		: GPU Memory Allocated (VRAM%): 15
GPU[6]		: GPU Memory Allocated (VRAM%): 18
GPU[7]		: GPU Memory Allocated (VRAM%): 15
gpu-lock: GPU 0, WARNING: 0% busy, 37279 MiB VRAM used by processes outside gpu-lock; timings may be skewed
start 2026-11-30T14:11:56+08:00 load 15.51 21.57 23.56 HIP_VISIBLE_DEVICES=0
0 s2 exit 0    grid=(1,)       19.44      15.08      1.3x
0 s0 exit 0    grid=(1,)       24.01      22.28      1.1x
0 d0 exit 0    grid=(1,)       25.87      24.11      1.1x
1 d0 exit 0    grid=(1,)       20.81      14.41      1.4x
1 s0 exit 0    grid=(1,)       20.63       6.33      3.3x
1 s2 exit 0    grid=(1,)       19.88       3.23      6.1x
2 s2 exit 0    grid=(1,)       19.40       3.03      6.4x
2 d0 exit 0    grid=(1,)       19.72       3.08      6.4x
2 s0 exit 0    grid=(1,)       19.70       3.02      6.5x
3 s0 exit 0    grid=(1,)       19.65       3.09      6.4x
3 s2 exit 0    grid=(1,)       19.72       3.30      6.0x
3 d0 exit 0    grid=(1,)       19.42       3.03      6.4x
end 2026-11-30T14:16:03+08:00 load 15.04 20.17 22.78
```

### `s2-readme-default-compare.txt`

```text
processes 9, provenance problems 0
                   row        d0        s0        s2   per-round medians
 decode static_compile    156.40    156.30    156.35   s0-d0 -0.09  s2-d0 -0.05  (B 3.13)   [d0: 155.76,156.40,158.66; s0: 155.61,159.49,156.30; s2: 157.17,156.35,156.02]
      triton grid=(1,)  19718.71  19700.17  19723.60   s0-d0 -18.55  s2-d0 +4.88  (B 394.37)   [d0: 20810.60,19718.71,19419.44; s0: 20629.94,19700.17,19648.23; s2: 19882.45,19400.00,19723.60]
        intj grid=(1,)   3084.28   3093.73   3233.58   s0-d0 +9.45  s2-d0 +149.29  (B 61.69)   [d0: 14408.79,3084.28,3026.70; s0: 6328.93,3018.01,3093.73; s2: 3233.58,3025.81,3299.92]
      triton grid=(0,)  16136.68  16206.85  16183.05   s0-d0 +70.17  s2-d0 +46.37  (B 322.73)   [d0: 16136.68,16274.79,16128.44; s0: 16230.63,16206.85,16150.20; s2: 16183.05,16224.39,16174.91]
        intj grid=(0,)     44.70     44.58     44.44   s0-d0 -0.13  s2-d0 -0.26  (B 2.00)   [d0: 44.63,44.70,44.70; s0: 45.21,44.58,44.53; s2: 44.47,44.34,44.44]
build s: d0: 0.01,0.01,0.01; s0: 0.02,0.02,0.02; s2: 0.02,0.02,0.02
```

### `fe-sweep1-summary.txt`

```text
cycles per call (lower of 2 runs) by placement
     N        d0      base  booltype    simple      cold  coldbool
     0     354.3     361.1     331.9     352.8     368.9     340.5
   272     380.9     356.0     331.5     352.2     383.6     340.9
   544     356.8     382.5     330.5     355.8     368.0     339.6
   816     366.5     355.8     328.9     356.6     367.1     339.7
  1088     368.4     384.7     330.0     352.7     367.4     340.6
  1360     364.5     378.2     330.8     353.2     380.9     340.2
  1632     371.8     357.8     330.0     358.2     367.1     340.0
  1904     363.8     357.2     329.1     356.5     366.0     340.8
  2176     360.5     385.1     330.3     353.9     367.2     341.4
  2448     374.4     376.6     331.3     353.9     384.7     340.4
  2720     364.1     356.9     330.3     358.2     367.7     340.9
  2992     355.0     364.5     328.3     353.7     367.0     340.4
  3264     355.5     369.4     331.5     353.4     366.1     338.8
  3536     401.5     358.1     331.1     352.1     380.8     340.3
  3808     361.0     359.5     330.4     356.0     366.6     339.7
  4080     355.6     356.5     326.8     357.3     372.6     338.8
MITE uops per call by placement
     0       7.6     114.6      19.5       2.7      92.3       3.1
   272     596.8      23.8     106.5       4.6      34.9       3.7
   544      59.2     594.3       1.8      44.3      72.0       4.2
   816     294.1      61.1      46.5      30.3      27.5       2.1
  1088     356.3     686.0      68.9       2.8      70.4      90.4
  1360     221.4     589.1     118.7      48.1     119.5       4.2
  1632     396.4      65.8       1.5     146.6       3.9       1.2
  1904     194.8      48.7       2.1     155.0     130.6      51.7
  2176     239.4     704.6      87.7      76.7      89.2      69.8
  2448     406.4     528.7      52.2     102.0     100.8       1.8
  2720     219.5      13.5      33.1     137.6      85.8      66.9
  2992      24.4     290.9      55.1     128.8      89.7      64.2
  3264      69.5     374.4      43.5      18.6       4.0       2.2
  3536     566.0      84.1       3.7       2.2      10.4      42.8
  3808     166.5     207.1       2.8      87.3       2.6       0.8
  4080      37.1      56.5      68.8      23.2      78.8       2.5

   variant   instr  cyc med  cyc min  cyc max cyc mean  mite med  mite max  dsb med
        d0  1927.0    364.0    354.3    401.5    365.9     220.4     596.8   1442.3  (n=16)
      base  1927.0    360.3    355.8    385.1    366.2     160.8     704.6   1522.7  (n=16)
  booltype  1807.0    330.4    326.8    331.9    330.2      45.0     118.7   1541.0  (n=16)
    simple  1946.0    353.9    352.1    358.2    354.8      46.2     155.0   1650.8  (n=16)
      cold  1943.0    367.5    366.0    384.7    371.4      75.4     130.6   1643.0  (n=16)
  coldbool  1815.0    340.4    338.8    341.4    340.2       3.9      90.4   1620.2  (n=16)
```

### `fe-sweep2-summary.txt`

```text
cycles per call (lower of 2 runs) by placement
     N  booltype boolsimple      base
     0     331.5     330.4     363.8
   272     331.0     330.0     355.8
   544     330.2     358.0     385.0
   816     327.7     329.8     356.8
  1088     330.2     329.6     385.9
  1360     329.1     330.3     376.5
  1632     328.7     332.5     358.2
  1904     329.1     328.8     357.5
  2176     332.1     331.3     386.7
  2448     330.9     330.3     378.8
  2720     329.1     329.0     356.6
  2992     327.7     328.6     364.3
  3264     330.1     330.4     362.7
  3536     332.0     344.0     360.6
  3808     330.5     328.9     359.5
  4080     327.1     329.6     357.5
MITE uops per call by placement
     0      23.0       2.8     156.9
   272     114.5      53.7      15.2
   544       0.9     252.4     699.7
   816      49.8       1.6     111.5
  1088      75.0      58.7     694.0
  1360     118.2     106.1     590.1
  1632       1.9      27.1      39.8
  1904       1.3      53.6      49.9
  2176      83.6     136.6     735.5
  2448      49.7       1.0     611.1
  2720      42.4     101.8      24.2
  2992      50.4      66.5     250.0
  3264      50.1      28.4     191.2
  3536       2.3     112.9     143.9
  3808       4.0      37.6     194.2
  4080      65.3      35.9      67.3

   variant   instr  cyc med  cyc min  cyc max cyc mean  mite med  mite max  dsb med
  booltype  1807.0    330.1    327.1    332.1    329.8      49.7     118.2   1538.6  (n=16)
boolsimple  1807.0    330.1    328.6    358.0    332.6      53.7     252.4   1536.8  (n=16)
      base  1927.0    361.6    355.8    386.7    366.6     174.0     735.5   1498.7  (n=16)
```

### `lbr-default.txt`

```text
gpu-lock: GPU 7
start 2026-11-30T11:12:19+08:00 load 3.75 3.82 3.28 HIP_VISIBLE_DEVICES=7
== /tmp/intj-bis/d0 /tmp/intj-bis/home-d0
intj /tmp/intj-bis/d0/intj/__init__.py
module /tmp/intj-bis/home-d0/.triton/intj/06e9746f44d465fbd09068b71b6e92f880f40efbec355e103c5a432f50735324/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
lbr samples 4983 lost 0 period 250007
hot ranges in module: 24; hot 64B windows in intj_call: 113 (function spans 510 windows)
RANGES 12c30-12cb1 12cc5-12d0b 12dc8-12e3d 12f10-12f3f 12fc0-1302d 13040-1304e 1318e-13239 132bc-13368 13382-133a2 1342a-134d3 135d7-13681 1370d-137bc 1385f-13905 1391f-139cb 13b07-14bda 15099-150d5 15149-1517b 15447-1548e 15480-1548e 15480-154ed 154f3-154f9 15548-1556d 1ab70-1ac3a 1ac3f-1ac49
HOTWIN 12c00 12c40 12c80 12cc0 12d00 12dc0 12e00 12f00 12fc0 13000 13040 13180 131c0 13200 13280 132c0 13300 13340 13380 13400 13440 13480 134c0 135c0 13600 13640 13680 13700 13740 13780 13840 13880 138c0 13900 13940 13980 139c0 13b00 13b40 13b80 13bc0 13c00 13c40 13c80 13cc0 13d00 13d40 13d80 13dc0 13e00 13e40 13e80 13ec0 13f00 13f40 13f80 13fc0 14000 14040 14080 140c0 14100 14140 14180 141c0 14200 14240 14280 142c0 14300 14340 14380 143c0 14400 14440 14480 144c0 14500 14540 14580 145c0 14600 14640 14680 146c0 14700 14740 14780 147c0 14800 14840 14880 148c0 14900 14940 14980 149c0 14a00 14a40 14a80 14ac0 14b00 14b40 14b80 14bc0 15080 150c0 15140 15440 15480 154c0 15540 1ab40 1ab80 1abc0 1ac00 1ac40
== /tmp/intj-bis/t1 /tmp/intj-bis/home-t1
intj /tmp/intj-bis/t1/intj/__init__.py
module /tmp/intj-bis/home-t1/.triton/intj/e8830e46c4c54d2c0b67b377496115fb457dec1d32e74d63c945425852066d46/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
lbr samples 5032 lost 0 period 250007
hot ranges in module: 24; hot 64B windows in intj_call: 113 (function spans 510 windows)
RANGES 12c30-12cb1 12cc5-12d0b 12dc8-12e3d 12f10-12f3f 12fc0-1302d 13040-1304e 1318e-13239 132bc-13368 13382-133a2 1342a-134d3 135d7-13681 1370d-137bc 1385f-13905 1391f-139cb 13b07-14bda 15099-150d5 15149-1517b 15447-1548e 15480-1548e 15480-154ed 154f3-154f9 15548-1556d 1ab70-1ac3a 1ac3f-1ac49
HOTWIN 12c00 12c40 12c80 12cc0 12d00 12dc0 12e00 12f00 12fc0 13000 13040 13180 131c0 13200 13280 132c0 13300 13340 13380 13400 13440 13480 134c0 135c0 13600 13640 13680 13700 13740 13780 13840 13880 138c0 13900 13940 13980 139c0 13b00 13b40 13b80 13bc0 13c00 13c40 13c80 13cc0 13d00 13d40 13d80 13dc0 13e00 13e40 13e80 13ec0 13f00 13f40 13f80 13fc0 14000 14040 14080 140c0 14100 14140 14180 141c0 14200 14240 14280 142c0 14300 14340 14380 143c0 14400 14440 14480 144c0 14500 14540 14580 145c0 14600 14640 14680 146c0 14700 14740 14780 147c0 14800 14840 14880 148c0 14900 14940 14980 149c0 14a00 14a40 14a80 14ac0 14b00 14b40 14b80 14bc0 15080 150c0 15140 15440 15480 154c0 15540 1ab40 1ab80 1abc0 1ac00 1ac40
== /tmp/intj-bis/t2 /tmp/intj-bis/home-t2
intj /tmp/intj-bis/t2/intj/__init__.py
module /tmp/intj-bis/home-t2/.triton/intj/369a14c7ae355d7e8733360db0e48d5dd337eaa3a29fc31b668cf965a0217ec4/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xb0b0 size 0x7eeb (page offset 0xb0)
lbr samples 5028 lost 0 period 250007
hot ranges in module: 24; hot 64B windows in intj_call: 115 (function spans 509 windows)
RANGES b0b0-b131 b145-b18b b248-b2bd b390-b3bf b440-b4ad b4c0-b4ce b60e-b6b9 b73c-b7e8 b802-b822 b8aa-b953 ba57-bb01 bb8d-bc3c bcdf-bd85 bd9f-be4b bf87-d05b d4e9-d525 d599-d5cb d897-d8de d8d0-d8de d8d0-d93d d943-d949 d998-d9bd 12fa0-1306a 1306f-13079
HOTWIN b080 b0c0 b100 b140 b180 b240 b280 b380 b440 b480 b4c0 b600 b640 b680 b700 b740 b780 b7c0 b800 b880 b8c0 b900 b940 ba40 ba80 bac0 bb00 bb80 bbc0 bc00 bcc0 bd00 bd40 bd80 bdc0 be00 be40 bf80 bfc0 c000 c040 c080 c0c0 c100 c140 c180 c1c0 c200 c240 c280 c2c0 c300 c340 c380 c3c0 c400 c440 c480 c4c0 c500 c540 c580 c5c0 c600 c640 c680 c6c0 c700 c740 c780 c7c0 c800 c840 c880 c8c0 c900 c940 c980 c9c0 ca00 ca40 ca80 cac0 cb00 cb40 cb80 cbc0 cc00 cc40 cc80 ccc0 cd00 cd40 cd80 cdc0 ce00 ce40 ce80 cec0 cf00 cf40 cf80 cfc0 d000 d040 d4c0 d500 d580 d5c0 d880 d8c0 d900 d940 d980 12f80 12fc0 13000 13040
== /tmp/intj-bis/s /tmp/intj-bis/home-s
intj /tmp/intj-bis/s/intj/__init__.py
module /tmp/intj-bis/home-s/.triton/intj/4a50a838e7bf1dd1a8112931c20cf99b2a0f8ca3d0056f57a62272d094520103/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xaec0 size 0x7eeb (page offset 0xec0)
lbr samples 4993 lost 0 period 250007
hot ranges in module: 24; hot 64B windows in intj_call: 118 (function spans 508 windows)
RANGES aec0-af41 af55-af9b b058-b0cd b1a0-b1cf b250-b2bd b2d0-b2de b41e-b4c9 b54c-b5f8 b612-b632 b6ba-b763 b867-b911 b99d-ba4c baef-bb95 bbaf-bc5b bd97-ce6b d2f9-d335 d3a9-d3db d6a7-d6ee d6e0-d6ee d6e0-d74d d750-d756 d7a0-d7c5 12db0-12e73 12e78-12e82
HOTWIN aec0 af00 af40 af80 b040 b080 b0c0 b180 b1c0 b240 b280 b2c0 b400 b440 b480 b4c0 b540 b580 b5c0 b600 b680 b6c0 b700 b740 b840 b880 b8c0 b900 b980 b9c0 ba00 ba40 bac0 bb00 bb40 bb80 bbc0 bc00 bc40 bd80 bdc0 be00 be40 be80 bec0 bf00 bf40 bf80 bfc0 c000 c040 c080 c0c0 c100 c140 c180 c1c0 c200 c240 c280 c2c0 c300 c340 c380 c3c0 c400 c440 c480 c4c0 c500 c540 c580 c5c0 c600 c640 c680 c6c0 c700 c740 c780 c7c0 c800 c840 c880 c8c0 c900 c940 c980 c9c0 ca00 ca40 ca80 cac0 cb00 cb40 cb80 cbc0 cc00 cc40 cc80 ccc0 cd00 cd40 cd80 cdc0 ce00 ce40 d2c0 d300 d380 d3c0 d680 d6c0 d700 d740 d780 d7c0 12d80 12dc0 12e00 12e40 12e80
end 2026-11-30T11:13:13+08:00 load 3.46 3.73 3.27
```

### `sample-default.txt`

```text
gpu-lock: GPU 5
start 2026-11-30T11:09:56+08:00 load 2.83 3.86 3.20 HIP_VISIBLE_DEVICES=5
== /tmp/intj-bis/d0 /tmp/intj-bis/home-d0
intj /tmp/intj-bis/d0/intj/__init__.py
module /tmp/intj-bis/home-d0/.triton/intj/06e9746f44d465fbd09068b71b6e92f880f40efbec355e103c5a432f50735324/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
lbr samples 4981 lost 0 period 250007
hot ranges in module: 23; hot 64B windows in intj_call: 45 (function spans 510 windows)
RANGES 12c30-12cb1 12cc5-12d0b 12dc8-12e3d 12f10-12f3f 12fc0-1302d 13040-1304e 1318e-13239 132bc-13368 13382-133a2 1342a-134d3 135d7-13681 1370d-137bc 1385f-13905 1391f-139cb 15099-150d5 15149-1517b 15447-1548e 15480-1548e 15480-154ed 154f3-154f9 15548-1556d 1ab70-1ac3a 1ac3f-1ac49
HOTWIN 12c00 12c40 12c80 12cc0 12d00 12dc0 12e00 12f00 12fc0 13000 13040 13180 131c0 13200 13280 132c0 13300 13340 13380 13400 13440 13480 134c0 135c0 13600 13640 13680 13700 13740 13780 13840 13880 138c0 13900 13940 13980 139c0 15080 150c0 15140 15440 15480 154c0 15540 1ab40 1ab80 1abc0 1ac00 1ac40
== /tmp/intj-bis/t1 /tmp/intj-bis/home-t1
intj /tmp/intj-bis/t1/intj/__init__.py
module /tmp/intj-bis/home-t1/.triton/intj/e8830e46c4c54d2c0b67b377496115fb457dec1d32e74d63c945425852066d46/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
lbr samples 5013 lost 0 period 250007
hot ranges in module: 23; hot 64B windows in intj_call: 45 (function spans 510 windows)
RANGES 12c30-12cb1 12cc5-12d0b 12dc8-12e3d 12f10-12f3f 12fc0-1302d 13040-1304e 1318e-13239 132bc-13368 13382-133a2 1342a-134d3 135d7-13681 1370d-137bc 1385f-13905 1391f-139cb 15099-150d5 15149-1517b 15447-1548e 15480-1548e 15480-154ed 154f3-154f9 15548-1556d 1ab70-1ac3a 1ac3f-1ac49
HOTWIN 12c00 12c40 12c80 12cc0 12d00 12dc0 12e00 12f00 12fc0 13000 13040 13180 131c0 13200 13280 132c0 13300 13340 13380 13400 13440 13480 134c0 135c0 13600 13640 13680 13700 13740 13780 13840 13880 138c0 13900 13940 13980 139c0 15080 150c0 15140 15440 15480 154c0 15540 1ab40 1ab80 1abc0 1ac00 1ac40
== /tmp/intj-bis/t2 /tmp/intj-bis/home-t2
intj /tmp/intj-bis/t2/intj/__init__.py
module /tmp/intj-bis/home-t2/.triton/intj/369a14c7ae355d7e8733360db0e48d5dd337eaa3a29fc31b668cf965a0217ec4/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xb0b0 size 0x7eeb (page offset 0xb0)
lbr samples 5022 lost 0 period 250007
hot ranges in module: 23; hot 64B windows in intj_call: 47 (function spans 509 windows)
RANGES b0b0-b131 b145-b18b b248-b2bd b390-b3bf b440-b4ad b4c0-b4ce b60e-b6b9 b73c-b7e8 b802-b822 b8aa-b953 ba57-bb01 bb8d-bc3c bcdf-bd85 bd9f-be4b d4e9-d525 d599-d5cb d897-d8de d8d0-d8de d8d0-d93d d943-d949 d998-d9bd 12fa0-1306a 1306f-13079
HOTWIN b080 b0c0 b100 b140 b180 b240 b280 b380 b440 b480 b4c0 b600 b640 b680 b700 b740 b780 b7c0 b800 b880 b8c0 b900 b940 ba40 ba80 bac0 bb00 bb80 bbc0 bc00 bcc0 bd00 bd40 bd80 bdc0 be00 be40 d4c0 d500 d580 d5c0 d880 d8c0 d900 d940 d980 12f80 12fc0 13000 13040
== /tmp/intj-bis/s /tmp/intj-bis/home-s
intj /tmp/intj-bis/s/intj/__init__.py
module /tmp/intj-bis/home-s/.triton/intj/4a50a838e7bf1dd1a8112931c20cf99b2a0f8ca3d0056f57a62272d094520103/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xaec0 size 0x7eeb (page offset 0xec0)
lbr samples 5028 lost 0 period 250007
hot ranges in module: 23; hot 64B windows in intj_call: 50 (function spans 508 windows)
RANGES aec0-af41 af55-af9b b058-b0cd b1a0-b1cf b250-b2bd b2d0-b2de b41e-b4c9 b54c-b5f8 b612-b632 b6ba-b763 b867-b911 b99d-ba4c baef-bb95 bbaf-bc5b d2f9-d335 d3a9-d3db d6a7-d6ee d6e0-d6ee d6e0-d74d d750-d756 d7a0-d7c5 12db0-12e73 12e78-12e82
HOTWIN aec0 af00 af40 af80 b040 b080 b0c0 b180 b1c0 b240 b280 b2c0 b400 b440 b480 b4c0 b540 b580 b5c0 b600 b680 b6c0 b700 b740 b840 b880 b8c0 b900 b980 b9c0 ba00 ba40 bac0 bb00 bb40 bb80 bbc0 bc00 bc40 d2c0 d300 d380 d3c0 d680 d6c0 d700 d740 d780 d7c0 12d80 12dc0 12e00 12e40 12e80
end 2026-11-30T11:10:49+08:00 load 2.97 3.74 3.19
start 2026-11-30T11:10:49+08:00 load 2.97 3.74 3.19 HIP_VISIBLE_DEVICES=5
== /tmp/intj-bis/d0 /tmp/intj-bis/home-d0
intj /tmp/intj-bis/d0/intj/__init__.py
module /tmp/intj-bis/home-d0/.triton/intj/06e9746f44d465fbd09068b71b6e92f880f40efbec355e103c5a432f50735324/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
mite samples 1434 lost 0 period 3000017 -> MITE uops/call ~ 72
  in intj_call 95.8%; elsewhere: python3.12 4.2%
MITEWIN 12c40:1 13200:1 13340:1 13480:2 134c0:2 135c0:1 13600:1 13640:3 13700:1 13740:1 13780:1 13840:1 13880:3 138c0:4 13900:1 13940:4 13980:7 139c0:1 13b40:3 13b80:8 13bc0:8 13c00:5 13c40:9 13c80:3 13cc0:7 13d00:11 13d40:3 13d80:13 13dc0:5 13e00:6 13e40:19 13e80:14 13ec0:2 13f00:16 13f40:8 13f80:12 13fc0:24 14000:11 14040:18 14080:26 140c0:12 14100:23 14140:19 14180:14 141c0:32 14200:19 14240:13 14280:41 142c0:25 14300:14 14340:21 14380:20 143c0:27 14400:45 14440:16 14480:33 144c0:38 14500:12 14540:33 14580:11 145c0:21 14600:48 14640:10 14680:20 146c0:40 14700:27 14740:13 14780:51 147c0:8 14800:22 14840:29 14880:9 148c0:44 14900:28 14940:22 14980:83 149c0:40 14a00:25 14a40:49 14a80:30 14ac0:11 14b00:7 15480:1 154c0:1
== /tmp/intj-bis/t1 /tmp/intj-bis/home-t1
intj /tmp/intj-bis/t1/intj/__init__.py
module /tmp/intj-bis/home-t1/.triton/intj/e8830e46c4c54d2c0b67b377496115fb457dec1d32e74d63c945425852066d46/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0x12c30 size 0x7f3d (page offset 0xc30)
mite samples 1740 lost 0 period 3000017 -> MITE uops/call ~ 87
  in intj_call 95.2%; elsewhere: python3.12 4.7%, _ZL16intj_bound_entryP7_objectPKS0_l 0.1%
MITEWIN 12cc0:2 13000:1 131c0:1 132c0:2 13300:1 13340:2 13440:2 13480:2 134c0:1 135c0:3 13600:2 13640:3 13700:3 13780:1 13880:5 138c0:4 13900:4 13940:1 13980:16 139c0:1 13b00:9 13b40:6 13b80:10 13bc0:6 13c00:10 13c40:10 13c80:4 13cc0:12 13d00:13 13d40:7 13d80:28 13dc0:11 13e00:8 13e40:18 13e80:14 13ec0:12 13f00:25 13f40:3 13f80:17 13fc0:32 14000:21 14040:22 14080:24 140c0:16 14100:33 14140:27 14180:14 141c0:40 14200:25 14240:18 14280:56 142c0:23 14300:8 14340:25 14380:23 143c0:25 14400:65 14440:11 14480:33 144c0:43 14500:11 14540:38 14580:18 145c0:26 14600:44 14640:16 14680:21 146c0:42 14700:17 14740:10 14780:68 147c0:17 14800:34 14840:46 14880:17 148c0:35 14900:19 14940:21 14980:91 149c0:43 14a00:33 14a40:70 14a80:31 14ac0:13 14b00:8 14bc0:1 15480:1 154c0:2
== /tmp/intj-bis/t2 /tmp/intj-bis/home-t2
intj /tmp/intj-bis/t2/intj/__init__.py
module /tmp/intj-bis/home-t2/.triton/intj/369a14c7ae355d7e8733360db0e48d5dd337eaa3a29fc31b668cf965a0217ec4/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xb0b0 size 0x7eeb (page offset 0xb0)
mite samples 9708 lost 0 period 3000017 -> MITE uops/call ~ 485
  in intj_call 95.9%; elsewhere: python3.12 4.0%, _ZL16intj_bound_entryP7_objectPKS0_l 0.0%
MITEWIN b080:1 b140:1 b600:1 b680:3 b740:3 b7c0:3 b900:2 ba40:1 bac0:5 bb00:6 bb80:8 bbc0:15 bc00:47 bcc0:15 bd00:61 bd40:129 bd80:60 bdc0:49 be00:88 be40:15 bf80:34 bfc0:65 c000:136 c040:31 c080:68 c0c0:97 c100:24 c140:57 c180:82 c1c0:37 c200:119 c240:52 c280:38 c2c0:124 c300:79 c340:35 c380:128 c3c0:34 c400:78 c440:141 c480:44 c4c0:81 c500:165 c540:78 c580:176 c5c0:156 c600:106 c640:198 c680:127 c6c0:78 c700:225 c740:160 c780:83 c7c0:165 c800:95 c840:176 c880:257 c8c0:65 c900:174 c940:214 c980:58 c9c0:195 ca00:118 ca40:125 ca80:314 cac0:58 cb00:92 cb40:259 cb80:130 cbc0:71 cc00:313 cc40:61 cc80:146 ccc0:254 cd00:81 cd40:309 cd80:255 cdc0:160 ce00:474 ce40:296 ce80:160 cec0:349 cf00:144 cf40:60 cf80:27 cfc0:1 d8c0:4 d900:3 d940:2
== /tmp/intj-bis/s /tmp/intj-bis/home-s
intj /tmp/intj-bis/s/intj/__init__.py
module /tmp/intj-bis/home-s/.triton/intj/4a50a838e7bf1dd1a8112931c20cf99b2a0f8ca3d0056f57a62272d094520103/args_32/noop.cpython-312-x86_64-linux-gnu.so
intj_call _ZL9intj_callP10intj_statelmPKP7_objectlP19intj_launcher_stateS2_.isra.0 at 0xaec0 size 0x7eeb (page offset 0xec0)
mite samples 2430 lost 0 period 3000017 -> MITE uops/call ~ 122
  in intj_call 98.4%; elsewhere: python3.12 1.6%, _ZL16intj_bound_entryP7_objectPKS0_l 0.0%
MITEWIN b1c0:2 b400:1 b580:1 b5c0:1 b8c0:2 b900:1 b980:1 b9c0:2 ba00:1 ba40:2 bac0:2 bb00:1 bb40:4 bb80:4 bbc0:5 bc00:7 bc40:13 bd80:12 bdc0:16 be00:34 be40:23 be80:11 bec0:44 bf00:10 bf40:17 bf80:37 bfc0:17 c000:26 c040:27 c080:17 c0c0:40 c100:31 c140:13 c180:34 c1c0:32 c200:14 c240:62 c280:20 c2c0:30 c300:52 c340:13 c380:27 c3c0:49 c400:19 c440:27 c480:31 c4c0:16 c500:63 c540:32 c580:31 c5c0:44 c600:16 c640:43 c680:72 c6c0:9 c700:28 c740:58 c780:16 c7c0:33 c800:60 c840:22 c880:76 c8c0:48 c900:21 c940:62 c980:34 c9c0:33 ca00:53 ca40:42 ca80:27 cac0:55 cb00:20 cb40:40 cb80:66 cbc0:43 cc00:67 cc40:100 cc80:16 ccc0:78 cd00:84 cd40:18 cd80:20 cdc0:3 ce00:1 d680:1 d6c0:5
end 2026-11-30T11:12:06+08:00 load 4.06 3.88 3.29
```

`semantic-s0.txt` and `semantic-s1.txt` (the bool-test check, 84 cases) differ only in their first line, the `intj` path each imported.

## Patches

The chosen one, as measured on `s2` (`9aaef09` carries the same flag with a longer comment):

```diff
diff --git a/intj/render/build.py b/intj/render/build.py
index 9bc40f4..f346b61 100644
--- a/intj/render/build.py
+++ b/intj/render/build.py
@@ -363,6 +363,10 @@ def digest_flags(key: RenderKey) -> dict[str, Any]:
             # this wins.  torch >= 2.14 needs c++20 to compile warning-clean.
             "-std=c++20",
             "-fvisibility=hidden",
+            # Blocks in source order, not GCC's default trace layout: that layout
+            # gave the 32-argument decode a 4.3 KB fall-through run with no taken
+            # branch, which the legacy decoder delivered after any uop-cache miss.
+            "-freorder-blocks-algorithm=simple",
             _headers_flag(key),
             f"-D_GLIBCXX_USE_CXX11_ABI={key.cxx_abi}",
             *(f"-Wl,-rpath,{d}" for d in libs),
```

The bool-test rewrite, measured but not chosen:

```diff
diff --git a/intj/render/entry.c.jinja b/intj/render/entry.c.jinja
index a7762a2..e820911 100644
--- a/intj/render/entry.c.jinja
+++ b/intj/render/entry.c.jinja
@@ -187,7 +187,7 @@ INTJ_B_PTR({% if t.dtype is not none %}st->torch.abi.dtype_index[{{ t.dtype }}]{
       code = INTJ_B_PTR(index, ((uintptr_t)pointer & 15u) == 0,
                         {{ spec_pointer_range }} && storage_nbytes <= 2147483647LL);
       vals[np++] = (uint64_t)(uintptr_t)pointer;
-    } else if (o == Py_True || o == Py_False) {
+    } else if (Py_IS_TYPE(o, &PyBool_Type)) { /* exactly Py_True or Py_False */
       code = INTJ_B_U1;
       vals[np++] = (uint64_t)(o == Py_True);
     } else if (PyLong_CheckExact(o)) {
@@ -232,7 +232,7 @@ INTJ_B_PTR({% if t.dtype is not none %}st->torch.abi.dtype_index[{{ t.dtype }}]{
     PyObject *o = args[{{ p.call_index }}];
     uint32_t code;
     uint64_t bits = 0;
-    if (o == Py_True || o == Py_False) {
+    if (Py_IS_TYPE(o, &PyBool_Type)) { /* exactly Py_True or Py_False */
       code = INTJ_B_CX_BOOL;
       bits = (uint64_t)(o == Py_True);
     } else if (PyLong_CheckExact(o)) {
```

## Scripts

From the investigation directory `/tmp/intj-t8fix/scripts`. `cvar.py`'s `main()` is invalid (see its docstring); only its transforms were used, through `layout_build.py`.

`layout_build.py`:

```python
"""r13_layout_build.py plus a record of each full compiler command.

Run from an export's root with PYTHONPATH set to it and a fresh TRITON_HOME.
Builds the 4/16/32-argument noop launchers; flags in R13_EXTRA are appended to
the compiler command (below intj's digest).  Writes $TRITON_HOME/cmds.json:
{count: [argv...]} with the source path replaced by @SRC@ and output by @OUT@.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import tempfile

import triton  # noqa: F401

import intj
from intj import make_launcher

_extra = os.environ.get("R13_EXTRA", "").split()
_transform = os.environ.get("R13_TRANSFORM", "")
_check_call = subprocess.check_call
_cmds = []
if _transform:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cvar


def _apply(cmd):
    """Rewrites the noop source Triton wrote, before compiling it (keeps Triton's key)."""
    for a in cmd:
        if a.endswith(("noop.cpp", "noop.c")) and _transform:
            src = open(a).read()
            for t in _transform.split("+"):
                src = getattr(cvar, t)(src)
            open(a, "w").write(src)
            print("transformed", a, _transform)


def _patched(cmd, *args, **kwargs):
    if isinstance(cmd, list) and cmd and cmd[0].endswith(("g++", "c++", "clang++", "gcc", "cc")):
        cmd = cmd + _extra
        _apply(cmd)
        _cmds.append(list(cmd))
    return _check_call(cmd, *args, **kwargs)


subprocess.check_call = _patched
print("intj", intj.__file__)
record = {}
with tempfile.TemporaryDirectory() as tmp:
    for count in (4, 16, 32):
        path = pathlib.Path(tmp) / f"args_{count}.py"
        names = ", ".join(f"x{i}" for i in range(count))
        path.write_text(f"import triton\n\n@triton.jit\ndef noop({names}):\n    pass\n")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        n0 = len(_cmds)
        launcher = make_launcher(module.noop, no_gpu=True)
        launcher(*((0, 0, (1,)) + (17,) * count))
        mods = [c for c in _cmds[n0:] if any(a.endswith(("noop.cpp", "noop.c")) for a in c)]
        if mods:
            c = mods[-1]
            src = next(a for a in c if a.endswith(("noop.cpp", "noop.c")))
            out = c[c.index("-o") + 1]
            record[count] = [("@SRC@" if a == src else "@OUT@" if a == out else a) for a in c]
home = os.environ["TRITON_HOME"]
with open(os.path.join(home, "cmds.json"), "w") as f:
    json.dump(record, f, indent=1)
print("recorded", sorted(record))
```

`cvar.py`:

```python
"""Source transforms of a rendered noop module (base, jmp, cold, booltype), used by
layout_build.py via R13_TRANSFORM.

DO NOT use main() below: it overwrites the .so in the copied home's intj digest
directory, but each process computes a different digest (the kernel file lives in a
temp dir), re-renders, and Triton's compile cache serves the unmodified object.  The
first variant run (logs/INVALID-fe-variants-0-wrong-module.txt) measured that object.

Old usage: cvar.py BASE_HOME OUT_HOME TRANSFORM PAD [EXTRA_FLAGS...]
Copies BASE_HOME (which has cmds.json from layout_build.py), applies TRANSFORM
(a function in this file) to the rendered args_32 noop.cpp, compiles it with the
recorded command plus `-include pad_PAD.h` (PAD > 0) and EXTRA_FLAGS, and installs
it over the copy's args_32 module (intj loads an existing .so as-is).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

PADS = "/tmp/intj-t8fix/pads"


def base(src):
    return src


def jmp(src):
    # diagnostic: a taken branch at the end of every auto-decoded argument
    pat = re.compile(r"(key_part_\d+ \|=\n\s+\(uint32_t\)\(uint8_t\)\(code\)[^;]*;\n)(  \})")
    out, n = pat.subn(lambda m: m.group(1) + '    __asm__ volatile("jmp 1f\\n1:");\n' + m.group(2), src)
    assert n > 0, n
    return out


COLD_HELPERS = r'''
__attribute__((cold, noinline)) static int intj_raise_note(const char *pname) {
  intj_note_param(pname);
  return -1;
}
__attribute__((cold, noinline)) static int intj_raise_dtype(const char *pname, int dtype) {
  PyErr_Format(PyExc_RuntimeError,
               "intj: tensor argument '%s' has dtype code %d, which triton does not take",
               pname, dtype);
  return -1;
}
__attribute__((cold, noinline)) static int intj_raise_too_big(const char *pname) {
  PyErr_Format(PyExc_OverflowError, "intj: integer argument '%s' is too large", pname);
  return -1;
}
__attribute__((cold, noinline)) static int intj_raise_unsupported(const char *pname, PyObject *o) {
  PyErr_Format(PyExc_TypeError,
               "intj: unsupported argument '%s' of type %s; pass a "
               "scalar int, float, bool or None",
               pname, Py_TYPE(o)->tp_name);
  return -1;
}
'''


def cold(src):
    marker = "/* The launch and diagnostic entry points use exactly the same packing path. */"
    assert marker in src
    src = src.replace(marker, COLD_HELPERS + "\n" + marker, 1)
    n_total = 0
    src, n = re.subn(r"intj_note_param\((intj_param_names\[\d+\])\);\n(\s+)return -1;",
                     r"return intj_raise_note(\1);", src)
    n_total += n
    src, n = re.subn(r'PyErr_Format\(PyExc_RuntimeError,\n\s+"intj: tensor argument \'%s\' has dtype code %d, which triton does not take",\n\s+(intj_param_names\[\d+\]), \(int\)dtype\);\n\s+return -1;',
                     r"return intj_raise_dtype(\1, (int)dtype);", src)
    n_total += n
    src, n = re.subn(r'PyErr_Format\(PyExc_OverflowError, "intj: integer argument \'%s\' is too large",\n\s+(intj_param_names\[\d+\])\);\n\s+return -1;',
                     r"return intj_raise_too_big(\1);", src)
    n_total += n
    src, n = re.subn(r'PyErr_Format\(PyExc_TypeError,\n\s+"intj: unsupported argument \'%s\' of type %s; pass a "\n\s+"scalar int, float, bool or None",\n\s+(intj_param_names\[\d+\]), Py_TYPE\(o\)->tp_name\);\n\s+return -1;',
                     r"return intj_raise_unsupported(\1, o);", src)
    n_total += n
    print("cold: replaced", n_total)
    return src


def booltype(src):
    src, n = re.subn(r"\} else if \(o == Py_True \|\| o == Py_False\) \{\n(\s+)code = INTJ_B_U1;",
                     r"} else if (Py_IS_TYPE(o, &PyBool_Type)) {\n\1code = INTJ_B_U1;", src)
    print("booltype: replaced", n)
    return src


def main():
    base_home, out_home, transform, pad = sys.argv[1:5]
    extra = sys.argv[5:]
    if os.path.exists(out_home):
        shutil.rmtree(out_home)
    shutil.copytree(base_home, out_home, symlinks=True)
    cmd = json.load(open(os.path.join(base_home, "cmds.json")))["32"]
    d = glob.glob(os.path.join(out_home, ".triton/intj/*/args_32"))[0]
    src_path = os.path.join(d, "noop.cpp")
    so_path = glob.glob(os.path.join(d, "noop.cpython*.so"))[0]
    src = open(src_path).read()
    for t in transform.split("+"):
        src = globals()[t](src)
    vdir = os.path.join(out_home, "variant")
    os.makedirs(vdir, exist_ok=True)
    vsrc = os.path.join(vdir, "noop.cpp")
    open(vsrc, "w").write(src)
    vso = os.path.join(vdir, "noop.so")
    argv = [vsrc if a == "@SRC@" else vso if a == "@OUT@" else a for a in cmd]
    if int(pad):
        argv += ["-include", f"{PADS}/pad_{pad}.h"]
    argv += extra
    subprocess.check_call(argv)
    shutil.copyfile(vso, so_path)
    open(os.path.join(out_home, "variant", "argv.txt"), "w").write(" ".join(argv) + "\n")
    print(out_home, "ok")


if __name__ == "__main__":
    main()
```

`vbuild.sh`:

```bash
#!/usr/bin/env bash
# vbuild.sh TREE NAME TRANSFORM PAD [EXTRA...]: fresh TRITON_HOME /tmp/intj-t8fix/var/home-NAME-PAD
# built from TREE with layout_build.py; TRANSFORM ("" or cvar.py names joined by +) rewrites
# each noop source before compiling; PAD > 0 appends -include pad_PAD.h.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
S=/tmp/intj-t8fix/scripts
tree=$1 name=$2 transform=$3 pad=$4; shift 4
home=${VAR:-/tmp/intj-t8fix/var}/home-$name-$pad
extra="$*"
[ "$pad" != 0 ] && extra="$extra -include /tmp/intj-t8fix/pads/pad_$pad.h"
rm -rf "$home"; mkdir -p "$home"
(cd $tree && R13_TRANSFORM="$transform" R13_EXTRA="$extra" TRITON_HOME=$home PYTHONPATH=$PWD \
  $V/bin/python $S/layout_build.py > $home.log 2>&1)
echo "$name $pad exit $?"
```

`vsweep_build.sh`:

```bash
#!/usr/bin/env bash
# vsweep_build.sh TREE NAME TRANSFORM [EXTRA...]: builds NAME at the 16 placements N = 272k, unlocked, 8 at a time.
S=/tmp/intj-t8fix/scripts
tree=$1 name=$2 transform=$3; shift 3
i=0
for k in $(seq 0 15); do
  $S/vbuild.sh $tree $name "$transform" $((272 * k)) "$@" &
  i=$((i + 1)); (( i % 8 == 0 )) && wait
done
wait
```

`fe_run.sh`:

```bash
#!/usr/bin/env bash
# fe_run.sh ROUNDS tree:home[:label] ... ; front-end counters for 32 repeat on CPU 0 (r13_counters.py).
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
EV=${EV:-idq_dsb_uops,idq_mite_uops}
rounds=$1; shift
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
for r in $(seq 1 $rounds); do
  for th in "$@"; do
    IFS=: read -r tree home label <<<"$th"
    echo "== round $r ${label:-$home}"
    (cd $tree && TRITON_HOME=$home PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_counters.py 32 repeat $EV 2>&1)
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`fe_sweep.sh`:

```bash
#!/usr/bin/env bash
# fe_sweep.sh OUT VARIANT... : front-end counters (MITE, DSB) for 32 repeat at the 16 placements,
# variant order rotated per placement. VARIANT d0 uses /tmp/intj-lay2/home-d0-N with /tmp/intj-bis/d0.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
out=$1; shift; vars=("$@"); n=${#vars[@]}
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
j=0
for k in $(seq 0 15); do
  N=$((272 * k))
  for i in $(seq 0 $((n - 1))); do
    v=${vars[$(( (i + j) % n ))]}
    if [ "$v" = d0 ]; then tree=/tmp/intj-bis/d0 home=/tmp/intj-lay2/home-d0-$N
    else tree=${TREE:-/tmp/intj-t8fix/s0} home=/tmp/intj-t8fix/var/home-$v-$N; fi
    echo "== $v $N"
    (cd $tree && TRITON_HOME=$home PYTHONPATH=$PWD taskset -c 0 $V/bin/python $W/r13_counters.py 32 repeat idq_dsb_uops,idq_mite_uops 2>&1)
  done
  j=$((j + 1))
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`fe_sweep_summary.py`:

```python
"""Summarizes fe_sweep.sh logs: per variant and placement, cycles (lower of the two
event runs), instructions, MITE and DSB uops per call; then median/min/max over placements."""
import collections
import re
import statistics
import sys

data = collections.defaultdict(dict)
cur = None
for path in sys.argv[1:]:
    for line in open(path):
        m = re.match(r"== (\S+) (\d+)$", line.strip())
        if m:
            cur = (m.group(1), int(m.group(2)))
            data[cur[0]].setdefault(cur[1], {})
            continue
        m = re.match(r"\s*(\w+)\s+([-\d.]+)\s+instr\s+([\d.]+) cycles\s+([\d.]+)", line)
        if m and cur:
            d = data[cur[0]][cur[1]]
            d[m.group(1)] = float(m.group(2))
            d["instr"] = float(m.group(3))
            d["cycles"] = min(d.get("cycles", 1e9), float(m.group(4)))
pads = sorted({p for v in data.values() for p in v})
names = list(data)
print("cycles per call (lower of 2 runs) by placement")
print("     N " + " ".join(f"{n:>9}" for n in names))
for p in pads:
    print(f"{p:6d} " + " ".join(f"{data[n].get(p, {}).get('cycles', float('nan')):9.1f}" for n in names))
print("MITE uops per call by placement")
for p in pads:
    print(f"{p:6d} " + " ".join(f"{data[n].get(p, {}).get('idq_mite_uops', float('nan')):9.1f}" for n in names))
print()
print(f"{'variant':>10} {'instr':>7} {'cyc med':>8} {'cyc min':>8} {'cyc max':>8} {'cyc mean':>8} {'mite med':>9} {'mite max':>9} {'dsb med':>8}")
for n in names:
    c = [data[n][p]["cycles"] for p in data[n] if "cycles" in data[n][p]]
    mi = [data[n][p]["idq_mite_uops"] for p in data[n] if "idq_mite_uops" in data[n][p]]
    ds = [data[n][p]["idq_dsb_uops"] for p in data[n] if "idq_dsb_uops" in data[n][p]]
    ins = statistics.median(data[n][p]["instr"] for p in data[n] if "instr" in data[n][p])
    if c:
        print(f"{n:>10} {ins:7.1f} {statistics.median(c):8.1f} {min(c):8.1f} {max(c):8.1f} {statistics.mean(c):8.1f} "
              f"{statistics.median(mi):9.1f} {max(mi):9.1f} {statistics.median(ds):8.1f}  (n={len(c)})")
```

`measure_default.sh`:

```bash
#!/usr/bin/env bash
# measure_default.sh MODE OUTDIR ROUNDS ARGS...: times bench_launch.py MODE for d0, s0, s1 default builds
# (homes /tmp/intj-t8fix/var/home-<side>-0), side order rotated per round, on CPU 0, under the caller's lock.
# MODE readme runs one discarded warm-up round first.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
S=/tmp/intj-t8fix/scripts
mode=$1 out=$2 rounds=$3; shift 3
mkdir -p $out
declare -A TREE=([d0]=/tmp/intj-bis/d0 [s0]=/tmp/intj-t8fix/s0 [s1]=/tmp/intj-t8fix/s1 [s2]=/tmp/intj-t8fix/s2)
read -r A B C <<<"${SIDES:-d0 s0 s1}"
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
orders=("$A $B $C" "$C $A $B" "$B $C $A" "$A $C $B" "$B $A $C" "$C $B $A")
first=1; [ "$mode" = readme ] && first=0
for round in $(seq $first $rounds); do
  for side in ${orders[$(( (round + 5) % 6 ))]}; do
    cd ${TREE[$side]}
    TRITON_HOME=${VAR:-/tmp/intj-t8fix/var}/home-$side-0 PYTHONPATH=$PWD taskset -c 0 \
      $V/bin/python $S/driver.py --$mode "$@" > $out/$side-$round.txt 2>&1
    echo "$round $side exit $? $(grep -E '^ +32 +repeat|grid=\(1,\)' $out/$side-$round.txt | head -1)"
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`default_compare.py`:

```python
"""Compares default-build runs from measure_default.sh.

Usage: default_compare.py MODE OUTDIR   (MODE last-key or readme)
Per side and row: the median over rounds (>= 1) of each process's median batch (RAW,
full precision). Deltas against d0 with the band B = 2 % of d0 above 100 ns, else 2 ns.
Checks provenance: each process imported its export's intj.
"""

import collections
import glob
import json
import os
import re
import statistics
import sys

ROWS = {
    "last-key": ["4 repeat", "4 alternate", "16 repeat", "16 alternate", "32 repeat", "32 alternate"],
    "readme": ["decode static_compile", "triton grid=(1,)", "intj grid=(1,)", "triton grid=(0,)", "intj grid=(0,)"],
}
# develop's --readme times three torch access modes' _C_spec_key first; simplified keeps one,
# compared with develop's static_compile (as r12_ab_compare.py does).
D0_README = ["decode runtime_shim", "decode static_compile", "decode interpreter",
             "triton grid=(1,)", "intj grid=(1,)", "triton grid=(0,)", "intj grid=(0,)"]
INTJ = {
    "d0": "intj /tmp/intj-bis/d0/intj/__init__.py",
    "s0": "intj /tmp/intj-t8fix/s0/intj/__init__.py",
    "s1": "intj /tmp/intj-t8fix/s1/intj/__init__.py",
    "s2": "intj /tmp/intj-t8fix/s2/intj/__init__.py",
}
mode, out = sys.argv[1], sys.argv[2]
rows = ROWS[mode]
data = collections.defaultdict(dict)
build = collections.defaultdict(dict)
problems = []
for path in sorted(glob.glob(os.path.join(out, "*.txt"))):
    side, rnd = re.match(r"(\w+)-(\d+)\.txt", os.path.basename(path)).groups()
    if int(rnd) == 0:
        continue  # warm-up round
    text = open(path).read()
    raw = json.loads(re.search(r"^RAW (.*)$", text, re.M).group(1))
    meds = [statistics.median(r) for r in raw]
    if mode == "readme" and side == "d0":
        meds = [meds[D0_README.index(label)] for label in rows]
    data[side][int(rnd)] = meds
    if INTJ[side] not in text:
        problems.append(f"{path}: wrong intj")
    m = re.search(r"^\s*(?:static_compile)?\s*[\d.]+\s+([\d.]+)\s*$", text.split("build s")[-1], re.M) if mode == "readme" else None
    if m:
        build[side][int(rnd)] = float(m.group(1))
print(f"processes {sum(len(v) for v in data.values())}, provenance problems {len(problems)}")
for p in problems:
    print("  ", p)
sides = [s for s in ("d0", "s0", "s1", "s2") if s in data]
print(f"{'row':>22} " + " ".join(f"{s:>9}" for s in sides) + "   per-round medians")
for i, row in enumerate(rows):
    med = {s: statistics.median(data[s][r][i] for r in data[s]) for s in sides}
    base = med["d0"]
    band = 0.02 * base if base > 100 else 2.0
    deltas = "  ".join(f"{s}-d0 {med[s] - base:+.2f}" for s in sides if s != "d0")
    per = "; ".join(f"{s}: " + ",".join(f"{data[s][r][i]:.2f}" for r in sorted(data[s])) for s in sides)
    print(f"{row:>22} " + " ".join(f"{med[s]:9.2f}" for s in sides) + f"   {deltas}  (B {band:.2f})   [{per}]")
if build:
    print("build s: " + "; ".join(f"{s}: " + ",".join(f"{build[s][r]:.2f}" for r in sorted(build[s])) for s in sides))
```

`pad_measure.sh`:

```bash
#!/usr/bin/env bash
# pad_measure.sh OUTDIR SIDE_A SIDE_B: times --last-key for two sides at the 16 page-wide placements,
# 3 rounds, under the caller's lock (r13_pad_measure2.sh adapted to /tmp/intj-t8fix/var homes).
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
S=/tmp/intj-t8fix/scripts
O=$1 A=$2 B=$3; mkdir -p $O
declare -A TREE=([d0]=/tmp/intj-bis/d0 [s0]=/tmp/intj-t8fix/s0 [s1]=/tmp/intj-t8fix/s1 [s2]=/tmp/intj-t8fix/s2)
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
k=0
for round in 1 2 3; do
  case $round in
    1) pads="0 272 544 816 1088 1360 1632 1904 2176 2448 2720 2992 3264 3536 3808 4080" ;;
    2) pads="4080 3808 3536 3264 2992 2720 2448 2176 1904 1632 1360 1088 816 544 272 0" ;;
    3) pads="0 544 1088 1632 2176 2720 3264 3808 272 816 1360 1904 2448 2992 3536 4080" ;;
  esac
  for pad in $pads; do
    if (( k % 2 )); then sides="$B $A"; else sides="$A $B"; fi
    k=$((k + 1))
    for side in $sides; do
      cd ${TREE[$side]}
      TRITON_HOME=${VAR:-/tmp/intj-t8fix/var}/home-$side-$pad PYTHONPATH=$PWD taskset -c 0 \
        $V/bin/python $S/driver.py --last-key --iters 100000 --batches 9 \
        > $O/$side-$pad-$round.txt 2>&1
      echo "$round $pad $side exit $? $(grep -E '^ +32 +repeat' $O/$side-$pad-$round.txt)"
    done
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`pad_verify.sh`:

```bash
#!/usr/bin/env bash
# pad_verify.sh SIDE...: checks each padded 32-argument module of ${VAR:-/tmp/intj-t8fix/var}/home-SIDE-N
# against its N = 0 build (r13_pad_verify.sh adapted): shifts of the non-.cold .text functions.
so32() { find "$1/.triton/intj" -path '*args_32/noop*.so'; }
syms() { nm -n --defined-only "$1" | awk '$2 ~ /^[tT]$/ && $3 !~ /\.cold$/ {print $3, $1}' | sort; }
for side in "$@"; do
  base=$(so32 ${VAR:-/tmp/intj-t8fix/var}/home-$side-0)
  echo "$side N=0 sha $(sha256sum < "$base" | cut -c1-16) intj_call at $(nm "$base" | awk '/intj_call.*isra.0$/ {print $1}')"
  for k in $(seq 1 15); do
    pad=$((272 * k)); so=$(so32 ${VAR:-/tmp/intj-t8fix/var}/home-$side-$pad)
    shifts=$(join <(syms "$base") <(syms "$so") | awk '{print strtonum("0x"$3)-strtonum("0x"$2)}' | sort -u | tr '\n' ' ')
    echo "$side N=$pad shifts={ $shifts} $(join <(syms "$base") <(syms "$so") | wc -l) syms sha $(sha256sum < "$so" | cut -c1-16)"
  done
done
```

`pad_compare.py`:

```python
"""Compares placement runs (r13_pad_compare.py adapted): per-placement medians, D and B.

Usage: pad_compare.py OUTDIR VERIFY.txt SIDE_A SIDE_B
Reads OUTDIR/<side>-<pad>-<round>.txt. Checks each process mapped the 32-argument
module the verify listing names for that home and imported its export's intj, then
prints, per row, each placement's 3-round medians, the deltas, and D against B, where
D = median over placements(SIDE_B) - median over placements(SIDE_A), B = 2 % of A's
value above 100 ns, else 2 ns.
"""

import collections
import glob
import json
import os
import re
import statistics
import sys

ROWS = ["4 repeat", "4 alternate", "16 repeat", "16 alternate", "32 repeat", "32 alternate"]
INTJ = {
    "d0": "intj /tmp/intj-bis/d0/intj/__init__.py",
    "s0": "intj /tmp/intj-t8fix/s0/intj/__init__.py",
    "s1": "intj /tmp/intj-t8fix/s1/intj/__init__.py",
    "s2": "intj /tmp/intj-t8fix/s2/intj/__init__.py",
}
out, verify, A, B = sys.argv[1:5]
want = {}
for line in open(verify):
    m = re.match(r"(\S+) N=(\d+) .*sha ([0-9a-f]{16})", line.strip())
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
    if INTJ[side] not in text:
        problems.append(f"{path}: wrong intj")
print(f"processes {sum(len(v) for v in data.values())}, provenance problems {len(problems)}")
for p in problems:
    print("  ", p)
pads = sorted({p for _, p in data})
for i, row in enumerate(ROWS):
    med = {k: statistics.median(v[r][i] for r in v) for k, v in data.items()}
    ma = statistics.median(med[(A, p)] for p in pads)
    mb = statistics.median(med[(B, p)] for p in pads)
    band = 0.02 * ma if ma > 100 else 2.0
    deltas = [med[(B, p)] - med[(A, p)] for p in pads]
    slower = sum(d > 0 for d in deltas)
    sa = [med[(A, p)] for p in pads]
    sb = [med[(B, p)] for p in pads]
    print(f"\n{row}: {A} {ma:.2f} [{min(sa):.2f}, {max(sa):.2f}]  {B} {mb:.2f} [{min(sb):.2f}, {max(sb):.2f}]  "
          f"D {mb - ma:+.2f}  B {band:.2f}  {'inside' if abs(mb - ma) <= band else 'OUTSIDE'}; "
          f"{B} slower at {slower}/{len(pads)}")
    if row.startswith("32 repeat"):
        print(f"{'pad':>5} {A:>9} {B:>9} {'delta':>7}")
        for p, d in zip(pads, deltas):
            print(f"{p:5d} {med[(A, p)]:9.2f} {med[(B, p)]:9.2f} {d:+7.2f}")
```

`counters_pair.sh`:

```bash
#!/usr/bin/env bash
# counters_pair.sh SIDE...: r13_counters.py on default builds ${VAR}/home-<side>-0, 2 rounds, side order
# alternating, under the caller's lock. 32 repeat with front-end events; 32 alternate with MITE.
V=/mnt/nvme2/jinpli/workspace/home/jinpli/development/workspace/intj/venv
W=/mnt/nvme2/jinpli/workspace/home/jinpli/development/intj/.superpowers/sdd/2026-11-28-simplified-intj
declare -A TREE=([d0]=/tmp/intj-bis/d0 [s0]=/tmp/intj-t8fix/s0 [s1]=/tmp/intj-t8fix/s1 [s2]=/tmp/intj-t8fix/s2)
sides=("$@")
echo "start $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
for round in 1 2; do
  order=("${sides[@]}"); (( round == 2 )) && order=($(printf '%s\n' "${sides[@]}" | tac))
  for side in "${order[@]}"; do
    for spec in "repeat branches,br_taken,uops_issued,idq_dsb_uops,idq_mite_uops,dsb2mite_pen_cyc" "alternate idq_dsb_uops,idq_mite_uops"; do
      set -- $spec
      echo "== round $round $side 32 $1"
      (cd ${TREE[$side]} && TRITON_HOME=${VAR:-/tmp/intj-t8fix/var}/home-$side-0 PYTHONPATH=$PWD taskset -c 0 \
        $V/bin/python $W/r13_counters.py 32 $1 $2 2>&1)
    done
  done
done
echo "end $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg)"
```

`sample_windows.py`:

```python
"""Where intj_call's hot path lives and where its MITE uops are delivered (32 repeat).

Run from an export's root with PYTHONPATH set to it and TRITON_HOME holding its
modules.  Usage: sample_windows.py MODE PERIOD N [COUNT]
  MODE mite: samples IDQ.MITE_UOPS (raw 0x0479, user, non-precise) by IP over N call
             pairs and histograms the samples by 64-byte window of intj_call.
  MODE lbr:  samples taken branches (raw 0x20C4, user) with the LBR stack and
             reconstructs every executed byte range of the module from consecutive
             LBR records; prints the hot ranges and the hot 64-byte windows.
  MODE both: runs lbr then mite in the same process (same module mapping).
Keep the sample rate under perf_event_max_sample_rate (2000/s here).
Extends r13_mite_sample.py (same ring reader, same mapping).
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

import intj
from intj import make_launcher

_libc = ctypes.CDLL(None, use_errno=True)
PAGES = 1 << 10


def open_event(config, period, sample_type, branch_type=0):
    attr = bytearray(128)
    struct.pack_into("IIQQQ", attr, 0, 4, 128, config, period, sample_type)
    # disabled, exclude_kernel, exclude_hv
    struct.pack_into("Q", attr, 40, (1 << 0) | (1 << 5) | (1 << 6))
    struct.pack_into("Q", attr, 72, branch_type)
    buf = ctypes.create_string_buffer(bytes(attr), 128)
    fd = _libc.syscall(298, buf, 0, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    ring = mmap.mmap(fd, (PAGES + 1) * mmap.PAGESIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return fd, ring


def drain(ring, with_lbr, out):
    """Reads records between data_tail and data_head, then advances data_tail."""
    head = struct.unpack_from("Q", ring, 1024)[0]
    tail = struct.unpack_from("Q", ring, 1032)[0]
    offset, size = struct.unpack_from("QQ", ring, 1040)
    lost = 0
    pos = tail
    while pos < head:
        def rd(fmt, at):
            n = struct.calcsize(fmt)
            a = offset + (at % size)
            if (at % size) + n <= size:
                return struct.unpack_from(fmt, ring, a)
            raw = bytes(ring[a : offset + size]) + bytes(ring[offset : offset + n - (size - at % size)])
            return struct.unpack(fmt, raw)

        kind, _misc, length = rd("IHH", pos)
        if kind == 9:
            ip = rd("Q", pos + 8)[0]
            if with_lbr:
                nr = rd("Q", pos + 16)[0]
                br = [rd("QQQ", pos + 24 + 24 * i)[:2] for i in range(nr)]
                out.append((ip, br))
            else:
                out.append(ip)
        elif kind == 2:
            lost += rd("Q", pos + 16)[0]
        pos += length
    struct.pack_into("Q", ring, 1032, head)
    return lost


def maps():
    regions = []
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and "x" in parts[1]:
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            regions.append((lo, hi, int(parts[2], 16), parts[5]))
    return sorted(regions)


def symbols(path):
    out = subprocess.run(["nm", "-S", "-n", "--defined-only", path], capture_output=True, text=True).stdout
    syms = []
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 4 and p[2] in "tT":
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
    return syms


def run(fd, ring, calls, n, with_lbr):
    out, lost = [], 0
    chunk = 200000
    _libc.ioctl(fd, 0x2400, 0)
    done = 0
    while done < n:
        k = min(chunk, n - done)
        calls(k)
        done += k
        lost += drain(ring, with_lbr, out)
    _libc.ioctl(fd, 0x2401, 0)
    lost += drain(ring, with_lbr, out)
    return out, lost


def main():
    mode, period, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    print("intj", intj.__file__)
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
        results = {}
        if mode in ("lbr", "both"):
            # BRANCH_USER | BRANCH_ANY; sample_type IP | BRANCH_STACK
            fd, ring = open_event(0x20C4, period, (1 << 0) | (1 << 11), (1 << 0) | (1 << 3))
            results["lbr"] = run(fd, ring, calls, n, True)
            os.close(fd)
        if mode in ("mite", "both"):
            fd, ring = open_event(0x0479, period, 1 << 0)
            results["mite"] = run(fd, ring, calls, n, False)
            os.close(fd)
        regions = maps()
    starts = [r[0] for r in regions]
    so = next(r for r in regions if "/noop." in r[3] and f"args_{count}/" in r[3])
    so_path = so[3]
    syms = symbols(so_path)
    call = next(s for s in syms if "intj_call" in s[2] and not s[2].endswith(".cold"))
    lo_text = so[0] - so[2]  # vaddr = file offset for these modules' text
    print(f"module {so_path}")
    print(f"intj_call {call[2]} at {call[0]:#x} size {call[1]:#x} (page offset {call[0] % 4096:#x})")

    def rel(ip):
        i = bisect.bisect_right(starts, ip) - 1
        if i < 0 or ip >= regions[i][1] or regions[i][3] != so_path:
            return None
        return ip - regions[i][0] + regions[i][2]

    sym_starts = [s[0] for s in syms]

    def symof(off):
        j = bisect.bisect_right(sym_starts, off) - 1
        return syms[j] if j >= 0 and off < syms[j][0] + max(syms[j][1], 1) else None

    if "lbr" in results:
        samples, lost = results["lbr"]
        ranges = collections.Counter()
        for _ip, br in samples:
            # br[0] is the newest; executed code runs from br[i+1].to to br[i].from
            for i in range(len(br) - 1):
                newer_from, older_to = rel(br[i][0]), rel(br[i + 1][1])
                if newer_from is None or older_to is None or older_to > newer_from:
                    continue
                if newer_from - older_to > 65536:
                    continue
                s1, s2 = symof(older_to), symof(newer_from)
                if s1 is None or s1 != s2:
                    continue
                ranges[(older_to, newer_from)] += 1
        print(f"lbr samples {len(samples)} lost {lost} period {period}")
        # executed bytes: merge ranges ([start, from-instruction start]; the last instruction's
        # length is unknown here, so windows are counted by the start of each range's last insn)
        hot = sorted(ranges)
        windows = collections.Counter()
        for a, b in hot:
            for w in range(a // 64, b // 64 + 1):
                windows[w] += ranges[(a, b)]
        inside = sorted(w for w in windows if call[0] <= w * 64 < call[0] + call[1] or call[0] <= w * 64 + 63 < call[0] + call[1])
        print(f"hot ranges in module: {len(hot)}; hot 64B windows in intj_call: {len(inside)}"
              f" (function spans {(call[0] + call[1] - 1) // 64 - call[0] // 64 + 1} windows)")
        print("RANGES " + " ".join(f"{a:x}-{b:x}" for a, b in hot))
        print("HOTWIN " + " ".join(f"{w * 64:x}" for w in sorted(windows)))
    if "mite" in results:
        ips, lost = results["mite"]
        by_win = collections.Counter()
        other = collections.Counter()
        for ip in ips:
            off = rel(ip)
            if off is None:
                i = bisect.bisect_right(starts, ip) - 1
                other[regions[i][3].rsplit("/", 1)[-1] if 0 <= i and ip < regions[i][1] else "?"] += 1
                continue
            s = symof(off)
            if s is not None and s[0] == call[0]:
                by_win[off // 64 * 64] += 1
            else:
                other[s[2] if s else "?"] += 1
        total = len(ips)
        print(f"mite samples {total} lost {lost} period {period} -> MITE uops/call ~ {total * period / (2 * n):.0f}")
        inc = sum(by_win.values())
        print(f"  in intj_call {inc / max(total, 1):.1%}; elsewhere: " +
              ", ".join(f"{k} {v / total:.1%}" for k, v in other.most_common(5)))
        print("MITEWIN " + " ".join(f"{w:x}:{k}" for w, k in sorted(by_win.items())))


if __name__ == "__main__":
    main()
```

`semantic_check.py`:

```python
"""Prints spec keys and errors for many argument kinds (bool/int/float/None/tensor/other),
through the auto-decoded argument and constexpr paths, so two trees can be diffed."""
import importlib.util, pathlib, tempfile
import torch
import triton  # noqa: F401
import intj
from intj import make_launcher
src = '''import triton
import triton.language as tl

@triton.jit
def k(a, b, C: tl.constexpr):
    pass
'''
values = [True, False, 0, 1, 17, 16, -1, -5, 2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**40, 2**63 - 1, 2**63,
          2**64 - 1, 2**64, -2**63, -2**63 - 1, 1.5, float("inf"), 1e300, None, torch.empty(4), "s", [1], (1,), object()]
with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "kmod.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("kmod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    launcher = make_launcher(m.k, no_gpu=True)
    key = launcher.__self__._C_spec_key
    print("intj", intj.__file__)
    for v in values:
        for args in ((v, 3, 4), (3, v, 4), (3, 4, v)):
            shown = type(v).__name__ if isinstance(v, (torch.Tensor, object)) and not isinstance(v, (int, float, str, list, tuple, type(None))) else repr(v)
            try:
                out = key(0, *args)
                r = out.hex() if isinstance(out, bytes) else repr(out)
            except Exception as e:  # noqa: BLE001
                r = f"{type(e).__name__}: {e}"
            pos = [type(a).__name__ if a is v else repr(a) for a in args]
            print(shown, pos, "->", r)
```

`readme_wait.sh`:

```bash
#!/usr/bin/env bash
# readme_wait.sh WAIT_AFTER BUDGET_S OUT: waits for file WAIT_AFTER to contain an "end " line (the
# previous CPU-0 job), then up to BUDGET_S seconds for a GPU gpu-lock would call idle (<= 5% busy,
# <= 1024 MiB VRAM) and not locked; then runs measure_default.sh readme for SIDES under gpu-lock on
# that GPU (or on any GPU, flagged, when the budget runs out).
S=/tmp/intj-t8fix/scripts
wait_after=$1 budget=$2 out=$3
until grep -q '^end ' "$wait_after" 2>/dev/null; do sleep 20; done
echo "previous job done $(date -Iseconds)"
idle_gpu() {
  local i=0
  for node in $(ls -v /sys/class/kfd/kfd/topology/nodes); do
    p=/sys/class/kfd/kfd/topology/nodes/$node; [ "$(cat $p/gpu_id)" = 0 ] && continue
    m=$(awk '$1=="drm_render_minor"{print $2}' $p/properties); d=/sys/class/drm/renderD$m/device
    b=$(cat $d/gpu_busy_percent); v=$(( $(cat $d/mem_info_vram_used) >> 20 ))
    if (( b <= 5 && v <= 1024 )) && flock -n ~/.gpu_locks/$i true 2>/dev/null; then echo $i; return; fi
    i=$((i + 1))
  done
}
low_busy_gpu() {
  local i=0
  for node in $(ls -v /sys/class/kfd/kfd/topology/nodes); do
    p=/sys/class/kfd/kfd/topology/nodes/$node; [ "$(cat $p/gpu_id)" = 0 ] && continue
    m=$(awk '$1=="drm_render_minor"{print $2}' $p/properties); d=/sys/class/drm/renderD$m/device
    if (( $(cat $d/gpu_busy_percent) <= 5 )) && flock -n ~/.gpu_locks/$i true 2>/dev/null; then echo $i; return; fi
    i=$((i + 1))
  done
}
t0=$SECONDS; g=""
while (( SECONDS - t0 < budget )); do
  g=$(idle_gpu); [ -n "$g" ] && break
  sleep 30
done
if [ -n "$g" ]; then echo "idle GPU $g found after $((SECONDS - t0)) s $(date -Iseconds)"; export GPU_LOCK_GPUS=$g
else
  echo "NO IDLE GPU within $budget s $(date -Iseconds) (FLAGGED); waiting up to 600 s for one <= 5% busy, VRAM ignored"
  t1=$SECONDS
  while (( SECONDS - t1 < 600 )); do
    g=$(low_busy_gpu); [ -n "$g" ] && break
    sleep 10
  done
  if [ -n "$g" ]; then echo "low-busy GPU $g $(date -Iseconds) (FLAGGED: VRAM used outside the lock)"; export GPU_LOCK_GPUS=$g
  else echo "no low-busy GPU either; running on whatever gpu-lock gives (FLAGGED)"; fi
fi
timeout 120 rocm-smi --showuse --showmemuse 2>&1 | grep -E 'GPU use|VRAM%'
GPU_LOCK_TIMEOUT=1200 bash /tmp/hmz-home-21tschvm/hmz-home-orlmusbv/skills/locking-gpus/scripts/gpu-lock.sh \
  $S/measure_default.sh readme "$out" 3 --iters 20000 --batches 7
```
