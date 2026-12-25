# Benchmarks (Milestone 4: kernel engine)

All numbers are single-threaded f64 on a Ryzen 9 8945HS (Zen 4), Zig 0.17.1 ReleaseFast, Windows 11, AC power, ASUS "Turbo" scheme with Windows power mode "best performance". Every value is the median of 7 or 21 samples, each sample at least 1 ms after a warm-up call. Raw data with metadata headers is in `benchmarks/results/`.

Reproduce:
```powershell
zig build bench -Doptimize=ReleaseFast -- all
zig build bench -Doptimize=ReleaseFast -Dcpu=x86_64_v3 -- all
uv run --with numpy python benchmarks/numpy_matmul.py
uv run --with numpy python benchmarks/numpy_elementwise.py
```

Noise: repeated runs of the same config differ by up to about 10% (laptop boost clocks), and IQR/median is often 5-15% at n >= 512. Differences smaller than that are not claimed below.

# Milestone 4a: matmul

## Roofline ceilings (`roofline-*.csv`)

| Ceiling | AVX-512 build | AVX2 build |
|---|---|---|
| Peak FMA (best of 4/8/16 independent chains) | 77-79 GFLOP/s | 76-77 GFLOP/s |
| Copy bandwidth, 256 MiB memcpy, read + write bytes | 25.6 GB/s | 25.0 GB/s |

Peak is 16 flops/cycle at about 4.8 GHz on both builds: Zen 4 executes 512-bit FMAs as two 256-bit halves, so AVX-512 has no throughput advantage on paper. "% of peak" below is relative to the peak measured in the same run (header `fma_peak_gflops`).

## Matmul ladder, AVX-512 build (`matmul-znver4.csv`, peak 79.4 GFLOP/s)

GFLOP/s, with % of peak for the packed kernel:

| m×n×k | naive | ikj | blocked | packed | packed % peak |
|---|---|---|---|---|---|
| 64³ | 5.08 | 9.22 | 9.21 | 47.8 | 60 |
| 128³ | 2.99 | 9.28 | 9.31 | 57.7 | 73 |
| 256³ | 1.19 | 9.10 | 9.19 | 64.8 | 82 |
| 512³ | 0.36 | 8.35 | 8.74 | 66.2 | 83 |
| 1024³ | 0.35 | 6.63 | 6.71 | 59.6 | 75 |
| 2048³ | - | - | 7.55 | 63.2 | 80 |
| 4096×256×256 | 1.15 | 8.36 | 8.48 | 58.4 | 74 |
| 2048×2048×64 | 0.37 | 6.94 | 7.95 | 40.6 | 51 |

- naive (`ops.matmul`, i-j-k over strides) collapses once B's columns stop fitting in cache: 0.35 GFLOP/s at n = 1024.
- ikj makes the inner loop unit-stride and vectorizable, about 20× naive at n = 1024, but it loads and stores a row of C for every k, so it is capped near 9 GFLOP/s by load/store traffic.
- Cache blocking on top of ikj gains almost nothing (within noise) because the bottleneck is register reuse, not cache misses.
- The packed GotoBLAS-style kernel keeps an 8×24 tile of C in 24 zmm registers across the whole k loop: 60-66 GFLOP/s, 73-83% of peak for n >= 128, about 170× naive and 9× ikj at n = 1024. The 70% goal is met.
- The k = 64 rank-update shape reaches only 51%: with a short k loop, packing and the C load/store per tile are a large share of the work. This shape matters for M6's trailing updates.

## AVX-512 vs AVX2 (D8)

Packed kernel, GFLOP/s (each build with its own sweep-chosen tiles):

| m×n×k | AVX-512 (8×24) | AVX2 (6×8) |
|---|---|---|
| 64³ | 47.8 | 47.5 |
| 128³ | 57.7 | 56.0 |
| 256³ | 64.8 | 60.7 |
| 512³ | 66.2 | 65.4 |
| 1024³ | 59.6 | 59.5 |
| 2048³ | 63.2 | 54.8 |
| 4096×256×256 | 58.4 | 56.5 |
| 2048×2048×64 | 40.6 | 45.0 |

No consistent winner: most sizes are within noise, AVX-512 is ahead at 2048³ (+15%) and AVX2 at k = 64 (+11%). This matches the double-pumped FMA: the extra registers and halved instruction count of AVX-512 do not raise the ceiling on this core. Both builds are kept; native (AVX-512) is the default.

## Comparison with NumPy at 1 thread (`matmul-numpy.csv`)

NumPy 2.5.5 with scipy-openblas 0.3.34, `OPENBLAS_NUM_THREADS=1`.

| m×n×k | NumPy | tensr packed | tensr / NumPy |
|---|---|---|---|
| 64³ | 65.1 | 47.8 | 0.73 |
| 128³ | 60.8 | 57.7 | 0.95 |
| 256³ | 65.9 | 64.8 | 0.98 |
| 512³ | 63.0 | 66.2 | 1.05 |
| 1024³ | 61.8 | 59.6 | 0.96 |
| 2048³ | 68.2 | 63.2 | 0.93 |
| 4096×256×256 | 55.5 | 58.4 | 1.05 |
| 2048×2048×64 | 56.3 | 40.6 | 0.72 |

tensr is within noise of OpenBLAS (0.93-1.05) from 128³ upward. It trails by about 27% on small matrices (64³) and on the k = 64 shape, where OpenBLAS's hand-written kernels and packing routines have less fixed overhead.

## Tile sweep (D9, `tiles-*-run{1,2}.csv`)

Each candidate config was timed at n = 1024 in two separate runs. The run-to-run spread (up to about 10%) is as large as the gaps between the top candidates, so the "best" config flipped between runs. I picked the config with the best worst-case over both runs instead of the single fastest number:

- AVX-512: mr×nr = 8×24, mc = 384, kc = 384 (57.6 and 57.3 GFLOP/s, IQR under 3%).
- AVX2: mr×nr = 6×8, mc = 96, kc = 384 (59.3 and 58.2 GFLOP/s).

The one robust trend: kc = 384 beats kc = 128 for every tile shape.

## Ablations (`ablations-znver4-run{1,2}.csv`)

Each performance-relevant design decision was built both ways, both versions passed the same correctness tests, and both were measured in two separate runs. Rule: keep the simpler option unless the other is at least 3% faster at the median on the sizes it targets with non-overlapping IQRs. The losing code paths were then deleted.

| # | Decision | With | Without | Run 1 | Run 2 | Kept |
|---|---|---|---|---|---|---|
| D5 | Pack A and B | packed | read A/B in place | 58.9 vs 15.5 (n = 1024) | 55.8 vs 15.7 | packing (3-4× at every size) |
| D5b | Cost of a transposed A | contiguous A | transposed A | 57.6 vs 53.8 | 57.8 vs 57.8 | n/a: within noise, strided inputs are effectively free after packing |
| D6 | Edge tiles | stack tile + full kernel | specialised partial kernels | n = 50: 29.6 vs 34.8; n = 100: 44.7 vs 49.8 | 30.7 vs 35.7; 45.4 vs 50.9 | specialised (+11-17% on small sizes, tie at n >= 1000) |
| D7 | Workspace | caller-owned, reused | allocated per call | n = 32: 25.3 vs 3.6; n = 256: 63.6 vs 42.6 | 25.4 vs 3.7; 63.0 vs 47.0 | caller-owned |
| D9 | Tile sizes | sweep | analytic (kc from L1, mc from L2) | n = 1024: 60.4 vs 47.0; n = 2048: 56.8 vs 44.9 | 62.2 vs 49.6; 57.9 vs 46.0 | sweep (+25%; analytic kc = 96 is too short) |
| K1 | FMA | `@mulAdd` | `a * b + c` | 54.4 vs 45.1 | 56.3 vs 44.1 | `@mulAdd` (+21-27%; ReleaseFast does not fuse without fast-math) |
| K2 | First k-block store | overwrite C | zero C, always accumulate | n = 128: 54.2 vs 55.3 | 53.6 vs 54.5 | zero-then-accumulate (tie; simpler, one store path) |
| K3 | Workspace alignment | 64-byte aligned | offset by 8 bytes | 58.8 vs 58.6 | 55.9 vs 60.1 (IQR 22%) | plain allocation (tie) |
| R1 | Roofline FMA chains | 16 chains | 1, 4, 8, 24 | AVX-512: 4 chains already reach peak | AVX2: 16 chains spill (41.8 vs 76.9 at 8) | best of 4/8/16 (16 alone was wrong for AVX2) |
| R2 | Harness | warm-up + >= 1 ms samples | single cold calls | n = 64 and 1024: same medians | n = 16: IQR/median <= 3.6% vs up to 17% | warm-up + >= 1 ms (stability at small sizes) |

Not ablated, because they do not affect performance: the shared kernel contract, the generic `Packed(cfg)` config, `C = A·B` without alpha/beta, `ops.matmul` staying naive, the test tolerance, CSV naming and metadata, the naive/ikj size cap, and the NumPy setup.

# Milestone 4b: elementwise, reductions, contraction

The tables in this part are the results as of commit `5b34b89`. Two follow-ups have changed some of them since: a faster `min`/`max` and a faster `copyTo` (see "Follow-up: max and copyTo" below). The CSVs in `benchmarks/results/` hold the newer numbers.

## Elementwise and reductions, AVX-512 build (`elementwise-znver4.csv`)

GB/s counts the bytes each kernel must move: 24 per element for a binary op (two reads, one write), 16 for unary, 8 for a reduction, and 8 for the broadcast add (only the output is large). The fast column is `ops.binary`/`unary`/`reduce`. The reference column is the M2 kernel (`*Reference`), which steps `StridedIter` once per element.

| Kernel | n = 10³ fast / ref | n = 10⁵ fast / ref | n = 10⁷ fast / ref |
|---|---|---|---|
| add | 142.7 / 7.0 | 119.0 / 7.2 | 30.8 / 7.0 |
| mul | 133.1 / 7.2 | 121.0 / 7.5 | 29.0 / 6.9 |
| sqrt | 34.0 / 5.1 | 36.4 / 5.2 | 30.8 / 5.0 |
| exp | 3.1 / 1.9 | 2.2 / 1.5 | 2.1 / 1.5 |
| sum | 219.8 / 4.5 | 128.7 / 4.1 | 42.8 / 3.9 |
| max | 43.2 / 3.7 | 43.3 / 3.6 | 39.5 / 3.6 |

| Layout (add) | 316² fast / ref | 3162² fast / ref |
|---|---|---|
| transposed A | 67.2 / 6.7 | 11.8 / 3.3 |
| broadcast column + row | 26.5 / 2.3 | 13.9 / 2.2 |

- The reference kernels sit at 4-7 GB/s at every size, because the odometer step costs more than the arithmetic. The fast paths are 7-50× faster in cache and 4-11× faster from DRAM.
- At 10⁷ elements, add, mul and sqrt are bound by DRAM bandwidth (29-31 GB/s). The read-only reductions reach 40-43 GB/s.
- `exp` stays scalar libm: about 2 GB/s, 1.5× the reference because only the traversal improved. Vector transcendentals were deferred (E6).
- `max` reaches only 43 GB/s in cache, while `sum` reaches 130-220 GB/s. Its loop runs a single accumulator and checks for NaN in every chunk. A follow-up fixed this, reaching 147-177 GB/s.
- Transposed and broadcast inputs use the inner-axis loop, 3.5-12× faster than the reference. The transposed case at 3162² is limited by column-strided reads.
- `sum` at n = 10³ takes 36-70 ns per call, and it measured anywhere from 114 to 220 GB/s across rebuilds of identical code. I put that down to code layout and make no claim at that size beyond "well above the reference".

The AVX2 build (`elementwise-x86_64_v3.csv`) gives the same picture within noise, except for transposed add (48 vs 67 GB/s at 316²).

## Comparison with NumPy at 1 thread (`elementwise-numpy.csv`)

tensr fast path vs NumPy 2.5.5 in GB/s (the ratio is tensr / NumPy):

| Kernel | n = 10³ | n = 10⁵ | n = 10⁷ |
|---|---|---|---|
| add | 142.7 vs 48.0 (3.0) | 119.0 vs 119.9 (0.99) | 30.8 vs 32.0 (0.96) |
| mul | 133.1 vs 47.5 (2.8) | 121.0 vs 120.4 (1.00) | 29.0 vs 30.2 (0.96) |
| sqrt | 34.0 vs 13.4 (2.5) | 36.4 vs 17.7 (2.1) | 30.8 vs 17.9 (1.7) |
| exp | 3.1 vs 5.6 (0.55) | 2.2 vs 5.9 (0.37) | 2.1 vs 6.1 (0.35) |
| sum | 219.8 vs 11.3 | 128.7 vs 45.1 (2.9) | 42.8 vs 12.9 (3.3) |
| max | 43.2 vs 13.2 | 43.3 vs 114.7 (0.38) | 39.5 vs 44.2 (0.89) |
| add, transposed | | 67.2 vs 42.6 (1.6) | 11.8 vs 7.6 (1.5) |
| add, broadcast | | 26.5 vs 23.7 (1.1) | 13.9 vs 17.4 (0.80) |

- At n = 10³, NumPy's Python call overhead of about 1 µs dominates, so those ratios measure dispatch cost, not kernels.
- From 10⁵ up, add and mul match NumPy. tensr wins on sqrt, on sum (NumPy's sum runs at 45 GB/s in cache) and on transposed inputs.
- tensr loses on `exp` by about 2.7×. NumPy dispatches a vectorized exp, while tensr calls scalar libm. That gap is what the deferred vector transcendentals could recover.
- tensr loses on `max` in cache (0.38×). After the follow-up it reaches 1.28× at 10⁵.
- At 10⁷ the broadcast add trails (0.80×). NumPy's `np.copyto` also reaches about 55 GB/s at 10⁷ elements, against about 28 GB/s for Zig's `@memcpy`. So NumPy's large streaming writes avoid something tensr pays for, likely the read-for-ownership on stores. I did not investigate this, so the two `pct_copy` columns use different ceilings and should not be compared.

## Contraction (`contract-*.csv`, `contract-numpy.csv`)

GFLOP/s, AVX-512 build (`tensordot` takes a caller-owned workspace, per E10):

| Case | Packed.matmul | tensordot | NumPy tensordot | tensr / NumPy |
|---|---|---|---|---|
| 64³ matmul | 46.0 | 45.5 | 48.6 | 0.94 |
| 256³ matmul | 57.7 | 49.2 | 65.9 | 0.75 |
| 512³ matmul | 55.1 | 52.6 | 55.6 | 0.95 |
| 1024³ matmul | 57.2 | 54.6 | 59.0 | 0.93 |
| 128×64×64 · 64×64×128, axes merge | | 42.9 | 51.8 | 0.83 |
| same, A permuted (clone fallback) | | 24.1 | 34.6 | 0.70 |

- The matmul case costs `tensordot` 1-15% over calling `Packed.matmul` directly. The extra work is allocating the output. The bench allocator (`smp_allocator`) hands large blocks straight to the OS, so each call page-faults a fresh output. That fits the largest gap being at 256³, where the matmul is shortest relative to its 512 KiB output. I have not profiled this. A caller-supplied output would remove it if it matters.
- The clone fallback is 1.8× slower than merging: the clone goes through `copyTo`, which still steps `StridedIter` per element. After the follow-up it reaches 38.7 GFLOP/s, 1.12× NumPy.
- On the AVX2 build the matmul cases are within noise of AVX-512, and the merge case reached 58.3 GFLOP/s in that run. The rank-3 merge case varies by about 25% between runs (42.9-58.3 here, 45.3-56.2 in the ablation runs).

## Ablations (`ablations4b-znver4-run{1,2,3}.csv`)

Same rule as 4a. Every variant passed the bitwise and error-bound tests before timing. Each entry is the first option vs the second, in GB/s (GFLOP/s for E7 and E10), shown as run 1; run 2 unless marked. Run 1 timed E4 and E5 separately. Runs 2 and 3 timed them as a 2×2 grid, because the best block size could depend on the accumulator count.

| # | Decision | Options | Result | Kept |
|---|---|---|---|---|
| E1 | Explicit `@Vector` for contiguous arithmetic | vector / plain loop | add 10³: 125.6 vs 71.4; 135.1 vs 72.9. sqrt 10⁵: 38.9 vs 9.3; 38.3 vs 9.1. Tie at 10⁷ for add/mul (DRAM-bound) | vector (1.7-1.9× in cache, 4× for sqrt) |
| E2 | Inner-axis loop for strided/broadcast | inner-axis / per-element `StridedIter` | transposed 316²: 62.1 vs 6.9; 65.3 vs 6.0. broadcast 3162²: 14.7 vs 2.3; 12.7 vs 2.2 | inner-axis (3-12×) |
| E3 | Strided input handling | inner-axis in place / clone then flat | 316²: 67.4 vs 5.2; 58.1 vs 5.1. 3162²: 12.3 vs 3.0; 10.6 vs 2.7 | in place (the clone pays the slow `copyTo`) |
| E4 | Sum accumulators | 4 / 1 vector accumulators | Runs 2; 3. AVX-512 at block 1024: 10³ 223.8 vs 137.3; 223.9 vs 142.7. 10⁵ and 10⁷ tie. Re-checked in the final code: 114-220 vs 141-146 at 10³ (a tie, see the layout note above). AVX2: 203-205 vs 63 at 10³, 141-142 vs 67 at 10⁵ | 4 (tie on AVX-512, 2-3× on AVX2, where one accumulator is bound by add latency) |
| E5 | Pairwise base block | 1024 / 128 | Runs 2; 3, both at 4 accumulators. 10⁵: 127.3 vs 111.3; 128.0 vs 104.4. 10⁷ tie. Error vs a compensated sum is equal or smaller (10⁵: 2.8e-14 vs 8.5e-14) | 1024 (+15-20% in cache, no accuracy cost here; the proven bound grows with the block) |
| E6 | Vector `@exp` | `@exp` on `@Vector` / scalar loop | 10⁵: 1.78 vs 1.75; 1.73 vs 1.71 | scalar (tie: the vector form gains nothing, consistent with per-lane libm calls) |
| E7 | Copy-free merge in `tensordot` | merge / always clone | rank-3: 56.2 vs 18.3; 45.3 vs 14.9. 512³: 62.3 vs 40.1; 49.0 vs 32.8 | merge (1.5-3×) |
| E8 | Vector `min`/`max` | vector + NaN check / plain loop | 10⁵: 45.1 vs 19.5; 45.3 vs 18.9. 10⁷: 40.0 vs 19.3; 40.2 vs 16.4 | vector (2-2.4×) |
| E9 | Vector `prod` | vector / plain loop | 10⁵: 104.7 vs 13.3; 102.5 vs 12.9. 10⁷: 42.8 vs 13.2; 41.7 vs 12.0 | vector (3-8×; `prod` is no longer bitwise equal to the reference, see README) |
| E10 | `tensordot` workspace | caller-supplied / allocated per call | n = 16: 14.2 vs 0.73; 14.1 vs 0.61. n = 64: 47.1 vs 12.7; 45.1 vs 10.8. n = 256: 56.3 vs 43.5; 48.0 vs 38.6 | caller-supplied (`tensordot` takes `ws`, the same pattern as `Packed.matmul`) |

The ablations were timed on the AVX-512 build. E4 was re-checked on AVX2 after the final-code re-run came out a tie. That re-check reversed the simplification I was about to make, so a decision measured on one target can miss the other. For E1, E2, E7, E8, E9 and E10 the margins are large enough that a flip on AVX2 is not plausible. E5 was not re-checked on AVX2.

Not ablated: deferring vector transcendentals (no vector version exists; E6 and the NumPy gap measure the potential), column reductions staying on the reference path (no fast version yet), and API, error and tolerance choices.

## Follow-up: max and copyTo (`ablations-maxcopy-*-run{1,2}.csv`)

Two open items from 4b, with every design choice ablated on both builds over two runs each, using the same rule as before.

**`min`/`max`:** Zig's vector `@max` follows IEEE maxNum, where a NaN loses to a number. On AVX-512 it compiles to `vmaxpd`, `vcmpunordpd` and a masked move, all on the accumulator's dependency chain (checked in the emitted assembly). The rewrite uses three things:
- `@select(f64, v > acc, v, acc)`, which compiles to a single `vmaxpd`
- a NaN mask ORed in each chunk and checked once at the end, returning the first NaN as before
- 4 accumulators

**`copyTo`:** previously one `StridedIter` step per element. It now does one `@memcpy` when both views are contiguous. Otherwise it walks rows along the last axis, with a `@memcpy` per row when both last strides are 1 and an element loop when they are not. `binary`, `unary` and `copyTo` now share the row walk through `tensor.RowIter`: the third copy of the pattern, so it was extracted. Run back to back against the committed code, the extraction tied on transposed and broadcast `add` (for example 59.9/60.6 GB/s before vs 53.7/62.7 after at 316² transposed). `copyToReference` keeps the old loop, and the tests check that results are equal on every layout.

GB/s at 10³ / 10⁵, the in-cache sizes these choices target. At 10⁷ every variant is DRAM-bound and ties. Each entry is run 1; run 2:

| # | Decision | Options | AVX-512 | AVX2 | Kept |
|---|---|---|---|---|---|
| M1 | Combine op | `@select` / `@max` | 10³: 146 vs 90; 169 vs 99. 10⁵: 152 vs 114; 147 vs 112 | 10⁵: 151 vs 98; 141 vs 92 | `@select` (+31-71%) |
| M2 | NaN check | once at the end / every chunk | 10³: 146 vs 112; 169 vs 129. 10⁵: 152 vs 134; 147 vs 125 | 10⁵: 151 vs 120; 141 vs 110 | once (+14-31%) |
| M3 | Accumulators | 4 / 1 | 10³: 146 vs 116; 169 vs 118. 10⁵: 152 vs 133; 147 vs 129 | 10⁵: 151 vs 73; 141 vs 70 | 4 (+14-44%, 2× on AVX2) |
| C1 | Non-contiguous copy | row walk / per-element `StridedIter` | permuted 3-D, rows of 64: 85 vs 5.3; 83 vs 5.8. Transposed 1000²: 28 vs 5.7; 25 vs 5.7 | permuted: 67 vs 5.2; 88 vs 4.7 | row walk (3-15×) |
| C2 | Unit-stride rows | `@memcpy` / element loop | rows of 64: 85 vs 41; 83 vs 36. Rows of 1000: 35 vs 26; 32 vs 23. Rows of 8: 11.0 vs 16.1; 11.0 vs 12.4 | rows of 64: 67 vs 37; 88 vs 43. Rows of 8: 13.1 vs 11.6; 13.7 vs 11.6 | `@memcpy` (1.4-2.3× on rows of 64 and up; rows of 8 are mixed: slower on AVX-512, faster on AVX2) |
| C3 | Both contiguous | single `@memcpy` / row walk | 10³: 183 vs 101; 186 vs 101. 2-D with rows of 8: 58 vs 14; 60 vs 14 | 10³: 208 vs 117; 198 vs 102 | single `@memcpy` (1.8-4×) |

Before the fix vs after it, `max` vs the old kernel: 3.2-3.9× at 10³ and 10⁵ on both builds (2.2× in one AVX2 run at 10³). Current numbers (`elementwise-*.csv`, `contract-*.csv`):

| Case | AVX-512 | AVX2 | NumPy | Before the fix (AVX-512) |
|---|---|---|---|---|
| max, 10³ | 171.5 GB/s | 149.8 | 13.2 | 43.2 |
| max, 10⁵ | 147.3 | 149.6 | 114.7 | 43.3 |
| max, 10⁷ | 41.9 | 44.1 | 44.2 | 39.5 |
| copyTo, transposed 316² | 58.9 (reference 5.9) | 59.7 | | |
| copyTo, column slice 316×158 | 107.5 (reference 5.9) | 110.2 | | |
| copyTo, transposed 3162² | 9.2 (reference 2.9) | 7.2 | | |
| tensordot, clone fallback | 38.7 GFLOP/s | 34.8 | 34.6 | 24.1 |
| tensordot, merge | 49.8 | 49.8 | 51.8 | 42.9 |

- `max` went from 0.38× to 1.28× NumPy at 10⁵ and matches it from DRAM.
- `copyTo` is 3-18× faster than before. A transposed copy at 3162² stays limited by column-strided reads, and a cache-blocked transpose would be needed to go further.
- The `tensordot` clone fallback improved 1.6× and now beats NumPy. The gap to the merge path shrank from 1.8× to 1.3×.
- In this run, transposed `add` at 316² on AVX2 read 35.8 GB/s, against 48.9 earlier the same day with identical `binary` code. I treat that as run-to-run noise. The back-to-back A/B was done on AVX-512 only.

Still open: `tensordot` at 256³ remains about 17% below a direct `Packed.matmul` (51.8 vs 62.5 in this run), unprofiled, probably the per-call output allocation.
