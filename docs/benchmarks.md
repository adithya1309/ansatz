# Benchmarks (Milestones 4-7: kernel engine, parallel execution, linear algebra, applications)

Milestone 4 numbers are single-threaded; Milestone 5-7 tables give the thread count. All numbers are f64 on a Ryzen 9 8945HS (Zen 4), Zig 0.17.1 ReleaseFast, Windows 11, AC power, ASUS "Turbo" scheme with Windows power mode "best performance". Every value is the median of 7 or 21 samples, each sample at least 1 ms after a warm-up call. Raw data with metadata headers is in `benchmarks/results/`.

Reproduce:
```powershell
zig build bench -Doptimize=ReleaseFast -- all
zig build bench -Doptimize=ReleaseFast -Dcpu=x86_64_v3 -- all
uv run --with numpy python benchmarks/numpy_matmul.py
uv run --with numpy python benchmarks/numpy_elementwise.py
uv run --with numpy python benchmarks/numpy_linalg.py 1
uv run --with numpy python benchmarks/numpy_linalg.py 8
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

| m×n×k | NumPy | ansatz packed | ansatz / NumPy |
|---|---|---|---|
| 64³ | 65.1 | 47.8 | 0.73 |
| 128³ | 60.8 | 57.7 | 0.95 |
| 256³ | 65.9 | 64.8 | 0.98 |
| 512³ | 63.0 | 66.2 | 1.05 |
| 1024³ | 61.8 | 59.6 | 0.96 |
| 2048³ | 68.2 | 63.2 | 0.93 |
| 4096×256×256 | 55.5 | 58.4 | 1.05 |
| 2048×2048×64 | 56.3 | 40.6 | 0.72 |

ansatz is within noise of OpenBLAS (0.93-1.05) from 128³ upward. It trails by about 27% on small matrices (64³) and on the k = 64 shape, where OpenBLAS's hand-written kernels and packing routines have less fixed overhead.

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

ansatz fast path vs NumPy 2.5.5 in GB/s (the ratio is ansatz / NumPy):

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
- From 10⁵ up, add and mul match NumPy. ansatz wins on sqrt, on sum (NumPy's sum runs at 45 GB/s in cache) and on transposed inputs.
- ansatz loses on `exp` by about 2.7×. NumPy dispatches a vectorized exp, while ansatz calls scalar libm. That gap is what the deferred vector transcendentals could recover.
- ansatz loses on `max` in cache (0.38×). After the follow-up it reaches 1.28× at 10⁵.
- At 10⁷ the broadcast add trails (0.80×). NumPy's `np.copyto` also reaches about 55 GB/s at 10⁷ elements, against about 28 GB/s for Zig's `@memcpy`. So NumPy's large streaming writes avoid something ansatz pays for, likely the read-for-ownership on stores. I did not investigate this, so the two `pct_copy` columns use different ceilings and should not be compared.

## Contraction (`contract-*.csv`, `contract-numpy.csv`)

GFLOP/s, AVX-512 build (`tensordot` takes a caller-owned workspace, per E10):

| Case | Packed.matmul | tensordot | NumPy tensordot | ansatz / NumPy |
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

# Milestone 5a: thread pool, parallel elementwise and reductions

`Pool` keeps `count - 1` workers alive, and the calling thread acts as worker 0. A job is a type-erased function plus a context pointer. The caller bumps a per-worker generation counter (each on its own cache line) and wakes the workers, runs its own share, then waits for a shared pending count to reach zero. Each wait spins 3000 `pause` iterations before a futex sleep. A job does not allocate.

Every parallel op is bitwise equal to its serial version:
- elementwise chunks call the serial kernel
- `sum`/`mean` evaluate the same pairwise tree as `reduce`, with leaves spread across workers
- `prod` multiplies the same 64 fixed chunks, which the serial `reduce(.prod)` now also uses
- `reduceAxis` splits output rows

The tests check pool sizes 1, 2, 3, 8, 16 and 40.

## Scaling (`parallel-*.csv`)

GB/s, AVX-512 build (empty job: jobs/s). `*` marks IQR/median above 0.25. The AVX2 build agrees within noise, except at 16 threads (see below).

| Kernel | n | 1 | 2 | 4 | 8 | 12 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| empty job | | | 30.2M | 6.8M | 2.5M | 1.5M | 1.1M* | 0.02M |
| copy (`@memcpy` chunks) | 10⁷ | 24 | 27 | 35 | 33 | 33 | 33 | 33 |
| add | 10⁵ | 104 | 113 | 228 | 474 | 601 | 703* | 42 |
| add | 10⁶ | 24* | 42* | 59* | 86 | 97 | 94 | 89* |
| add | 10⁷ | 21 | 30* | 34 | 38 | 37 | 37 | 37 |
| sqrt | 10⁶ | 35 | 38* | 72 | 143 | 219 | 191* | 124 |
| exp | 10⁷ | 1.9 | 3.3 | 5.6 | 9.7 | 13 | 16 | 14 |
| sum | 10⁵ | 100 | 188 | 217 | 272 | 230 | 214 | 227 |
| sum | 10⁶ | 87 | 114 | 212 | 382 | 433 | 554 | 293* |
| sum | 10⁷ | 39 | 44 | 44 | 46 | 46 | 47 | 47 |
| max | 10⁶ | 101 | 118 | 461* | 466 | 521 | 552* | 470* |
| sum over axis 0, 1000×10⁴ | 10⁷ | 3.1 | 4.1* | 6.0 | 11 | 15 | 17 | 12* |

- **DRAM:** at 10⁷, 4 threads saturate memory. add reaches 34-38 GB/s against a multi-threaded copy ceiling of 33-36 GB/s (AVX2 build: 36), and sum/max reach 46-47. More threads add nothing.
- **In cache (10⁵-10⁶):** add at 10⁵ scales 6.8× to 703 GB/s at 15 threads, sum at 10⁶ 6.4×, and sqrt at 10⁶ 6.3× at 12 threads. sum at 10⁵ stops near 230-290 GB/s, where each of the 12 workers gets about 8k elements (under 1 µs of work) and synchronisation dominates.
- **SMT:** the scalar-libm `exp` goes from 9.7 GB/s at 8 threads to 16 at 15 (+65%), so SMT hides its latency. The memory-bound kernels gain nothing from the 8 → 15 step at 10⁷. (5b adds the full 1-16 study with GEMM.)
- **16 threads, one per logical CPU, is unstable.** On the AVX-512 run, the empty job fell from 1.1M to 21k jobs/s and add at 10⁵ from 703 to 42 GB/s. The AVX2 run happened to be fine at 16, but round 3 below hit the collapse at 16 threads with every spin setting. Likely cause: with every logical CPU taken, any other runnable thread preempts a worker, and the whole job waits for it. README tells callers to use at most 15 on this machine.
- **Axis-0 reduction:** this case runs the strided serial column reduction in every chunk. It scales 5.5× but from a slow base, and a vectorised column kernel is still open.
- **Cutoff:** elementwise ops run serially below 2 × 4096 elements, reductions below 2 × 8192.

## Ablations (`ablations5a-*.csv`)

Rule for 5a (the user's request): keep the faster worst case. For each option and target case, take the lowest median over 2 runs × 2 builds. Then compare each option's geometric mean of its worst-case-to-best ratios across the decision's cases, and keep the higher one. Simplicity does not break ties. A gap under 3% or inside the IQRs is still decided this way, but marked "within noise". Every variant passed the same bitwise tests before timing.

Round 1 (`ablations5a-{znver4,x86_64_v3}-run{1,2}.csv`) ran at 16 threads with grains of 32k/64k elements, before the 16-thread instability was known. Later rounds re-ran the pool decisions at 8-16 threads. Each entry below is the first option vs the second, worst-case GB/s (jobs/s for the empty job).

| # | Decision | Options | Worst case | Kept |
|---|---|---|---|---|
| P1 | Pool | own (generation counter + futex) / `std.Io.Group` | empty job 42k vs 122k (the own pool's other three runs: about 1.15M). add 10⁵: 160 vs 85. add 10⁶: 103 vs 66. sum 10⁶: 201 vs 146. 10⁷ ties | own (1.4-1.9× on kernels; `Io.Group` wins only the empty-job worst case, and it was not re-run at 15 threads) |
| P2 | Waiting | spin then futex / futex only | empty job 42k vs 31k. add 10⁵: 160 vs 84. add 10⁶: 103 vs 93. sum 10⁶: 201 vs 162 | spin then futex |
| P6 | Spin budget (`pause` iterations; worker / main) | 1000, 3000, 10000; split budgets; waking only sleeping workers | Round 3 (`-round3`, all workers forced, 8/12/15/16 threads): 1000/1000 collapses from 12 threads up (sum 3·10⁵ at 15 threads: 68 vs 449 for 3000/3000). 10000/1000 matches 3000/3000 at 15 threads (geomean 0.77 vs 0.78, within noise) but falls further at 12 and 16 (0.72 vs 0.76, 0.10 vs 0.24). Round 2 (`-round2`): waking only sleeping workers never helped (empty-job worst 34k vs 1.06M) | 3000/3000 (clear at 12 and 16 threads, within noise at 15) |
| P3 | Chunk boundaries | rounded to 8 elements / raw | grain 1024: 10⁴ 166 vs 172, 10⁵ 66.8 vs 67.4, 10⁶ 106.5 vs 97.3 | rounded (geomean +1.3%, within noise) |
| P4 | Contiguous split | flat 1-D / along an axis | 10⁷: 37.8 vs 37.3. 2×5·10⁶: 38.3 vs 37.7. 3162²: 38.0 vs 37.8 | flat (+1%, within noise) |
| P5 | Worker count | grain-based / all workers above one cutoff | add 3·10⁴: 113 vs 117. 10⁵: 156 vs 78. 3·10⁵: 385 vs 200. 10⁶: 96 vs 104. sum 3·10⁴: 128 vs 129. 10⁵: 119 vs 124. 3·10⁵: 203 vs 76. 10⁶: 194 vs 186 | grain-based (2-2.7× in the middle range, within 3-8% elsewhere) |
| P7 | Sum partition | pairwise tree (bitwise equal to serial) / per-worker chunks | 10⁶: 187 vs 200. 10⁷: 47.8 vs 48.0 | tree, required by the acceptance criteria. Cost of determinism: 7% at 10⁶, none at 10⁷ |
| P8 | `prod` | parallel over 64 fixed chunks / serial | 10⁶: 158 vs 48. 10⁷: 49 vs 41 | parallel. Serial `reduce(.prod)` adopted the same chunking, so both stay bitwise equal |
| P9 | `reduceAxis` | rows across workers / serial | last axis of 10⁴×10³: 47.1 vs 41.8. Axis 0 of 10³×10⁴: 18.4 vs 2.8 | parallel |
| P10 | Tree leaves | contiguous ranges / round-robin | 10⁶ at 3/8/16 threads: 158 vs 152, 391 vs 350, 213 vs 184. 10⁷: 46.0 vs 44.2, 47.0 vs 46.6, 47.9 vs 48.4 | contiguous |
| G | Grain (minimum elements per worker) | sweep | Round 4 (`-round4`, 15 threads): elementwise 4k/8k/16k/32k/64k, geomean 0.95/0.89/0.54/0.68/0.48. Reductions 8k-128k, with 8k best at 0.92. Both winners sat at the sweep's edge, so `ablations5a-grain-*` went lower: elementwise 1024/2048/4096 at 0.31/0.66/0.82, and sum 2048/4096/8192 at 0.78/0.53/0.91 | 4096 and 8192 (within noise: an earlier stdout-only check, not kept, favoured 2048 and 4096) |

Grain vs serial (`ablations5a-grain-*`, worst case): add at 3·10⁴ is 266 vs 103 GB/s and sum at 3·10⁴ is 138 vs 122. At 10⁴ parallel ties or loses, which is why the cutoff sits near 8k-16k elements.

**Known issue: sporadic stalls.** In every 15-thread sweep, about one run in four of a case slows down 2-30× for the whole measurement, and it hits random variants. For example, add at 2·10⁴ with grain 1024 measured 12 GB/s in one run and 264-304 in the other three. The cause is not diagnosed; preemption of a worker by another process is the leading guess, and the 5b pinning ablation is the next test of it. The worst-case rule is sensitive to these stalls, which is why the close margins above are marked within noise.

# Milestone 5b: parallel GEMM, thread pinning, 1-16 thread scaling

`Packed(cfg).matmulParallel(pool, ws, a, b, c)` keeps the serial loop order. For each (jc, pc) block, one pool run packs the shared B panel in parallel slices. A second run then gives each worker a contiguous range of C rows: the worker zeroes its rows on the first k-block, packs its own A block into its workspace slot and runs the micro-kernel. Every C element gets the same FMA chain over the same k-blocks as in serial, so results are bitwise equal to serial for every pool size (tested at 1, 2, 3, 8, 16 and 40 threads). `gemm.parallel_config` is the default config with `mc = 192`.

## Scaling (`gemm_parallel-*.csv`, `matmul-numpy-t{8,15,16}.csv`)

GFLOP/s on the AVX-512 build, with % of the FMA peak measured on the same thread count. `*` marks IQR/median above 0.25. Pools of up to 8 threads are pinned one per physical core; larger pools are not (Q4). Thread count 1 runs the serial path with `parallel_config`'s `mc = 192` (see the caveat below).

| Threads | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| FMA peak | 78 | 157 | 306 | 445 | 591 | 378 | 444 | 508 | 529 | 568 |
| 256³ | 60 | 118 | 215 | 267 | 364 | 239 | 279 | 312 | 282 | 361 |
| 512³ | 58 | 108 | 229 | 304 | 424 (72%) | 264 | 291 | 343 | 368 | 425 (75%) |
| 1024³ | 53 | 107 | 209 | 286 | 395 (67%) | 271 | 331 | 367 | 372 | 413 (73%) |
| 2048³ | 58 | 112 | 213 | 294 | 365 (62%) | 297 | 334 | 368 | 369 | 368 (65%) |
| 4096×256×256 | 50 | 117 | 200 | 316 | 352 | 286 | 328 | 357 | 351 | 314 |
| 256×4096×256 | 42 | 90 | 160 | 216 | 282 | 219 | 253 | 261 | 213 | 285* |
| 2048×2048×64 | 36 | 76 | 115 | 151 | 157 | 160 | 176 | 169 | 144 | 147 |

- **The FMA peak shows the SMT structure.** 8 threads pinned one per core reach 591 GFLOP/s (7.6× one core). 16 threads reach 568: two SMT threads share one core's FMA units, so SMT adds nothing to FMA-bound code. From 10 to 15 threads the peak drops (378 at 10), because work is split evenly and the threads that share a core finish last. For example, 10 threads on 8 cores put two threads on 2 cores, so the job takes twice as long, about 5 cores' worth (390).
- **GEMM follows the same curve.** It is best at 8 or 16 threads: 1024³ 395 vs 413, 512³ 424 vs 425 (7.3× the serial 58). The SMT step from 8 to 16 adds 0-5% on cubes and loses on two skewed shapes. Thread counts from 10 to 14 are slower than 8. A pool of 8 threads, one per physical core, matched or beat every larger pool on cubes.
- **2048³ levels off at 365-369 GFLOP/s** (62-70% of peak) from 8 threads on. I have not profiled where the rest goes.
- **2048×2048×64 scales worst** (36 to 157-176, 26-42% of peak). With k = 64 there is only one k-block, so each call's packing and C zeroing make up a large share of the work.
- **The AVX2 build** reaches 350 at 1024³ and 294 at 2048³ on 8 threads (`gemm_parallel-x86_64_v3.csv`).

Against NumPy (OpenBLAS 0.3.34) at the same thread count, GFLOP/s. One run each per thread count and build, so differences under about 10% are noise:

| Shape | ansatz, 8 threads | NumPy, 8 | ansatz, 16 | NumPy, 16 |
|---|---|---|---|---|
| 256³ | 364 | 227 | 361 | 205 |
| 512³ | 424 | 432 | 425 | 399 |
| 1024³ | 395 | 377 | 413 | 391 |
| 2048³ | 365 | 272 | 368 | 362 |
| 4096×256×256 | 352 | 322 | 314 | 308 |
| 256×4096×256 | 282 | 363 | 285 | 279 |
| 2048×2048×64 | 157 | 201 | 147 | 175 |

ansatz matches or beats OpenBLAS on cubes, and leads by 34-60% at 256³ and at 2048³ on 8 threads. OpenBLAS is ahead on the short-wide and k = 64 shapes.

**Caveat:** `matmulParallel` on a 1-thread pool runs the serial path with `mc = 192`. That is slower than `default_config`'s `mc = 384` on the skewed shapes (4096×256×256: 47-50 vs 56-64 GFLOP/s), because Q3 only measured 8 and 15 threads. With no pool, call `Packed(default_config).matmul`.

## Ablations (`ablations5b-*.csv`)

Same rule as 5a: faster worst case over 2 runs × 2 builds, compared by the geometric mean of worst-case/best ratios, with "within noise" flagged. Every variant passed the bitwise tests first. Rounds ran in order, and each later round re-measured the earlier winner as its baseline.

| # | Decision | Options | Worst-case geomean (examples) | Kept |
|---|---|---|---|---|
| Q0 | Serial `matmul` after the refactor | new (workspace slot, shared micro-tile loop) / `dd250a5` | Session 1 (`-q0-*`): 0.975 vs 0.947. Closing check (`-final-*`): 0.961 vs 0.979. Inside the new code (`-q0b`), the micro-tile loop as `inline fn` vs a call: 0.978 vs 0.969 | new, with `inline fn microTiles` (within noise in both directions; the slot API is needed for threading) |
| Q1 | Compute split | C row ranges / jr column ranges over a shared A pack / 2-D grid | 0.962 / 0.846 / 0.931. 4096×256×256 at 15 threads: 309 / 204 / 233. Columns win only at k = 64 | row ranges |
| Q2 | B packing | parallel slices / one thread | 1.00 vs 0.83. 256×4096×256: 224 vs 122 | parallel |
| Q3 | `mc` under threading | 96 / 192 / 384 | 0.981 / 0.990 / 0.960 | 192 (within noise: at 15 threads most workers get fewer rows than `mc`, so the variants run the same code) |
| Q4 | Pinning | physical cores first / sequential CPUs / OS / ideal-processor hint / hybrid (physical-first if the pool fits on the physical cores, else OS) | Two rounds of 5 interleaved repetitions (`-round3`, `-round3b`), pooled: hybrid 0.680, OS 0.679, sequential 0.674, physical-first 0.624. GEMM only: hybrid 0.963, OS 0.960, sequential 0.612, physical-first 0.540. Elementwise at 15-16 threads: hard pinning 0.78 vs OS 0.40 | hybrid (within noise of OS and sequential; see below) |
| Q5 | Worker count | grain in flops per worker / all workers / serial | 64³-512³ (`-round4`): all workers 0.871, every grain from 1M to 16M flops 0.37-0.63 (they go serial too early). 16³-64³ (`-round4b`): 32K 0.919, 16K 0.918, 64K 0.918, all workers 0.774 (16³: 8 vs 17 GFLOP/s) | 32K flops (within noise of 16K and 64K, and equal to all workers from about 100³ up) |
| Q6 | Zeroing C | per worker on its own rows / serial up front | 0.995 vs 0.954. 512³ at 15 threads: 218 vs 189 | per worker |
| Q7 | Row assignment | one contiguous range per worker / `mc` blocks round-robin | 1.00 vs 0.60. 1000³ at 15 threads: 260 vs 103 (round-robin leaves workers idle when there are few `mc` blocks) | contiguous |

**Q4 in detail.** Random stalls (a measurement below half the best for its case) hit every variant in about 12% of measurements: 23-30 of 200 per variant in round 3b. Only two effects repeated across both rounds:
- **8 threads:** physical-first pinning raises GEMM's median by 35-40% (2048³: 335 vs 247 GFLOP/s), and stalls stay rare because every pinned thread has a free SMT sibling.
- **15-16 threads:** hard pinning makes GEMM stall in 3-7 of 20 runs, against none for OS scheduling, because no logical CPU is left free for other work.

The hybrid keeps both good sides. The pooled rankings sit within noise of each other, and they differed between rounds: physical-first led round 3, and sequential led round 3b (0.703), ahead of the ideal-processor hint (0.657, measured in round 3b only). The 5a elementwise stalls at 15-16 threads stay open: hard pinning doubles their worst case but makes GEMM's worst case 3-5× lower at 15-16 threads (1024³: 53-97 vs 266-287 GFLOP/s), and GEMM is the centrepiece.

# Milestone 6: linear algebra on the kernels

Blocked LU, triangular solves and Cholesky, with their trailing updates through `matmulSub`/`matmulSubParallel` (C -= A·B, packing -A). There is also a parallel round-robin Jacobi eigensolver, plus the generalized symmetric problem via Cholesky. The unblocked M2 `luFactor` and the new unblocked `choleskyFactor`/`solveTriangular` stay as references. Factorizations work in place, so each timed call first copies a pristine input. That copy is timed separately (`copy_ns`) and subtracted before computing GFLOP/s. GFLOP/s use nominal counts: LU and solve 2n³/3, Cholesky n³/3, trsm n²·nrhs, and n³ as a size-normalised rate for the eigensolvers. `err_neps` is the solve backward error (factorizations) or max(residual, orthogonality) in Frobenius norm (eigensolvers), divided by n·eps. LU timings use plain random matrices, so pivoting and row swaps happen.

## Blocked vs unblocked, 1 thread, AVX-512 build (`linalg-znver4.csv`)

| n | LU ref (ms) | LU blocked (ms) | Speedup | Cholesky ref (ms) | Cholesky blocked (ms) | Speedup |
|---|---|---|---|---|---|---|
| 256 | 1.44 | 1.04 | 1.4× | 0.34 | 0.38 | 0.9× |
| 512 | 13.3 | 3.56 | 3.7× | 2.09 | 2.20 | 0.95× |
| 1024 | 119 | 27.7 | 4.3× | 23.7 | 17.1 | 1.4× |
| 2048 | 2371 | 182 | 13.0× | 421 | 120 | 3.5× |
| 4096 | - | 1190 (38.9 GFLOP/s) | - | - | 784 (29.7 GFLOP/s) | - |

The references are capped at n = 2048. The unblocked Cholesky reference is a dot-product (Banachiewicz) kernel that reads rows contiguously, so it is competitive up to n = 512. Below n = 1024 the blocked version does not pay for its extra passes. Lower-triangular solve with n = 2048 and 2048 right-hand sides: 1371 ms unblocked vs 215 ms blocked (6.4×). With 64 right-hand sides the gain is 1.5×. A single right-hand side uses the unblocked kernel by design (T1).

## 1 vs 8 threads, AVX-512 build

| Kernel | 1 thread | 8 threads | Scaling |
|---|---|---|---|
| LU n = 4096 | 38.9 GFLOP/s | 97.4 | 2.5× |
| LU n = 1024 | 26.3 | 66.0 | 2.5× |
| Cholesky n = 4096 | 29.7 | 100.2 | 3.4× |
| Cholesky n = 2048 | 24.4 | 112.1 | 4.6× |
| trsm n = 2048, 2048 rhs | 40.6 | 225.5 | 5.6× |
| eigh n = 1024 | 14.9 s | 2.57 s | 5.8× |
| eigh n = 2000 | - | 61.0 s | - |

The serial panel, its copies and the row swaps limit LU and Cholesky scaling. GEMM at the same sizes reaches about 300-365 GFLOP/s on 8 threads (5b). The AVX2 build is within run-to-run noise of these numbers on most rows (`linalg-x86_64_v3.csv`), and faster on several 1-thread rows (LU 1024: 35.3 vs 26.3 GFLOP/s). On 8 threads, trsm with many right-hand sides is slower on AVX2 (151 vs 225 GFLOP/s), following the GEMM gap.

## Comparison with NumPy (`linalg-numpy-t{1,8}.csv`, scipy-openblas 0.3.34)

Milliseconds. ansatz numbers are from the AVX-512 build. NumPy's `solve` includes its LU, and `eigh` is LAPACK `syevd` (tridiagonal reduction plus divide and conquer).

| Kernel | n | ansatz 1t | NumPy 1t | ansatz 8t | NumPy 8t |
|---|---|---|---|---|---|
| solve | 512 | 3.81 | 4.33 | 3.19 | 9.81 |
| solve | 1024 | 33.2 | 23.8 | 17.0 | 22.5 |
| solve | 2048 | 189 | 188 | 92.0 | 104 |
| solve | 4096 | 1226 | 1739 | 638 | 1218 |
| cholesky | 1024 | 17.1 | 27.5 | 5.15 | 28.9 |
| cholesky | 4096 | 784 | 1752 | 241 | 1661 |
| eigh | 256 | 99.5 | 5.32 | 31.3 | 8.27 |
| eigh | 1024 | 14934 | 186 | 2569 | 158 |
| eigh | 2000 | - | - | 61003 | 479 |

- **solve:** at 1 thread, ahead of OpenBLAS at 512 and 4096, level at 2048, and 40% behind at 1024 (33 vs 24 ms). Ahead on 8 threads at every size measured.
- **cholesky:** ahead at 1 and 8 threads. NumPy's Cholesky barely changes between 1 and 8 threads in this build (1752 vs 1661 ms at 4096), so the 8-thread gap says more about that build's `potrf` threading than about ansatz.
- **eigh:** Jacobi is 16-127× slower, as planned. `syevd` needs about 4n³/3 flops for the reduction plus a cheap tridiagonal solve, while each Jacobi sweep costs about 3n³ and takes 8-12 sweeps. At n = 2000, A and Vᵀ are 32 MB each, well past L3, so every round-robin step streams them from memory. 61 s for the M7 oscillator chain (n ≈ 2000) works but is slow. A blocked Jacobi or tridiagonal QR is the fix (out of M6 scope).
- **Accuracy:** factorization backward errors are 0.001-0.006 n·eps everywhere. The Jacobi error grows with n: 5.6 n·eps at n = 64, 38 at 1024 and 62 at 2000 (Frobenius norms, so a factor of about n above the per-entry error).

## Ablations (`ablations6-round*-*.csv`)

Same rule as 5a/5b: keep the faster worst case over 2 runs × 2 builds, compared by the geometric mean of worst-case/best ratios. Every variant passed the residual tests first. The accuracy-sensitive decisions record the measured error. No option was more than 10× less accurate than another; the errors were equal to within a few percent everywhere. Rounds ran in dependency order. Each round re-measured the current default as its baseline, and a winner at a sweep edge triggered an extended sweep.

| # | Decision | Options | Worst-case geomean (examples) | Kept |
|---|---|---|---|---|
| L4 | Trailing update | `matmulSub` packing -A / temporary product then subtract | 1.000 vs 0.864 (LU 1024, 1 thread: 20.5 vs 15.8 GFLOP/s) | `matmulSub` |
| T1 | Triangular solve | unblocked / blocked with block 32-256 / nrhs cutoff | Round 1: block 128 0.718, 256 0.644, 64 0.615, 32 0.493, unblocked 0.371, but unblocked wins every nrhs = 1 case by 2-7×. Round 1b (nrhs 2-32): blocked wins from nrhs = 2. Over all nrhs ≥ 2 cases: 64 0.939 vs 128 0.813 | block 64, unblocked for nrhs = 1 |
| L1 | LU block size | 32-384 / unblocked / `clamp(n/16, 64, 256)` | Round 2 (in-place panel): 128 0.944, 256 0.931, unblocked 0.293. Re-swept after L6/L2: 2c 192 0.865, 64 0.841. 2d (leaf 1): 64 0.868 (sweep edge), 96 0.846, 128 0.825. 2e: n/16 0.919, 64 0.821, 96 0.798, 48 0.756, 32 0.693 | `clamp(n/16, 64, 256)`. Caveat: at n = 1024 this is block 64, yet the two options' worst cases differed by 30% (29.4 vs 20.2), so LU timings at that size are noisy |
| L2 | Panel | recursive / recursive to 4-32-column leaves / iterative | In place (2, 2b): leaf 8 best (1.000, then 0.966). With the panel copy (2c): pure recursive 0.998, leaf 8 0.919, leaf 4 0.774, leaf 16 0.775, leaf 32 0.533, iterative 0.113 | pure recursive |
| L3 | Row swaps | per panel on the left and right blocks / whole rows during the panel | 1.000 vs 0.921 for whole rows (in place) | superseded by L6: the copied panel swaps inside the buffer, then the left and right blocks |
| L5 | Update threading | `matmulSubParallel` / serial | 1.000 vs 0.695 (n = 4096 at 8 threads: 35 vs 18 GFLOP/s) | parallel |
| L6 | Panel layout (added) | in place / copied into a column-contiguous buffer | 1.000 vs 0.550 (n = 4096 at 8 threads: 113 vs 35) | copy (`luFactorBlocked` now takes an allocator) |
| L7 | LU's U₁₂ solve (added) | blocked trsm (64) / unblocked | 0.993 vs 0.904 | blocked |
| C1 | Cholesky block size | 32-256 / unblocked | 64 0.923, 128 0.891, 256 0.821, 32 0.700, unblocked 0.595 | 64 |
| C2 | Cholesky update | lower-triangle recursive GEMMs plus diagonal leaves / full-square GEMM into a temporary | 1.000 vs 0.595 | lower triangle |
| J1 | Jacobi threshold | skip rotations with \|a_pq\| ≤ eps·\|A\|_F/n / always rotate | 0.980 vs 0.876, same error | threshold |
| J2 | Serial rotation | contiguous rows plus symmetric copy-back / strided rows and columns | 0.944 vs 0.591 (n = 1024: 40 vs 102 s) | moot: the serial path lost J3 and was deleted |
| J3 | Ordering | parallel round-robin / serial cyclic | 0.987 vs 0.371 (n = 1024 at 8 threads: 3.0 vs 41 s). Serial wins only at n = 64 | round-robin |
| J4 | Round-robin step (added) | column rotations fused per pair / second pass | 1.000 vs 0.874, bitwise equal (n = 2000 at 8 threads: 63 vs 90 s) | fused |
| G1 | Generalized reduction | two triangular solves / explicit L⁻¹ plus two GEMMs (reduction timed alone) | 1.000 vs 0.704, equal error | two solves |

Not ablated: the syrk leaf size (32), the Jacobi sweep cap (50) and the panel's recursion split point (half). Also not ablated, because they cannot be timed: the API (explicit pool and workspace, left-side triangular solves, lower-triangle storage, NumPy eigen conventions) and errors versus assertions.

Deviations from the plan:
- LU timing uses plain random matrices rather than diagonally dominant ones, so pivoting is exercised.
- `eighJacobi` reads only the lower triangle, as NumPy does with `UPLO='L'`, instead of asserting symmetry. The generalized problem's C = L⁻¹AL⁻ᵀ is not exactly symmetric in floating point.
- J3 was measured up to n = 1024. Serial cyclic does not use the pool, so its n = 2000 time at 8 threads would equal its 1-thread time (about 5 minutes per call). Round-robin at n = 2000 is in the `linalg` suite.
- L6, L7 and J4 were added when the round results pointed to the panel and the Jacobi row passes as the bottlenecks (no profiler was run).
- The first round-2b run was discarded after the laptop entered Modern Standby mid-run. Later runs held a keep-awake request (`SetThreadExecutionState`) for their duration.

# Milestone 7: applications and scaling

A blocked Householder tridiagonalization plus implicit QL eigensolver (`eigh`) replaces Jacobi as the fast path, and `eighGeneralized` now uses it. On top of that: oscillator-chain normal modes through `normalModes`, rigid-body inertia from point clouds, and the cost per RK4 step of an N-link pendulum chain. The `apps` suite writes `apps-{znver4,x86_64_v3}.csv`. Tables use the AVX-512 build unless noted. Accuracy is in n·eps (Frobenius norms for the eigensolvers). The M6 `linalg-*.csv` files predate this change, so their `eigh_generalized` rows are Jacobi-based.

## Eigensolver: `eigh` vs Jacobi vs NumPy (`apps-*.csv`, `linalg-*.csv`, `linalg-numpy-t{1,8}.csv`)

Milliseconds. Jacobi numbers are from M6 (`linalg-znver4.csv`). NumPy is LAPACK `syevd` (tridiagonal reduction plus divide and conquer), scipy-openblas 0.3.34, measured in M6.

| n | eigh 1t | Jacobi 1t | NumPy 1t | eigh 8t | Jacobi 8t | NumPy 8t | eigh error |
|---|---|---|---|---|---|---|---|
| 64 | 0.24 | 1.5 | 0.23 | 0.26 | 1.4 | 0.54 | 1.09 |
| 256 | 9.3 | 99.5 | 5.3 | 6.0 | 31.3 | 8.3 | 1.06 |
| 512 | 56.8 | 956 | 33.7 | 27.8 | 184 | 41.4 | 1.02 |
| 1024 | 372 | 14934 | 186 | 131 | 2570 | 158 | 0.99 |
| 2000 | 7160 | - | 1032 | 1447 | 61003 | 479 | 0.95 |

- `eigh` is 6-42× faster than Jacobi and about 60× more accurate at n = 2000 (0.95 vs 62 n·eps). Its error stays at about 1 n·eps across sizes, whereas Jacobi's grows with n.
- Against NumPy: faster on 8 threads up to n = 1024 (131 vs 158 ms at 1024), 3.0× slower at n = 2000. At 1 thread it is 1.0-2× slower up to n = 1024 and 6.9× slower at 2000. The remaining gap is the QL phase: every QL sweep streams the active part of Zᵀ (32 MB at n = 2000) through memory, about 16n³ bytes in total, whereas divide and conquer does that work in GEMMs.
- The AVX2 build is within 15% at 1 thread (faster at n = 2000) and 1.2-1.6× slower at 8 threads for n ≥ 1024 (195 vs 131 ms at 1024, 2335 vs 1447 ms at 2000).
- `eighGeneralized` costs 1.0-1.5× `eigh` (8 threads, n = 2000: 2115 vs 1447 ms).

## Oscillator-chain normal modes (`chain_modes` rows)

A fixed-fixed chain of N equal masses (m = 1.3, k = 2.1) has K = k·tridiag(-1, 2, -1) and M = m·I. `normalModes` solves K x = ω² M x through `eighGeneralized`. The tests check that `linearize` on the chain's Lagrangian reproduces exactly these matrices, so the benchmark assembles them directly: an AD Hessian is n(n+1) Lagrangian evaluations at O(n) each.

| N | 1 thread (ms) | 8 threads (ms) | max \|ω - ω_k\| / (N·eps·ω_max) | max (1 - \|⟨v_k, u_k⟩\|) |
|---|---|---|---|---|
| 16 | 0.013 | 0.012 | 0.25 | 7.8e-16 |
| 64 | 0.24 | 0.22 | 0.11 | 3.0e-15 |
| 256 | 8.5 | 4.8 | 0.21 | 8.1e-15 |
| 1024 | 366 | 127 | 0.10 | 4.6e-14 |
| 2000 | 5198 | 1389 | 0.18 | 4.3e-14 |

ω_k = 2√(k/m)·sin(kπ/(2(N+1))), and u_k is the normalised analytic mode sin(jkπ/(N+1)). Every frequency is within 0.25·N·eps·ω_max of the formula. Every mode matches its analytic shape to 5e-14, even at the top of the spectrum, where neighbouring frequencies are only about 1e-6·ω_max apart at N = 2000. The N = 2000 solve takes 1.4 s on 8 threads, against 61 s with M6 Jacobi.

## Point-cloud inertia (`inertia_*` rows)

N uniform points of unit total mass: a cube of side 1 (I = 1/6), a sphere of radius 1 (I = 2/5), and a cylinder of radius 1 and height 2 (I = 7/12, 7/12, 1/2). Error = max |I - I_analytic| / I_max over all nine entries. All three bodies use the same kernel, so the times are for the cube.

| N | cube | sphere | cylinder | 1 thread | 8 threads | 8 threads GB/s |
|---|---|---|---|---|---|---|
| 10³ | 3.6e-2 | 4.5e-2 | 1.2e-2 | 3 µs | 3 µs | 10 |
| 10⁴ | 5.6e-3 | 1.0e-2 | 7.6e-3 | 21 µs | 11 µs | 29 |
| 10⁵ | 2.7e-3 | 4.6e-3 | 4.1e-3 | 0.20 ms | 0.026 ms | 121 |
| 10⁶ | 6.0e-4 | 9.0e-4 | 1.2e-3 | 2.0 ms | 0.38 ms | 85 |
| 10⁷ | 2.1e-4 | 1.9e-4 | 1.3e-4 | 21.9 ms | 6.8 ms | 47 |

Errors are from the 1-thread run, a different seeded sample from the 8-thread run; both show the same trend. The error falls as about 1/√N (about 10× per 100× points), which is Monte Carlo sampling error. The kernel's own error is far smaller: the tests match `inertiaReference` within 1e-12, and a midpoint-lattice cube matches its exact lattice sum within 1e-12. GB/s counts the 32 bytes per point (3 coordinates plus a mass) read once. At 10⁵ points the 3.2 MB input fits in L3, which explains the 121 GB/s. At 10⁷ the 320 MB pass is memory-bound at 47 GB/s on 8 threads (3.2× over 1 thread).

## N-link pendulum chain, cost per RK4 step (`pendulum_step`, `pendulum_mass_solve` rows)

One `rk4Step` makes 4 `accelerations` calls. Each call does about n²/2 nested-dual Lagrangian evaluations of O(n) cost, plus one n×n Cholesky solve.

| N | 1 thread | 8 threads | Speedup | Mass solve share (1 thread) |
|---|---|---|---|---|
| 2 | 1.5 µs | 1.7 µs | 0.9× | 57% |
| 4 | 5.1 µs | 3.1 µs | 1.6× | 21% |
| 8 | 18 µs | 9.6 µs | 1.9× | 10% |
| 16 | 120 µs | 39 µs | 3.1× | 5.3% |
| 32 | 0.75 ms | 0.18 ms | 4.2× | 3.2% |
| 64 | 6.9 ms | 1.13 ms | 6.1× | 1.3% |
| 128 | 38.9 ms | 8.0 ms | 4.8× | 0.9% |
| 256 | 365 ms | 63.8 ms | 5.7× | 0.5% |

The log-log slope from N = 32 to 256 is 2.97 at 1 thread and 2.82 at 8 threads, as expected: n² evaluations at O(n) each. The linear algebra (4 Cholesky solves, `pendulum_mass_solve` × 4) is 57% of a step at N = 2, but falls below 2% from N = 64, so the AD evaluations set the cost for long chains. On 8 threads, the 2-link step is slower than on 1 thread (0.87×), because the fork-join costs about as much as the work. The A3 ablation had the parallel `accelerations` level at N = 2 (1.06×), so no cutoff was added. With 8 threads, a 256-link step takes 64 ms. The AVX2 build is within noise (1 thread, N = 256: 347 ms).

## Ablations (`ablations7-*-run{1,2}.csv`)

Same rule as M6: keep the faster worst case over 2 runs × 2 builds, compared by the geometric mean of worst-case/best ratios. Accuracy-sensitive rows record the error, and an option more than 10× less accurate loses unless it is over 20% faster. Every variant passed the tests first.

| # | Decision | Options | Worst-case geomean (examples), error | Kept |
|---|---|---|---|---|
| E1 | Eigensolver | tridiagonal + QL / Jacobi | 1.000 vs 0.094 (n = 2000 at 8 threads: 2.7 vs 51 s). Error 0.96-1.15 vs 5.1-62 n·eps | tridiagonal + QL |
| E2 | Reduction's Level-2 kernels | parallel over rows / serial | 1.000 vs 0.522 (n = 2000 at 8 threads: 2.7 vs 6.1 s) | parallel |
| E3 | QL rotation application | per rotation with `rotateRows` / per sweep across column strips of Zᵀ, parallel over strips | strips 0.853 vs rows 0.785 overall, but rows wins every 1-thread case (n = 1024: 524 vs 1071 ms) and strips every 8-thread case (n = 2000: 2.7 vs 5.7 s) | rows on a 1-thread pool, strips otherwise (both paths measured) |
| E4 | Blocked reduction (triggered: the reduction plus forming Q took 41% of `eigh` at n = 2000 on 8 threads, 54% on 1) | unblocked / blocked tridiagonalization (panel plus two `matmulSub` updates) / blocked Q (reflector blocks through GEMM) / both, block 16-128 | Round eig2: both-32 0.970, both-64 0.934, both-128 0.920, Q only 0.877, unblocked 0.856, reduction only 0.851. Round eig3 (32 at the sweep edge): both-64 0.899, both-16 0.879, both-32 0.853. Within noise: IQRs reached 2× in eig3 | both, block 64 (within noise) |
| A1 | AD seeding in `accelerations` | 2n² evaluations / symmetric M plus a directional mixed term (about n²/2) | 1.000 vs 0.379 (N = 128: 13.3 vs 51.8 ms). Error vs the old path ≤ 3.8 n·eps | symmetric |
| A2 | Mass solve | LU / Cholesky | Cholesky 0.991 vs LU 0.888 (with the old seeding, Cholesky 0.377 vs LU 0.337) | Cholesky (singular M is now `NotPositiveDefinite`) |
| A3 | Rows in parallel | pool split, cyclic rows / serial | 3.1× geomean speedup on 8 threads, faster at every N (N = 2: 0.45 vs 0.47 µs; N = 256: 16.8 vs 96.9 ms) | parallel, no cutoff |
| I1 | S = Xᵀ·diag(m)·X | fused SIMD pass of the 6 unique products / rows scaled into a temporary, then packed GEMM with k = N | 1.000 vs 0.132 (two-pass forms, 10⁷ points at 8 threads: 13.7 vs 236 ms) | fused |
| I2 | Centering | two-pass / one-pass raw moments plus parallel-axis shift / one pass about the first point (added) | one-pass 0.996, shifted 0.954, two-pass 0.529. On a cloud offset 2000 from the origin, plain one-pass errs by up to 32,254 n·eps (shifted 0.009, two-pass 0.003) | shifted one-pass: plain one-pass is more than 10× less accurate and only 4% faster |

Not ablated: the 30-iteration QL cap, the Wilkinson shift, the 64 fixed inertia chunks (chosen for pool-size-independent bitwise results) and the 4·W strip width. Also not ablated, because they cannot be timed: the API (`eigh` takes a GEMM workspace, `accelerations` and `rk4Step` take a pool, `inertia` needs no allocator) and the new errors (`Unstable`, `NonPositiveMass`).

Deviations from the plan:
- E3 became a cutoff on the pool size rather than a single winner, as with T1 in M6.
- E4 was triggered and ran as two rounds. The second round was much noisier than the first (the same configuration ranged 1.6-3.4 s at n = 2000), so the block size is a within-noise call. 64 sits mid-sweep and matches the Cholesky and trsm blocks.
- I2 gained a third option, the first-point shift, after plain one-pass showed cancellation that grows with the square of the cloud's offset.
- A3 compares the parallel path on 8 threads with the serial path on 1 thread. A serial path ignores the pool, so its 8-thread time equals its 1-thread time.
- NumPy `eigh` was not rerun. The M6 `linalg-numpy-t{1,8}.csv` already cover n = 64-2000 with the same NumPy and BLAS.

## Code-review fixes (`ablations8-fix-*-run{1,2}.csv`)

A review pass over `src/` found seven bugs. Each got a regression test that failed before the fix. Four fixes have no runtime cost and were not ablated:
- `View.overlaps` now handles a row stride that is not a multiple of the column stride (blocked LU and Cholesky used to assert on such views). The test is still O(1) and only runs in assertions.
- Pools that pin the caller share a per-thread count: the first saves the caller's affinity, the last freed restores it.
- The two-norm and Frobenius norm return Inf for several infinite entries; the 1- and inf-norms return NaN for NaN entries. These functions are not used in kernels.

The other three each had a real choice, tested both ways with the same rule as above. "before" is the unfixed code, kept only as a timing baseline.

| # | Decision | Options | Worst-case geomean (examples), error | Kept |
|---|---|---|---|---|
| E5 | Eigensolver range (sums of squares underflow below about 1e-154 and overflow above 1e154) | before / scale the working copy by a power of two so max \|a_ij\| is in [0.5, 1) / scaled norms (sum of squares, with a rescaled fallback when it leaves the safe range) | Time within noise: scaled norms 0.968, before 0.960, pre-scale 0.926 (`eigh` n = 1024 at 8 threads: 203, 230, 241 ms). Same error at scale 1. Entries scaled by 1e-170 to 1e300: pre-scale 1.04-1.20 n·eps for `eigh` and 5.3-14 for Jacobi (as at scale 1); scaled norms 3032 n·eps at 1e-300 (n = 64) and `NoConvergence` for Jacobi, because the rotations themselves underflow; before 1e12-1e15 n·eps or `NoConvergence` | pre-scale: scaled norms is more than 10× less accurate and not faster |
| A4 | RK4 stage 0, which multiplied uninitialized k by h = 0 | before / copy q and q̇ at stage 0 / zero the k buffers once | zero 0.986, copy 0.943, before 0.916, within noise: an O(n) change on an O(n³) step (N = 64: 5.8, 6.6, 7.0 ms is run-to-run noise) | zero (within noise) |
| A5 | Dual `sqrt`, `log`, `pow` with a zero tangent at a value of 0 | unguarded / return the zero tangent without the chain-rule product | guard 0.999 vs 0.681. Gradients equal (n = 16: 1.11 vs 1.10 µs). Hessians are 1.8-2.3× faster with the guard (n = 48: 156 vs 365 µs), because nested seeding leaves most inner tangents zero and the guard skips their nested division | guard |

The RK4 bug only shows up in ReleaseFast. In Debug and ReleaseSafe, `alloc` fills new memory with 0xaa, a finite value, so its regression test fails only under `zig build test -Doptimize=ReleaseFast`, which was run for this change.

