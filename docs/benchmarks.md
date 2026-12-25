# Benchmarks (Milestone 4a: matmul)

All numbers are single-threaded f64 on a Ryzen 9 8945HS (Zen 4), Zig 0.17.1 ReleaseFast, Windows 11, AC power, ASUS "Turbo" scheme with Windows power mode "best performance". Every value is the median of 7 or 21 samples, each sample at least 1 ms after a warm-up call. Raw data with metadata headers is in `benchmarks/results/`.

Reproduce:
```powershell
zig build bench -Doptimize=ReleaseFast -- all
zig build bench -Doptimize=ReleaseFast -Dcpu=x86_64_v3 -- all
uv run --with numpy python benchmarks/numpy_matmul.py
```

Noise: repeated runs of the same config differ by up to about 10% (laptop boost clocks), and IQR/median is often 5-15% at n >= 512. Differences smaller than that are not claimed below.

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
