# tensr

A CPU tensor engine written in Zig from first principles: strided tensor views, reference and SIMD/blocked/threaded kernels, numerical linear algebra, and forward-mode AD. Automatic Lagrangian dynamics serves as the validation demo. See [docs/spec.md](docs/spec.md) for scope and milestones.

Status: Milestone 4 (kernel engine, single-threaded) done. The packed GEMM reaches 73-83% of measured single-core FMA peak and is within noise of single-threaded OpenBLAS from 128³ up. SIMD elementwise ops and reductions run 3.5-50× faster than the scalar reference kernels (1.5× for transcendentals, which stay scalar). `tensordot` reaches 0.79-1.12× of NumPy. See [docs/benchmarks.md](docs/benchmarks.md). Milestone 5 (parallel execution) is next.

## Toolchain

Zig **0.17.1** is pinned (`build.zig.zon` `.minimum_zig_version`).

- Windows x86_64 zip: `https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip`
- SHA256: `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e`

## Build and test

```powershell
zig build test
zig build test -Doptimize=ReleaseSafe
zig fmt --check .
zig build demo -Doptimize=ReleaseSafe
zig build bench -Doptimize=ReleaseFast -- roofline|matmul|tiles|elementwise|contract|parallel|gemm_parallel|all
uv run --with numpy python benchmarks/numpy_matmul.py
uv run --with numpy python benchmarks/numpy_elementwise.py
```

## Contracts

- `Tensor` owns a 64-byte-aligned contiguous buffer. Free it with `deinit(allocator)` using the same allocator.
- `View` never owns memory. It is valid only while its backing storage (a `Tensor` or a caller slice passed to `View.fromSlice`) is alive.
- View operations (`slice`, `select`, `permute`, `transpose`, `reshape`, `merge`, `broadcastTo`) change metadata only and never allocate. `reshape` needs a contiguous view; otherwise call `clone` first. `merge(groups)` collapses each run of adjacent axes into one axis and returns `NotContiguous` when a run's strides do not allow it.
- Allocators are passed in, never stored.
- Invalid shapes, axes or ranges return errors: `RankTooLarge`, `Overflow`, `ShapeMismatch`, `InvalidAxis`, `InvalidSlice`, `NotContiguous`, `OutOfMemory`.
- Programmer errors are assertions, checked in Debug and ReleaseSafe: an out-of-bounds element or `select` index, writing to a broadcast view, or a `copyTo` destination whose address range overlaps the source (an exact same-layout alias is allowed and does nothing).
- `ops` and `linalg` functions write into a caller-supplied output. The `*Alloc` variants and `linalg.solve`/`identity`/`diag` return a new `Tensor`.
- Elementwise `binary`/`unary` broadcast their inputs to the output's shape. The output may be exactly an input (in-place); any other overlap with an input is an assertion. Reductions, `dot`/`outer`/`matvec`/`matmul` and `luSolve` require outputs that don't overlap their inputs at all. The overlap check compares address ranges, so it is conservative.
- Elementwise `binary`/`unary` take a flat `@Vector` path when every operand is contiguous and otherwise loop along the last axis. Their results are bitwise equal to `binaryReference`/`unaryReference` on every layout. `exp`, `log`, `sin`, `cos` and `pow` call scalar math per element.
- `reduce` on a contiguous input uses vector kernels: `sum`/`mean` sum pairwise over 1024-element blocks with 4 vector accumulators, so the order differs from `reduceReference`. The error is at most `(ceil(log2 n) + 1024)·eps·Σ|x|`. `prod` multiplies 64 fixed chunks in order (above 65536 elements) and stays within `2·n·eps·|p|` of the reference. `min`/`max` equal the reference in value, but on a tie between +0 and -0 the sign may differ. Non-contiguous inputs use the reference path.
- `copyTo` (and so `clone`) copies with one `@memcpy` when both views are contiguous, and otherwise row by row along the last axis. The result is identical to `copyToReference`.
- `Pool.init(allocator, io, count)` starts `count - 1` worker threads; the calling thread is worker 0. `run(workers, ctx, f)` calls `f(ctx, i, workers)` once for each `i < workers` and returns when all calls are done. It does not allocate, must not be called from inside a job (assertion), and one pool serves one caller thread at a time. `deinit(allocator)` joins the workers. On Windows, a pool with at most one thread per physical core pins each thread to its own core, including the calling thread, whose previous affinity `deinit` restores. Larger pools are left to the OS scheduler. Short elementwise jobs at 15-16 threads still stall now and then (docs/benchmarks.md, 5a and Q4).
- `binaryParallel`, `unaryParallel`, `reduceParallel` and `reduceAxisParallel` take a `*Pool` and have the same arguments, errors and aliasing rules as their serial versions. Elementwise ops split the output into chunks of at least 4096 elements and run the serial kernel on each chunk, so results are bitwise equal to `binary`/`unary`. `reduceParallel` uses up to 16 workers with at least 8192 elements each. `sum`/`mean` evaluate the same pairwise tree as `reduce`, and `prod` the same 64 fixed chunks, so both are bitwise equal to `reduce` for every pool size. `min`/`max` equal `reduce` in value and, like it, return the first NaN. Non-contiguous inputs to `reduceParallel` run serially. `reduceAxisParallel` splits the output rows and is bitwise equal to `reduceAxis`.
- `reduce(.sum)` uses pairwise summation. `min`/`max` propagate NaN. `mean`/`min`/`max` of an empty tensor return `EmptyReduction`; an empty sum is 0 and an empty product is 1.
- `linalg.luFactor` returns `Singular` when a pivot satisfies `|pivot| <= n * eps * max|A_ij|`, measured before factoring. `solve` never forms an inverse.
- `Dual(T)` is forward-mode AD for `T = f64` or a nested `Dual`. `Dual(Dual(f64))` gives exact second derivatives. Constant exponents only for `pow`.
- AD helpers (`gradient`, `jacobian`, `hessian`) take any value with `eval(self, comptime S: type, x: []const S) S` (Jacobian: `eval(self, comptime S, x, y: []S) void`) and write row-major results into caller slices.
- A mechanical system is any value with `lagrangian(self, comptime S: type, q: []const S, qd: []const S) S`, with no explicit time dependence. `mechanics.accelerations` forms M = d2L/dqd2 and the mixed term d2L/dqd dq by nested duals (2n^2 Lagrangian evaluations), then solves M qdd = dL/dq - (d2L/dqd dq) qd. A singular mass matrix returns `Singular`.

- `gemm.matmulIkj`, `gemm.matmulBlocked` and `gemm.Packed(cfg).matmul` share the `ops.matmul` contract (rank 2, any strides, `C = A·B`, no overlap) and match it within the dot-product bound `|C - C_ref| <= 2·k·eps·(|A|·|B|)` per element. `Packed` needs a caller-owned `Workspace` (`init(allocator, threads)`/`deinit`), reusable across calls; serial `matmul` uses one slot, so pass 1 when no pool is involved.
- `gemm.Packed(cfg).matmulParallel(pool, ws, a, b, c)` has the `matmul` contract plus a `*Pool`, and needs a workspace with at least `pool.size()` slots. Each worker takes a contiguous range of C rows (whole micro-tile rows); B panels are packed in parallel. It uses `min(pool.size(), row tiles, 2·m·n·k / 32768)` workers and runs serially below two. For every pool size, results are bitwise equal to the serial `matmul` of the same config. Use `gemm.parallel_config` (the default with `mc = 192`), whose results are also bitwise equal to serial `Packed(default_config).matmul`, because `mc` does not change the arithmetic.
- `ops.tensordot(allocator, ws, a, axes_a, b, axes_b)` follows `numpy.tensordot`: it contracts `axes_a[i]` with `axes_b[i]` and returns a new contiguous `Tensor` with a's free axes followed by b's. It permutes and merges the operands into one GEMM and clones an operand only when its axes cannot merge. `ws` is a caller-owned `ops.ContractWorkspace`, reusable across calls. A repeated or out-of-range axis returns `InvalidAxis`. Mismatched axis counts or contracted sizes return `ShapeMismatch`, and an output rank above 8 returns `RankTooLarge`. The result matches the naive contraction within the dot-product bound, with k the product of the contracted sizes.

## Energy drift (RK4)

`zig build demo -Doptimize=ReleaseSafe`: double pendulum (unit masses and lengths, g = 9.81), theta1 = theta2 = 2 rad from rest, 20 s. RK4 is not symplectic, so energy drifts; drift falls about 10^4 per 10x smaller step.

| dt | steps | max \|E - E0\| / \|E0\| |
|---|---|---|
| 1e-2 | 2,000 | 1.7e-4 |
| 1e-3 | 20,000 | 1.1e-8 |
| 1e-4 | 200,000 | 1.3e-12 |
