# ansatz specification (originally named tensr)

## Context
The original spec (from Sol 6.2) describes a Zig CPU tensor engine with AD and Lagrangian mechanics. It is ambitious and mostly sound, but it mixes two projects, has internal inconsistencies, and asks for metrics this machine can't produce. Decisions:
- **Platform: native Windows 11** (not Linux). Code uses only Zig std, so it stays portable.
- **Centrepiece: the kernel engine.** Mechanics and AD act as a validation demo and a source of real workloads.
- **Order: vertical slice first.** Get a double pendulum running end to end on scalar reference kernels early, then spend most of the effort on optimized kernels.

Hardware: a Ryzen 9 8945HS (Zen 4, 8C/16T, AVX-512 double-pumped, 32 KB L1d, 1 MB L2/core, 16 MB L3). 

## Critique of the original spec (what changes and why)
1. **Two projects in one.** A double pendulum needs none of SIMD/blocked/threaded GEMM. Fix: kernels are the main track. Linalg is built on top of GEMM (blocked LU/Cholesky, trailing updates through the engine's GEMM) so that kernel work pays off measurably. The mechanics scaling study (large oscillator chains) then uses that linalg.
2. **Inconsistency: eigensolver.** The spec lists it as an extension, but normal modes (13.2) and principal axes (13.1) need it. Fix: move a Jacobi symmetric eigensolver and the generalized problem (via Cholesky) into core.
3. **Zig has no operator overloading.** Lagrangians will be written as `a.mul(b).add(...)`. AD should be a comptime-generic `Dual(T)` so `Dual(Dual(f64))` gives second derivatives. AD works on scalar slices and doesn't depend on Tensor (as the spec asks); results such as M, C and gradients are written into f64 tensors.
4. **Arbitrary rank.** Cap at `max_rank = 8` with inline `[8]usize` shape/stride arrays. Views become plain values, and creating views or accessing elements never touches the heap.
5. **General contraction / einsum as separate kernels.** Implement them as TTGT (permute, then reshape, then GEMM) so every contraction reuses the optimized GEMM. Restricted einsum comes later as a thin layer.
6. **Metrics that are infeasible here.** Windows has no hardware counters through `perf`, and "SIMD utilization" isn't measurable. Replace both with a roofline: measured peak FMA throughput and measured copy bandwidth as ceilings, with every kernel reported as % of ceiling. Cache-miss counts are optional and manual, via AMD uProf.
7. **NumPy vs "established BLAS".** For matmul these are the same thing (NumPy calls OpenBLAS). Use NumPy only, via `uv run --with numpy`, log `numpy.show_config()`, and pin `OPENBLAS_NUM_THREADS`.
8. **NumPy as correctness oracle: not needed.** Correctness comes from invariants, residuals (`||Ax-b||`, `||PA-LU||`), randomized optimized-vs-reference cross-checks, analytic AD derivatives and hand-derived EOMs. `zig build test` needs no Python.
9. **Over-specified file tree** (separate shape/strides/view files, executor plus thread_pool). Start with few files and split only when a file actually hurts.
10. **Memory strategies to "investigate".** Only a GEMM packing workspace is clearly justified. Arenas and pools for temporaries are the caller's choice through the allocator parameter, so they need no engine code. Allocation counts come from a small counting-allocator wrapper (used by both tests and benchmarks).
11. **Laptop benchmarking noise.** Record AC power, Windows power mode and thermal state. Report median plus IQR, never a single best run.
12. **RK4 is not symplectic.** Energy drift is expected. Measure and report it rather than pre-building more integrators. Add implicit midpoint only if the results justify it.
13. **Zig std churn.** 0.16 and 0.17 reworked std around the `Io` interface. Check uncertain APIs (build system, threads, timers) against the installed `lib/std` source.

## Reworked milestones
Each milestone must compile, pass `zig build test` in Debug and ReleaseSafe, and pass `zig fmt --check`, before the next one starts.

| # | Milestone | Content | Acceptance |
|---|---|---|---|
| 1 | Tensor core | Owning `Tensor` plus non-owning `View`, shape/stride math with overflow checks, indexing, slice/select/permute/transpose/reshape/broadcast, strided iterator, copy/materialize, wrapping external buffers | Tests below pass, no leaks under `std.testing.allocator`, allocation-failure paths covered |
| 2 | Reference ops | Elementwise with broadcasting (alloc / out-param / in-place), reductions (pairwise sum, axis reductions), dot, outer, matvec, naive matmul, batched matmul, unblocked LU with partial pivoting plus solve, norms, identity/diag | Spec §15 invariants, residual tests, singular-matrix errors |
| 3 | Vertical slice | `Dual(T)` (+,-,*,/,pow,exp,log,sin,cos,sqrt), gradient/Jacobian/Hessian helpers, Lagrangian to (M, C, grad_q L) to LU solve to RK4. SHO, pendulum, double pendulum, cart-pendulum | Matches hand-derived EOMs to 1e-12. RK4 order-4 convergence verified. Energy drift reported |
| 4 | **Kernel engine (centrepiece)** | Bench harness and roofline ceilings. Matmul ladder: naive, then ikj, then cache-blocked, then packed GotoBLAS-style with `@Vector` register-blocked micro-kernel (AVX2 vs AVX-512 variants), with a packing workspace. SIMD elementwise/reductions. Contiguous vs strided traversal. TTGT contraction | Every variant matches the reference (randomized, odd/rectangular/non-contiguous shapes). Measured speedups and % of peak. Comparison with NumPy at 1 thread |
| 5 | Parallel execution | Persistent thread pool (std.Thread + Mutex/Condition), parallel GEMM over ic/jc blocks, parallel elementwise, deterministic partitioned reductions, single-thread cutoff chosen from measurements | Results match single-threaded output (bitwise for deterministic reductions). Scaling curve for 1-16 threads, with SMT effects noted |
| 6 | Linalg on kernels | Blocked LU and Cholesky (trailing update through GEMM), triangular solves, Jacobi symmetric eigensolver, generalized symmetric eig | Residual and orthogonality tests. Blocked vs unblocked speedup. Comparison with NumPy `solve`/`eigh` |
| 7 | Applications and scaling | Oscillator-chain normal modes up to N≈2000 (analytic ω_k = 2√(k/m)·sin(kπ/(2(N+1)))). Rigid-body inertia from point clouds as Xᵀdiag(m)X (cube, sphere, cylinder analytic checks). Cost per step for an N-link Lagrangian chain vs N | Documented accuracy and scaling plots/tables |

**Deferred:** reverse-mode AD, QR factorization, divide-and-conquer and MRRR eigensolvers, sparse, iterative solvers, NN inference, work stealing, arenas/pools without a measured need, and hardware cache counters. (M7 added a Householder tridiagonalization plus implicit QL eigensolver, because Jacobi took 61 s for the N = 2000 chain; Jacobi stays as the reference.)

## Fixed conventions
- **Zig:** 0.17.1 (latest stable, 2026-11-02). Download the Windows x86_64 zip to `C:\tools\zig-<ver>\`, add it to PATH, and record the version and SHA256 in README plus `.minimum_zig_version` in `build.zig.zon`.
- **Allocation:** Zig "unmanaged" style. Allocators are passed in and never stored, and `deinit(allocator)` frees.
- **Errors:** user-facing problems return errors (`ShapeMismatch`, `InvalidAxis`, `RankTooLarge`, `NotContiguous`, `Overflow`, `OutOfMemory`, later `Singular`). Programmer bugs are assertions checked in Debug/ReleaseSafe: out-of-bounds index, writing to a broadcast view, partially overlapping out/in.
- **Aliasing:** an out-param must not overlap inputs. The one exception is an exact same-layout alias for elementwise ops (in-place). Matmul output never aliases.
- **Tests:** inline `test` blocks, Arrange-Act-Assert, seeded `std.Random`, `std.testing.allocator` for leak detection, `std.testing.checkAllAllocationFailures` for OOM paths, float comparisons via `expectApproxEqRel/Abs` with documented tolerances.
- **Benchmarks (M4 onward):** `zig build bench -Doptimize=ReleaseFast [-Dcpu=...]`. Warm-up, then N repetitions, reporting median and IQR, written as CSV to `benchmarks/results/` with a metadata header (CPU, Zig version, optimize mode, CPU target, threads, power mode).

## Milestone 1 implementation plan
Files (minimal):
- `build.zig`, `build.zig.zon`: library module `ansatz`, `test` step. Check the 0.17 build API against the installed std.
- `src/root.zig`: public re-exports.
- `src/tensor.zig`: everything for M1, with inline tests. Split only if it grows unwieldy.
- `README.md`: build/test commands and the pinned Zig version.
- `docs/spec.md`: this reworked spec (critique, milestones, conventions).
- `.gitignore`: `zig-out/`, `.zig-cache/`.

Design:
```zig
pub const max_rank = 8;
pub const View = struct {
    data: []f64,               // entire backing storage; slice bounds give OOB checks for free
    offset: usize,
    rank: u8,
    shape: [max_rank]usize,
    strides: [max_rank]usize,  // element strides; 0 = broadcast axis
};
pub const Tensor = struct {    // owns a 64-byte-aligned contiguous buffer
    data: []align(64) f64,
    rank: u8,
    shape: [max_rank]usize,
};
```
API:
- `Tensor`: `init(alloc, shape)`, `zeros`, `full`, `fromSlice(alloc, shape, values)`, `deinit(alloc)`, `view()`.
- `View`: `fromSlice(data, shape)` (wrap an existing buffer, no ownership), `size`, `at(idx)`, `set(idx, v)`, `isContiguous`, `slice(axis, start, end, step)`, `select(axis, i)` (drops the axis), `permute(axes)`, `transpose()` (swap the last two axes), `reshape(shape)` (contiguous only, otherwise `NotContiguous`), `broadcastTo(shape)`, `copyTo(dst)` (strided, shapes must match), `clone(alloc)` (contiguous materialization).
- Strided index iterator: a fixed-size odometer with no heap. `copyTo` uses it now and M2 elementwise ops will reuse it.
- Size and stride products use `std.math.mul`/`add` and return `error.Overflow`.
- Rank 0 (scalar, size 1) and zero-length dimensions are allowed.

Tests (in `src/tensor.zig`):
- Strides for [2,3,4] = [12,4,1], and offset(i,j,k) = 12i+4j+k.
- Overflow: shape [2^40, 2^40] returns `error.Overflow`. Rank 9 returns `RankTooLarge`.
- at/set round trip. `transpose(transpose(A)) == A`. Permute followed by its inverse gives identity.
- Slice with step, slice of a transposed view, and select. All are checked against values computed by hand.
- Reshape: contiguous succeeds, transposed returns `NotContiguous`. Clone, then reshape, succeeds.
- broadcastTo gives zero strides and correct reads. Incompatible shapes return `ShapeMismatch`.
- copyTo from a non-contiguous source into a contiguous destination, and the reverse.
- `View.fromSlice` over a caller-owned array: the view mutates the caller's memory.
- Rank-0 and zero-size tensors.
- Every allocating function runs under `checkAllAllocationFailures`. Leaks are caught by `std.testing.allocator`.


