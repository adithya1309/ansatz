# ansatz: a CPU tensor engine for Lagrangian mechanics, written from scratch in Zig

## Abstract

ansatz is a numerical computing engine I built to connect two things: analytical mechanics and the low-level computing underneath it. The engine has four layers:
- strided f64 tensors
- SIMD, cache-blocked and multithreaded kernels
- dense linear algebra: matrix multiply, LU, Cholesky and two symmetric eigensolvers
- forward-mode automatic differentiation, which turns a Lagrangian L(q, q̇) into equations of motion, normal modes and inertia tensors

It uses only the Zig standard library. On a Ryzen 9 8945HS laptop, the matrix multiply runs within noise of OpenBLAS on one thread and reaches 365 GFLOP/s on eight. The symmetric eigensolver beats NumPy up to n = 1024 on 8 threads, and the oscillator-chain normal modes match their analytic values to within a fraction of N·eps. About 70 design decisions were each measured with and without the change before being kept. I did not write the code myself: it was written by Claude Code under my direction. My next step is to take it apart and rewrite it from scratch.

## 1. Motivation

I took an analytical mechanics class that I thoroughly enjoyed, and I wanted to take a first step into computational physics.

Two things pulled me toward this project. The first is matrices. I am not confident in linear algebra, but I am interested in it, especially in objects like the inertia tensor, where a matrix describes something physical about how a body rotates. Building the linear algebra myself, rather than calling a library, seemed like the way to actually understand it: what an eigenvector of the inertia tensor means, what it costs to solve M q̈ = f, and why some algorithms are accurate and others are not.

The second is systems programming. I wanted to learn low-level design at the same time: memory layout, caches, SIMD, threads. Zig suited this because nothing is hidden. Memory is allocated explicitly, vectors are a language type, and there is no runtime between the code and the machine.

The Lagrangian formulation ties the two together. If a program can differentiate L, it can derive a system's equations of motion by itself. Getting from that idea to a working simulation runs through automatic differentiation, linear solves, eigenvalue problems, and the work of making all of them fast.

The name comes from my analytical mechanics professor, Gabe, who used it constantly when solving oscillators and coupled oscillators: an ansatz is an educated guess at the form of a solution, which you then check. It fits twice. The oscillator-chain normal modes in this project are checked against exactly that kind of guess, and this whole version is my ansatz too, a first attempt that I am going to take apart and rebuild.

## 2. System overview

| Layer | Contents | Source |
|---|---|---|
| Tensors | f64, row-major, strided views with broadcasting, slicing and transposes; rank up to 8 with metadata stored inline | `src/tensor.zig` |
| Kernels | elementwise ops and reductions, each with a scalar reference and a SIMD fast path; `tensordot` | `src/ops.zig` |
| Matrix multiply | a ladder from naive loops to a GotoBLAS-style packed kernel with an 8×24 register tile; parallel over rows of C | `src/gemm.zig` |
| Threads | persistent fork-join pool that spins, then sleeps on a futex; on Windows, one thread pinned per physical core | `src/pool.zig` |
| Linear algebra | blocked LU with partial pivoting, Cholesky, triangular solves, all built on the packed multiply | `src/linalg.zig` |
| Eigensolvers | blocked Householder tridiagonalization plus implicit QL; parallel Jacobi as the reference; the generalized problem A x = λ B x | `src/eig.zig` |
| Differentiation | `Dual(T)` numbers; nesting them gives exact second derivatives | `src/dual.zig` |
| Mechanics | accelerations from any Lagrangian, RK4, linearization, normal modes, N-link pendulum chain, point-cloud inertia | `src/mechanics.zig` |

The engine is about 6,200 lines of Zig with 121 tests. The API contracts (shapes, errors, aliasing rules and error bounds) are in [docs/contracts.md](docs/contracts.md). The spec and milestones are in [docs/spec.md](docs/spec.md).

## 3. Method

The work followed seven milestones:
1. tensor core
2. reference operations
3. dual numbers and Lagrangian dynamics
4. kernel engine
5. parallel execution
6. blocked linear algebra
7. applications

Each milestone was planned, built, tested and reviewed before the next began. Four rules held throughout.

**Every design decision is measured both ways.** Tile sizes, blocking, threading strategy, algorithm choice, even how to center a sum: each option was implemented and benchmarked over two runs on two CPU targets (native AVX-512, and AVX2 via `-Dcpu=x86_64_v3`). Options were compared by the geometric mean of their worst-case times relative to the best. Gaps under 3% count as noise. For decisions that affect accuracy, the error is recorded as a multiple of n·eps, and an option with more than 10× the error loses unless it is over 20% faster. Losing code is deleted. Each decision's data is in `benchmarks/results/` (169 CSVs), and its reasoning is in [docs/benchmarks.md](docs/benchmarks.md).

**Every fast kernel keeps a slow reference.** Each SIMD, blocked or threaded kernel must agree with a plain scalar version within a documented bound. Where the arithmetic allows it, the bound is bitwise equality: for example, the parallel matrix multiply equals the serial one for every thread count.

**The tests are checked too.** Kernels were broken on purpose (a wrong sign, a wrong index, a skipped step) to confirm that a test catches each break. Every allocating function is also run under an allocator that fails at each allocation in turn, to check that nothing leaks.

**No performance claim without a reproducible benchmark.** Each number is a median with its interquartile range. Each CSV header records the build, the CPU target and the power state, and every run was on AC power with the laptop kept awake.

## 4. Results

All numbers are f64 on a Ryzen 9 8945HS (Zen 4, 8 cores, 16 threads), Windows 11, Zig 0.17.1 ReleaseFast. The comparison is NumPy 2.5.5 with OpenBLAS 0.3.34. Runs of the same configuration differ by up to about 10%, so smaller differences are not claimed.

### 4.1 Kernels

| Operation | Result |
|---|---|
| Matrix multiply, 1 thread | 60-66 GFLOP/s, 73-83% of the measured FMA peak; 0.93-1.05× OpenBLAS from 128³ up |
| Matrix multiply, 8 threads | 365 GFLOP/s at 2048³; 34-60% ahead of OpenBLAS at 256³ and 2048³, behind on short-wide shapes |
| Elementwise ops | `add` and `mul` match NumPy from 10⁵ elements; ahead on `sqrt` and `sum`; 2.7× slower on `exp`, which still calls scalar libm |
| `tensordot` | 0.79-1.12× NumPy |

### 4.2 Linear algebra

| Operation | Result |
|---|---|
| Linear solve | ahead of NumPy on 8 threads at every size measured; mixed at 1 thread |
| Cholesky | ahead of NumPy at 1 and 8 threads |
| LU scaling | only 2.5× from 1 to 8 threads at n = 4096, because the panel factorization is serial |
| Symmetric eigensolver | about 1·n·eps error from n = 64 to 2000; faster than NumPy on 8 threads up to n = 1024 (131 vs 158 ms), 3× slower at n = 2000 |

The eigensolver loses at large n because every QL sweep streams the eigenvector matrix through memory. LAPACK uses divide and conquer there instead, which moves that work into matrix multiplies.

### 4.3 Physics

| Experiment | Result |
|---|---|
| Double pendulum, RK4, 20 s | energy drift 1.7e-4, 1.1e-8 and 1.1e-12 at dt = 1e-2, 1e-3 and 1e-4: about 10⁴ less per 10× smaller step, as fourth order predicts |
| Oscillator chain, N = 2000 | normal modes in 1.4 s on 8 threads; every frequency within 0.25·N·eps·ω_max of 2√(k/m)·sin(kπ/(2(N+1))), every mode shape within 5e-14 of the analytic one |
| N-link pendulum chain | cost per RK4 step grows as N^2.97 (predicted: N³); 64 ms per step at N = 256 on 8 threads |
| Inertia from point clouds | 10⁷ points in 6.8 ms (47 GB/s); Monte Carlo cubes, spheres and cylinders converge to their textbook tensors at 1/√N |

The equations of motion are never written by hand. `accelerations` builds the mass matrix M = ∂²L/∂q̇² and the force terms from nested dual numbers, then solves M q̈ = ∂L/∂q - (∂²L/∂q̇∂q) q̇ by Cholesky. The pendulum-chain tests check that a 1-link and a 2-link chain reproduce the hand-derived pendulum and double pendulum.

## 5. Limitations

This is a learning prototype, not a library. It is f64 only, CPU only, and tested on one Windows laptop. The main known gaps:
- the eigensolver trails divide and conquer at large n
- LU and Cholesky scale poorly past a few threads
- there are no vectorized transcendentals
- the 2048³ multiply levels off at 62-70% of the 8-thread peak for reasons I have not profiled

RK4 is not symplectic, so energy drifts over long runs. The drift is small at the step sizes tested, which is why I did not add a symplectic integrator.

## 6. How this was built

I did not write this code. It was written by [Claude Code](https://claude.com/claude-code), Anthropic's coding agent, working under my direction. I set the goals and scope, chose between the options it laid out at each milestone, required that every design decision be measured both ways, and reviewed each milestone before the next.

Claude Code was a very useful tool in three ways:
- **Testing decisions.** Measuring every decision with and without the change is a lot of work by hand. Claude Code wrote each variant, ran the benchmark rounds, analyzed the results and deleted the losers. That made it practical to settle about 70 decisions with data instead of guesses.
- **Research.** It found and explained the standard algorithms (GotoBLAS packing, blocked Householder reduction, implicit QL with a Wilkinson shift, nested dual numbers) and how LAPACK and OpenBLAS approach the same problems.
- **Review.** A final review pass found seven real bugs, among them an eigensolver that silently lost accuracy on matrices with very small or very large entries. Each fix came with a test that failed before it.

Because I did not write it, I do not yet understand all of it. My next step is to take ansatz apart and write it again from scratch myself, using this version as the reference to check my own against.

## 7. Reproducing

Zig 0.17.1 is required (pinned in `build.zig.zon`):
- Windows x86_64 download: `https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip`
- SHA256: `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e`

```powershell
zig build test                                   # Debug
zig build test -Doptimize=ReleaseSafe
zig build test -Dcpu=x86_64_v3                   # AVX2 code paths
zig fmt --check .
zig build demo -Doptimize=ReleaseSafe            # double pendulum energy drift
zig build bench -Doptimize=ReleaseFast -- all    # or one suite: roofline, matmul, tiles, elementwise,
                                                 # contract, parallel, gemm_parallel, linalg, apps
uv run --with numpy python benchmarks/numpy_matmul.py
uv run --with numpy python benchmarks/numpy_elementwise.py
uv run --with numpy python benchmarks/numpy_linalg.py 8
```

Run benchmarks on AC power with the machine kept awake, since sleep and power-saving states corrupt long runs. Results go to `benchmarks/results/`.
