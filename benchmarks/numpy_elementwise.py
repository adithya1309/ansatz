import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import datetime
import pathlib
import platform
import subprocess
import time

import numpy as np

RESULTS = pathlib.Path(__file__).parent / "results"


def measure(fn):
    fn()
    t = time.perf_counter_ns()
    fn()
    single = time.perf_counter_ns() - t
    inner = max(1, -(-1_000_000 // max(single, 1)))
    count = 7 if single * inner > 2.5e8 else 21
    samples = []
    for _ in range(count):
        t = time.perf_counter_ns()
        for _ in range(inner):
            fn()
        samples.append((time.perf_counter_ns() - t) / inner)
    samples.sort()
    return samples[count // 2], samples[count // 4], samples[(3 * count) // 4]


def header():
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    return [
        f"# date: {datetime.date.today()}",
        f"# numpy: {np.__version__}",
        f"# python: {platform.python_version()}",
        f"# blas: {blas.get('name')} {blas.get('version')}",
        "# threads: 1",
        f"# power_scheme: {scheme}",
    ]


def copy_gbs(n):
    src = np.ones(n)
    dst = np.zeros(n)
    return 16 * n / measure(lambda: np.copyto(dst, src))[0]


def elementwise(rng):
    lines = header() + [
        "# bytes moved per element: binary 24, unary 16, reduction 8, broadcast binary 8 (output only); copy ceiling is np.copyto at the same n, 16 bytes per element",
        "kernel,layout,n,median_ns,q1_ns,q3_ns,gbs,pct_copy",
    ]

    def row(kernel, layout, n, stats, bytes_per_elem, copy):
        med, q1, q3 = stats
        gbs = bytes_per_elem * n / med
        lines.append(f"{kernel},{layout},{n},{med:.0f},{q1:.0f},{q3:.0f},{gbs:.3f},{100 * gbs / copy:.1f}")
        print(f"{kernel:<6} {layout:<11} n={n:<9} {gbs:8.2f} GB/s ({100 * gbs / copy:.0f}% of copy)")

    for n in (1_000, 100_000, 10_000_000):
        copy = copy_gbs(n)
        a = rng.uniform(0.1, 2, n)
        b = rng.uniform(0.1, 2, n)
        c = np.empty(n)
        row("add", "contiguous", n, measure(lambda: np.add(a, b, out=c)), 24, copy)
        row("mul", "contiguous", n, measure(lambda: np.multiply(a, b, out=c)), 24, copy)
        row("sqrt", "contiguous", n, measure(lambda: np.sqrt(a, out=c)), 16, copy)
        row("exp", "contiguous", n, measure(lambda: np.exp(a, out=c)), 16, copy)
        row("sum", "contiguous", n, measure(lambda: a.sum()), 8, copy)
        row("max", "contiguous", n, measure(lambda: a.max()), 8, copy)

    for side in (316, 3162):
        n = side * side
        copy = copy_gbs(n)
        a = rng.uniform(-1, 1, (side, side))
        b = rng.uniform(-1, 1, (side, side))
        c = np.empty((side, side))
        col = rng.uniform(-1, 1, (side, 1))
        row_vec = rng.uniform(-1, 1, side)
        row("add", "transposed", n, measure(lambda: np.add(a.T, b, out=c)), 24, copy)
        row("add", "broadcast", n, measure(lambda: np.add(col, row_vec, out=c)), 8, copy)
    return lines


def contract(rng):
    lines = header() + ["kernel,shape,median_ns,q1_ns,q3_ns,gflops"]

    def row(kernel, shape, stats, flops):
        med, q1, q3 = stats
        lines.append(f"{kernel},{shape},{med:.0f},{q1:.0f},{q3:.0f},{flops / med:.3f}")
        print(f"{kernel:<16} {shape:<28} {flops / med:7.2f} GFLOP/s")

    for n in (64, 256, 512, 1024):
        a = rng.uniform(-1, 1, (n, n))
        b = rng.uniform(-1, 1, (n, n))
        row("np.tensordot", f"{n}x{n}x{n}", measure(lambda: np.tensordot(a, b, axes=([1], [0]))), 2 * n**3)

    a = rng.uniform(-1, 1, (128, 64, 64))
    b = rng.uniform(-1, 1, (64, 64, 128))
    a_swapped = rng.uniform(-1, 1, (64, 128, 64)).transpose(1, 0, 2)
    flops = 2 * 128 * 4096 * 128
    row("np.tensordot", "128x64x64 . 64x64x128", measure(lambda: np.tensordot(a, b, axes=([1, 2], [0, 1]))), flops)
    row("np.tensordot", "(64x128x64)^T . 64x64x128", measure(lambda: np.tensordot(a_swapped, b, axes=([1, 2], [0, 1]))), flops)
    return lines


def main():
    rng = np.random.default_rng(4)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "elementwise-numpy.csv").write_text("\n".join(elementwise(rng)) + "\n", newline="\n")
    (RESULTS / "contract-numpy.csv").write_text("\n".join(contract(rng)) + "\n", newline="\n")


if __name__ == "__main__":
    main()
