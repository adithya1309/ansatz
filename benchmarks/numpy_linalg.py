import os
import sys

THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = str(THREADS)

import datetime
import pathlib
import platform
import subprocess
import time

import numpy as np

RESULTS = pathlib.Path(__file__).parent / "results"
FACTOR_SIZES = [256, 512, 1024, 2048, 4096]
EIGH_SIZES = [64, 128, 256, 512, 1024, 2000]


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


def main():
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    rng = np.random.default_rng(4)
    lines = [
        f"# date: {datetime.date.today()}",
        f"# numpy: {np.__version__}",
        f"# python: {platform.python_version()}",
        f"# blas: {blas.get('name')} {blas.get('version')}",
        f"# threads: {THREADS}",
        f"# power_scheme: {scheme}",
        "# gflops uses nominal flops: solve 2n^3/3, cholesky n^3/3, eigh n^3",
        "kernel,threads,n,median_ns,q1_ns,q3_ns,gflops",
    ]

    def row(kernel, n, stats, flops):
        med, q1, q3 = stats
        lines.append(f"{kernel},{THREADS},{n},{med:.0f},{q1:.0f},{q3:.0f},{flops / med:.3f}")
        print(f"numpy {kernel} n={n}: {med / 1e6:.3f} ms")

    for n in FACTOR_SIZES:
        a = rng.uniform(-1, 1, (n, n))
        b = rng.uniform(-1, 1, n)
        row("solve", n, measure(lambda: np.linalg.solve(a, b)), 2 * n**3 / 3)
        g = rng.uniform(-1, 1, (n, n))
        spd = g.T @ g + n * np.eye(n)
        row("cholesky", n, measure(lambda: np.linalg.cholesky(spd)), n**3 / 3)
    for n in EIGH_SIZES:
        s = rng.uniform(-1, 1, (n, n))
        s = np.tril(s) + np.tril(s, -1).T
        row("eigh", n, measure(lambda: np.linalg.eigh(s)), n**3)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"linalg-numpy-t{THREADS}.csv").write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()
