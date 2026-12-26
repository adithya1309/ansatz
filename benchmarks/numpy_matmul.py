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

SHAPES = [(64, 64, 64), (128, 128, 128), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024),
          (2048, 2048, 2048), (4096, 256, 256), (2048, 2048, 64)]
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


def fma_peak():
    if THREADS > 1:
        path = RESULTS / "gemm_parallel-znver4.csv"
        if not path.exists():
            return None
        for line in path.read_text().splitlines():
            fields = line.split(",")
            if fields[0] == "fma_peak" and int(fields[1]) == THREADS:
                return float(fields[8])
        return None
    path = RESULTS / "matmul-znver4.csv"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith("# fma_peak_gflops:"):
            return float(line.split(":")[1])
    return None


def main():
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    peak = fma_peak()
    rng = np.random.default_rng(4)
    lines = [
        f"# date: {datetime.date.today()}",
        f"# numpy: {np.__version__}",
        f"# python: {platform.python_version()}",
        f"# blas: {blas.get('name')} {blas.get('version')}",
        f"# threads: {THREADS}",
        f"# power_scheme: {scheme}",
        f"# fma_peak_gflops: {peak}",
        "kernel,m,n,k,median_ns,q1_ns,q3_ns,gflops,pct_peak",
    ]
    for m, n, k in SHAPES + ([(256, 4096, 256)] if THREADS > 1 else []):
        a = rng.uniform(-1, 1, (m, k))
        b = rng.uniform(-1, 1, (k, n))
        c = np.empty((m, n))
        med, q1, q3 = measure(lambda: np.matmul(a, b, out=c))
        gflops = 2 * m * n * k / med
        pct = f"{100 * gflops / peak:.1f}" if peak else ""
        lines.append(f"numpy,{m},{n},{k},{med:.0f},{q1:.0f},{q3:.0f},{gflops:.3f},{pct}")
        print(f"numpy {m}x{n}x{k}: {gflops:.2f} GFLOP/s")
    RESULTS.mkdir(exist_ok=True)
    name = "matmul-numpy.csv" if THREADS == 1 else f"matmul-numpy-t{THREADS}.csv"
    (RESULTS / name).write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()
