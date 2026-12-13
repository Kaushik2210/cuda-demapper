"""Plain CUDA C++ demapper kernels (cuda/demapper.cu): check them, then time them.

    python benchmark_raw.py            # needs an NVIDIA GPU and `pip install cupy-cuda12x[ctk]`
    python benchmark_raw.py --quick

NOT YET RUN on a GPU: written on a laptop without one. The source is compiled with NVRTC at
run time, so no Visual Studio or nvcc is needed. Same timing method and sizes as
benchmark_gpu.py (CUDA events, kernel only, data already on the GPU), so the two result files
can be compared line by line. Writes results/raw_cuda_benchmark.md.
"""
import argparse
import platform
import sys
from pathlib import Path

import numpy as np

from demapper.qam import SUPPORTED_BITS, build_table, constellation, lut_llr, modulate, norm_a, reference_llr
from demapper.rawcuda import load_source

OUT = Path(__file__).parent / "results" / "raw_cuda_benchmark.md"
NOISE_VAR = 0.02


def noisy(m, n, seed=0):
    rng = np.random.default_rng(seed)
    y = modulate(rng.integers(0, 2, (n, m)), m)
    return y + np.sqrt(NOISE_VAR / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


class Runner:
    def __init__(self, cp):
        self.cp = cp
        self.mod = cp.RawModule(code=load_source(), options=("--std=c++17",), backend="nvrtc")
        self.k = {name: self.mod.get_function(name + "_kernel") for name in ("brute", "lut_global", "lut_shared")}

    def setup(self, m, y):
        cp = self.cp
        pts, labels = constellation(m)
        _, table = build_table(m)
        self.m, self.n = m, len(y)
        self.re = cp.asarray(y.real.astype(np.float32))
        self.im = cp.asarray(y.imag.astype(np.float32))
        self.pre = cp.asarray(pts.real.astype(np.float32))
        self.pim = cp.asarray(pts.imag.astype(np.float32))
        self.labels = cp.asarray(labels.astype(np.int8))
        self.table = cp.asarray(table.astype(np.float32))
        self.n_nodes, self.k_bits = table.shape
        self.a = np.float32(norm_a(m))
        self.out = cp.empty(self.n * m, dtype=np.float32)

    def launch(self, name, block):
        grid = (self.n + block - 1) // block
        n = np.int32(self.n)
        if name == "brute":
            args = (self.re, self.im, self.pre, self.pim, self.labels, np.int32(self.pre.shape[0]),
                    np.int32(self.m), np.float32(1.0 / NOISE_VAR), self.out, n)
        else:
            args = (self.re, self.im, self.table, np.int32(self.n_nodes), np.int32(self.k_bits),
                    self.a, np.float32(2.0 / NOISE_VAR), self.out, n)
        self.k[name]((grid,), (block,), args)

    def time(self, name, block, reps):
        cp = self.cp
        for _ in range(3):
            self.launch(name, block)
        cp.cuda.Device().synchronize()
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        for _ in range(reps):
            self.launch(name, block)
        stop.record()
        stop.synchronize()
        return cp.cuda.get_elapsed_time(start, stop) / reps


def check(runner):
    """Compare every kernel with the NumPy reference, including sizes that are not a multiple of the block."""
    bad = []
    for m in SUPPORTED_BITS:
        for n in (1, 63, 65, 1000):
            y = noisy(m, n, seed=n)
            ref = {"brute": reference_llr(y, m, NOISE_VAR), "lut_global": lut_llr(y, m, NOISE_VAR),
                   "lut_shared": lut_llr(y, m, NOISE_VAR)}
            runner.setup(m, y)
            for name in ("brute", "lut_global", "lut_shared"):
                runner.launch(name, 64)
                got = runner.cp.asnumpy(runner.out).reshape(n, m)
                if not np.allclose(got, ref[name], rtol=1e-3, atol=1e-3):
                    bad.append(f"{name} m={m} n={n}: max error {np.abs(got - ref[name]).max():.3g}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    try:
        import cupy as cp
        cp.cuda.Device().compute_capability
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Needs an NVIDIA GPU, a driver and cupy-cuda12x ({type(e).__name__}: {e})")

    runner = Runner(cp)
    problems = check(runner)
    print("correctness:", "all match the NumPy reference" if not problems else problems)
    if problems:
        sys.exit("Kernels disagree with the reference; not timing them.")

    n = 1 << (18 if a.quick else 22)
    blocks = (128, 256, 512)
    gpu = cp.cuda.runtime.getDeviceProperties(0)["name"]
    rows = []
    for m in SUPPORTED_BITS:
        runner.setup(m, noisy(m, n))
        for name in ("brute", "lut_global", "lut_shared"):
            for block in blocks:
                ms = runner.time(name, block, 5 if a.quick else 20)
                gbs = n * (8 + 4 * m) / (ms * 1e-3) / 1e9
                rows.append((m, name, block, ms, n / ms / 1e6, gbs))
                print(f"m={m} {name:10s} block={block:4d} {ms:8.3f} ms  {gbs:7.1f} GB/s", flush=True)

    md = ["# Plain CUDA C++ benchmark", "",
          f"GPU: {gpu.decode() if isinstance(gpu, bytes) else gpu}; {n:,} symbols; kernel time only; "
          f"host {platform.processor()}.", "",
          "| bits | kernel | block | time | Gsymbols/s | effective GB/s |", "|---|---|---|---|---|---|"]
    md += [f"| {m} | {k} | {b} | {ms:.3f} ms | {g:.2f} | {gb:.1f} |" for m, k, b, ms, g, gb in rows]
    if not a.quick:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
