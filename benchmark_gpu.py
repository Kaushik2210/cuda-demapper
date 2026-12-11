"""GPU timing of the three demapper kernels. NOT YET RUN: written without access to a GPU.

    python benchmark_gpu.py            # on a machine with an NVIDIA GPU and CUDA drivers

Times only the kernel (CUDA events, data already on the device), so host<->device copies do
not hide the differences. For profiling, run under Nsight:

    nsys profile -o demapper python benchmark_gpu.py
    ncu --set full -k regex:lut_ python benchmark_gpu.py --quick

Writes results/gpu_benchmark.md. Refuses to run in the CPU simulator.
"""
import argparse
import platform
from pathlib import Path

import numpy as np

from demapper import kernels
from demapper.qam import SUPPORTED_BITS, modulate

OUT = Path(__file__).parent / "results" / "gpu_benchmark.md"
NOISE_VAR = 0.02


def time_kernel(cuda, name, d_re, d_im, consts, d_out, block, reps):
    for _ in range(3):                                           # warm-up (also triggers JIT compile)
        kernels.launch(name, d_re, d_im, consts, NOISE_VAR, d_out, block)
    cuda.synchronize()
    start, stop = cuda.event(), cuda.event()
    start.record()
    for _ in range(reps):
        kernels.launch(name, d_re, d_im, consts, NOISE_VAR, d_out, block)
    stop.record()
    stop.synchronize()
    return cuda.event_elapsed_time(start, stop) / reps          # ms per launch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if kernels.SIMULATED:
        raise SystemExit("No NVIDIA GPU found (Numba is in simulator mode); timings would be meaningless.")
    from numba import cuda

    n = 1 << (16 if a.quick else 22)
    blocks = (128,) if a.quick else (64, 128, 256, 512, 1024)
    rng = np.random.default_rng(0)
    rows = []
    for m in SUPPORTED_BITS:
        bits = rng.integers(0, 2, (n, m))
        y = modulate(bits, m) + np.sqrt(NOISE_VAR / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        d_re = cuda.to_device(y.real.astype(np.float32))
        d_im = cuda.to_device(y.imag.astype(np.float32))
        d_out = cuda.device_array(n * m, dtype=np.float32)
        # Upload the tables once; NumPy arguments would be copied to the GPU on every launch.
        consts = {k: cuda.to_device(v) if isinstance(v, np.ndarray) and v.ndim else v
                  for k, v in kernels.prepare(m).items()}
        for name in kernels.KERNELS:
            for block in blocks:
                ms = time_kernel(cuda, name, d_re, d_im, consts, d_out, block, 5 if a.quick else 20)
                gbs = n * (8 + 4 * m) / (ms * 1e-3) / 1e9          # bytes read + written per second
                rows.append((m, name, block, ms, n / (ms * 1e-3) / 1e9, gbs))
                print(f"m={m} {name:10s} block={block:4d} {ms:8.3f} ms  {rows[-1][4]:6.2f} Gsym/s  {gbs:7.1f} GB/s",
                      flush=True)

    gpu = cuda.get_current_device().name
    md = ["# GPU benchmark", "", f"GPU: {gpu.decode() if isinstance(gpu, bytes) else gpu}; {n:,} symbols; "
          f"kernel time only; host {platform.processor() or platform.machine()}.", "",
          "| bits | kernel | block | time | Gsymbols/s | effective GB/s |", "|---|---|---|---|---|---|"]
    for m, name, block, ms, gsym, gbs in rows:
        md.append(f"| {m} | {name} | {block} | {ms:.3f} ms | {gsym:.2f} | {gbs:.1f} |")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
