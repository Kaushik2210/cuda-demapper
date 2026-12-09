"""CPU speed of the two demapping algorithms in NumPy: brute force vs per-axis table lookup.

    python benchmark_cpu.py

This measures the ALGORITHM change that cuPHY also makes (scan the whole constellation per
bit vs two small table lookups per symbol), not any GPU speed. Writes results/cpu_benchmark.md.
"""
import time
from pathlib import Path

import numpy as np

from demapper.qam import SUPPORTED_BITS, lut_llr, modulate, reference_llr

N = 20_000
NOISE_VAR = 0.02
OUT = Path(__file__).parent / "results" / "cpu_benchmark.md"


def best_of(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for m in SUPPORTED_BITS:
        bits = rng.integers(0, 2, (N, m))
        y = modulate(bits, m) + np.sqrt(NOISE_VAR / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        t_brute = best_of(lambda: reference_llr(y, m, NOISE_VAR))
        t_lut = best_of(lambda: lut_llr(y, m, NOISE_VAR))
        err = np.abs(reference_llr(y, m, NOISE_VAR) - lut_llr(y, m, NOISE_VAR)).max()
        rows.append((m, 2 ** m, t_brute, t_lut, err))
        print(f"{m} bits: brute {t_brute * 1e3:7.1f} ms, table {t_lut * 1e3:6.1f} ms, "
              f"speedup {t_brute / t_lut:5.1f}x, max diff {err:.1e}", flush=True)

    md = ["# CPU benchmark: brute force vs table lookup (NumPy)", "",
          f"{N:,} noisy symbols per row, best of 3 runs, noise variance {NOISE_VAR}. "
          "Single-threaded NumPy on a laptop CPU; this compares two algorithms, not GPU speed.", "",
          "| bits/symbol | constellation points | brute force | table lookup | speedup | max LLR difference |",
          "|---|---|---|---|---|---|"]
    for m, pts, tb, tl, err in rows:
        md.append(f"| {m} | {pts} | {tb * 1e3:.1f} ms | {tl * 1e3:.1f} ms | {tb / tl:.1f}x | {err:.1e} |")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
