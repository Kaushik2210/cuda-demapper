# CUDA soft QAM demapper (and what cuPHY does differently)

Phase 4 of my NVIDIA Aerial / 6G learning path: write a PHY kernel in CUDA. I wrote a soft
QAM demapper (bits from received symbols, as LLRs) in three versions, checked them against a
reference, and read NVIDIA's cuPHY demapper to write down how it differs.

**Status, stated plainly:** I wrote and tested the kernels in Numba's CUDA *simulator* on a
laptop with no NVIDIA GPU. A friend then ran them on his **RTX 5060**: all 45 tests pass there
and the kernel timings are below. They come from one run on one borrowed PC. **There are no Nsight
profiles yet**, so where the timings say "why", I am guessing.

Earlier phases:
[ofdm-from-scratch](https://github.com/Kaushik2210/ofdm-from-scratch) ·
[nr-resource-grid](https://github.com/Kaushik2210/nr-resource-grid) ·
[sionna-channel-estimation](https://github.com/Kaushik2210/sionna-channel-estimation) ·
[ldpc-benchmark](https://github.com/Kaushik2210/ldpc-benchmark)

## What is in here

| File | What |
|---|---|
| `demapper/qam.py` | 5G NR (TS 38.211) QAM mapping for QPSK/16/64/256-QAM, a brute-force max-log reference demapper, per-axis LLR tables, and a NumPy table-lookup demapper |
| `demapper/kernels.py` | Three Numba CUDA kernels: `brute`, `lut_global`, `lut_shared` |
| `notes/CUPHY_NOTES.md` | How cuPHY's soft demapper works (texture tables, thread mapping, fp16/FP8, vectorised stores) vs mine |
| `benchmark_cpu.py` | NumPy brute force vs table lookup (runs anywhere) |
| `benchmark_gpu.py` | CUDA-event timing of the three kernels (needs an NVIDIA GPU; results in `results/gpu_benchmark.md`) |
| `cuda/demapper.cu`, `benchmark_raw.py` | The same three kernels in plain CUDA C++, compiled at run time with NVRTC; a runner that checks them against the NumPy reference and times them (**written, not yet run on a GPU**) |
| `tests/` | 49 tests, including checks that the C++ compiles and has no float64 instructions |

LLR convention: positive means bit 0, the same as NVIDIA's reference tables. Sionna uses the
opposite sign, which matters if you connect these to a Sionna or pyAerial pipeline.

## The three kernels

* **`brute`**: each thread takes one symbol and, for every bit, scans all 2^m constellation points
  for the nearest point with that bit 0 and with that bit 1. 256 points per bit for 256-QAM.
* **`lut_global`**: cuPHY's idea. The LLR of one axis is a piecewise-linear function of the axis
  value, so a tiny table (4 to 32 nodes) with linear interpolation reproduces it *exactly*.
  Each thread does two lookups per symbol instead of a scan.
* **`lut_shared`**: the same, but each block first copies the table into shared memory, with
  the `__syncthreads()` placed before the bounds check so no thread skips the barrier.

## Results

### Correctness (measured)

All 45 tests pass. Highlights:
* Generated 16-QAM table equals NVIDIA's published `table_QAM16_LLR.txt` to 1e-5.
* Table lookup equals the brute-force reference to 1e-9 inside the table range, for every modulation.
* All three CUDA kernels match the reference to float32 precision (about 1e-7 relative) for all four
  modulations, including awkward sizes (1, 63, 64, 65 symbols with block size 64) and a block
  smaller than the table (so the cooperative shared-memory copy has to loop).
* The same 45 tests also pass on a real GPU (RTX 5060, Windows, `numba-cuda`), not only in the
  simulator.

### Algorithm speed on CPU (measured, NumPy, 20,000 symbols)

| bits/symbol | points | brute force | table lookup | speedup |
|---|---|---|---|---|
| 2 (QPSK) | 4 | 3.2 ms | 2.7 ms | 1.2x |
| 4 (16-QAM) | 16 | 32.7 ms | 7.5 ms | 4.4x |
| 6 (64-QAM) | 64 | 201.4 ms | 16.8 ms | 12.0x |
| 8 (256-QAM) | 256 | 1154.0 ms | 13.7 ms | 84.0x |

The brute-force cost grows with the number of constellation points and the table lookup barely
does. That is the reason cuPHY uses tables. This is a CPU/NumPy comparison of two algorithms,
not a GPU result. See [results/cpu_benchmark.md](results/cpu_benchmark.md).

### GPU speed (measured, RTX 5060, 4,194,304 symbols)

Kernel time only (CUDA events, 20 repeats, block size 256), data already on the GPU. One run on
one machine. Full table with five block sizes: [results/gpu_benchmark.md](results/gpu_benchmark.md).

| bits/symbol | brute | lut_global | lut_shared | fastest |
|---|---|---|---|---|
| 2 (QPSK) | 0.207 ms | 1.698 ms | 1.535 ms | brute, 7x faster than the tables |
| 4 (16-QAM) | 1.143 ms | 2.094 ms | 1.861 ms | brute, 1.6x |
| 6 (64-QAM) | 6.220 ms | 2.473 ms | 2.242 ms | lut_shared, 2.8x |
| 8 (256-QAM) | 32.401 ms | 2.748 ms | 2.598 ms | lut_shared, 12x |

What the numbers say:

* **The table only wins from 64-QAM up.** On the CPU it won at every size (above). On this GPU the
  brute-force kernel is faster for QPSK and 16-QAM, because with 4 or 16 points the scan is
  cheap and the table kernels pay for something else (my guess; see the last point).
* **Brute force scales with the number of points; the table does not.** Brute goes 0.2 → 32 ms
  from QPSK to 256-QAM, the table kernels only 1.5 → 2.6 ms.
* **Shared memory helps a little**: `lut_shared` is 5 to 11% faster than `lut_global`, not the big
  jump I expected. The table is small and probably cached anyway (my guess).
* **Block size barely matters** (64 to 1024 threads stay within about 15%).
* **The table kernels are not limited by memory speed.** Brute-force QPSK moves 324 GB/s, the table
  kernels only 40 to 66 GB/s. So something else is slow in them. I have not profiled it.
* **My best guess, found afterwards by reading the code:** the table kernels used bare `2.0` and
  `1.0` constants, which Numba computes in float64, and a GeForce card does float64 at about 1/64
  of its float32 speed. The brute-force kernel had no such constants. Numba's type inference
  agrees (20 float64 mentions in the lookup function against 6 after rewriting it), but I have
  not seen the GPU code or profiled it. **The kernels are now fixed to use float32 only; the timings
  above are from the older version and still need a rerun** to show whether the guess was right.

To rerun: on a machine with an NVIDIA GPU and driver,

```bash
pip install "numpy<2.5" pytest "numba-cuda[cu12]"    # numba-cuda breaks on NumPy 2.5
python benchmark_gpu.py                   # writes results/gpu_benchmark.md
nsys profile -o demapper python benchmark_gpu.py     # timeline
ncu --set full -k regex:lut_ python benchmark_gpu.py --quick   # kernel metrics
```

[colab.ipynb](colab.ipynb) does the same on a free Colab GPU (not tried). Still open from the
roadmap: Nsight profiles of the table kernels.

### Plain CUDA C++ version

`cuda/demapper.cu` is the same three kernels in CUDA C++. What is proven without a GPU: it
compiles with NVRTC for several GPU generations, and the compiled code has **zero float64
instructions**. `tests/test_cuda_source.py` checks this, and also that the check can fail: one
bare `2.0` literal in the source adds 10 float64 instructions. I also ported the C++ line for line
to NumPy and it matches the reference to about 4e-5. What is **not** proven: that it runs on a GPU,
and how fast it is. `python benchmark_raw.py` does both on a machine with a GPU and CuPy.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q            # uses the CUDA simulator automatically if no GPU is found
python benchmark_cpu.py
```

## What I learned

* **Tables beat arithmetic when the function is piecewise linear.** Putting the nodes where the
  kinks are makes the interpolation exact, not approximate, and removes the scan over the
  constellation. (On the GPU this only paid off from 64-QAM up; for QPSK and 16-QAM the plain
  scan was faster.)
* **`__syncthreads()` and early returns interact.** A thread that returns before the barrier
  can hang or corrupt a real GPU block. The bounds check goes after the barrier. The simulator
  would not necessarily catch a violation; real hardware may.
* **Shared arrays have a fixed size at compile time**, so a helper that reads `table.shape` sees
  the padded size, not the real one. I hit this and now pass the real size explicitly.
* **cuPHY's table has a side effect:** values beyond the table edge are clamped, so LLRs
  saturate where the exact max-log LLR would keep growing. I have not measured whether that
  matters for block error rate.
* **Conventions again:** this phase's tables agree with cuPHY's, which is positive = bit 0, and
  Phase 3's Sionna decoder expects the opposite. Worth a test at every boundary.
