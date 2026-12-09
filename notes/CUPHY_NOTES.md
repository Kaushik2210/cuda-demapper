# How cuPHY's soft demapper works, and how mine differs

Source read: `cuPHY/src/cuphy/soft_demapper/` (`soft_demapper.cu`, `soft_demapper.cuh`,
`soft_demapper_tables.cuh`) and the MATLAB reference `5GModel/nr_matlab/pxsch/cuPhySoftDemapper.m`
plus `table_QAM16_LLR.txt`, from the `main` branch of
[NVIDIA/aerial-cuda-accelerated-ran](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
(Apache-2.0), read on 2026-12-09. Line numbers refer to that snapshot and will drift.

**Not read:** the per-modulation fetch code in the second half of `soft_demapper.cuh`
(`soft_demapper_any` and the QAM-specific specialisations), the host-side tensor/stream
plumbing, and any test bench. I did not run cuPHY, so nothing below is measured. Where I infer
rather than read, it says "inferred".

## The pipeline in one paragraph

The demapper turns equalised QAM symbols into one LLR per bit. cuPHY does it with **one thread
per symbol**, and instead of computing distances to constellation points it does **two
table lookups per symbol (one per I/Q axis) in a GPU texture**, then scales by the inverse
noise variance and writes the LLRs out.

## What cuPHY does

1. **One thread per symbol, grid y = column.** `SYMBOL_IDX = blockIdx.x * blockDim.x + threadIdx.x`,
   `COLUMN_IDX = blockIdx.y` (`soft_demapper.cu` ~L107-108). The host launches `blkDim(1024)` and
   `grdDim(ceil(NUM_SYMBOLS/1024), NUM_COL)` (~L219-220). The second grid dimension carries the
   independent columns, so a whole slot is one launch.
2. **Per-axis LLR tables in a mipmapped texture.** The constructor (~L60-90) builds one texture
   with 4 mip levels and 4 half-precision channels, width 32: level 0 holds the 256-QAM table,
   level 1 64-QAM, level 2 16-QAM, level 3 QPSK (BPSK reuses QPSK's level). Because a Gray-mapped
   QAM LLR for an I bit depends only on the I component, the same table serves I and Q.
3. **Texture hardware does the interpolation.** The descriptor (~L28-45) uses linear filtering,
   normalised coordinates, point-filtered mip levels and `cudaAddressModeClamp`. The symbol value
   is converted to a texture coordinate with one multiply-add `m*x + b` (`QAM_traits<>` in the
   `.cuh`, constants in `__constant__` memory indexed by bits per symbol). Four channels per
   texel means one fetch gives all PAM bits of one axis (inferred from the `tex_result_v4` type
   and the 4-channel format).
4. **Modulation order is a runtime argument** (`QAM_bits`): constants and mip level come from
   small `__constant__` arrays indexed by it, so one kernel serves all orders.
5. **Noise scaling** is a multiply by the inverse *PAM* noise variance, `2 / QAM variance`
   (kernel comment ~L119-122). The fp16 path does it with packed `__hmul2`.
6. **Precision options.** Symbols in as `float` complex or `__half2`; LLRs out as `float`,
   `__half`, or FP8 (e4m3 / e5m2). Eight `(symbol type, LLR type)` combinations are dispatched
   on the host (~L226-326).
7. **Vectorised output.** An `LLR_group<T, N>` union holds up to 8 LLRs and writes them with
   one wide store (e.g. `float4`, `uint2`) instead of one store per bit.
8. **LLR convention: positive means bit 0.** Inferred from the published table by hand: for
   16-QAM at x = -8A the first PAM column is -2.8, which is what `(d1^2 - d0^2)/2` gives
   when bit 0 is the positive side (TS 38.211). My generated table matches NVIDIA's
   `table_QAM16_LLR.txt` to 1e-5, which also checks this. **Sionna uses the opposite sign**
   (positive means 1), so anything bridging the two needs a sign flip.

## What mine does, and the differences

| | cuPHY | mine (`demapper/kernels.py`) |
|---|---|---|
| Thread mapping | 1 thread per symbol, 1024/block, grid y = column | 1 thread per symbol, block size a parameter, 1-D grid |
| Algorithm | 2 table lookups per symbol | `brute`: scan all 2^m points per bit; `lut_*`: 2 lookups per symbol |
| Table storage | texture (cached, hardware interpolation) | `lut_global`: global memory; `lut_shared`: copied to shared memory per block |
| Interpolation | by the texture unit | manual lerp in the kernel |
| Out-of-range input | clamped by address mode | clamped in code (`min`/`max`) to match |
| Modulation order | runtime argument, one kernel | one table argument; table size sets the order |
| Precision | fp32, fp16, FP8 out; fp32 or fp16 in | fp32 only |
| Output stores | vectorised, up to 8 LLRs | one scalar store per LLR, stride m between threads |
| Columns / batching | grid y dimension | none: caller flattens |

**Why the table works at all:** the max-log LLR of one axis is piecewise linear in the axis value
with kinks at even multiples of A, and the table nodes sit exactly on even multiples of A, so
linear interpolation between nodes reproduces it *exactly* inside the table range. My tests
confirm table lookup equals brute force to 1e-9 (`test_lut_equals_brute_force_inside_table_range`).

**A consequence worth knowing:** outside the table range (|x| beyond N*A) the clamp saturates the
LLR, whereas the exact max-log LLR keeps growing linearly. For a symbol that far out the
reliability is capped. `test_lut_clamps_far_outside_table...` demonstrates it. At normal operating
points few symbols land there; I have not measured the effect on BLER.

## Ideas for my kernels once I have a GPU (untested guesses)

- Vectorise the stores (write `m` consecutive floats per thread as `float2`/`float4`) so a warp's
  writes coalesce better. cuPHY does this.
- Use `__half2` arithmetic for the fp16 path.
- Try `lut_global` vs `lut_shared` vs a texture/constant-memory table: the table is at most
  32 x 4 floats, so it fits in cache either way and shared memory may not win.
- Sweep block size (`benchmark_gpu.py` does).
- Profile with Nsight Compute to see whether the kernel is memory-bound (likely, at about
  8 + 4m bytes moved per symbol and a few flops) before optimising arithmetic.
