"""Soft QAM demapper as CUDA kernels (Numba), three versions of the same job.

    brute        every thread scans all 2^m constellation points per bit. The textbook baseline.
    lut_global   per-axis lookup table + linear interpolation, table read from global memory.
    lut_shared   same, but each block first copies the (tiny) table into shared memory.

All three: one thread per symbol, output layout out[symbol * m + bit], float32,
same LLR convention and ordering as demapper.qam (positive = bit 0, b0 I, b1 Q, b2 I, ...).

Without an NVIDIA GPU, Numba's CUDA simulator runs the same kernel code in Python. That
checks correctness (indexing, bounds, shared-memory logic) but says nothing about speed.
"""
import os
import shutil

if shutil.which("nvidia-smi") is None:
    os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")

import numpy as np  # noqa: E402
from numba import cuda, float32  # noqa: E402

from .qam import build_table, constellation, norm_a  # noqa: E402

MAX_NODES, MAX_PAM_BITS = 32, 4          # 256-QAM: 32 table nodes, 4 PAM bits per axis
SIMULATED = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
KERNELS = ("brute", "lut_global", "lut_shared")


@cuda.jit
def brute_kernel(y_re, y_im, pts_re, pts_im, labels, inv_noise_var, out):
    i = cuda.grid(1)
    if i >= y_re.shape[0]:
        return
    m = labels.shape[1]
    for b in range(m):
        d0 = float32(1e30)
        d1 = float32(1e30)
        for p in range(pts_re.shape[0]):
            dr = y_re[i] - pts_re[p]
            di = y_im[i] - pts_im[p]
            d = dr * dr + di * di
            if labels[p, b] == 0:
                d0 = min(d0, d)
            else:
                d1 = min(d1, d)
        out[i * m + b] = (d1 - d0) * inv_noise_var


@cuda.jit(device=True)
def _lookup(comp, table, n, k, a, axis, i, m, inv_pam_var, out):
    """Interpolate one axis' LLRs from `table` (n nodes, k PAM bits) and store them.

    n and k are passed in because a shared-memory table is allocated at a fixed maximum
    size, so table.shape would not be the real size there.
    """
    # Every constant is float32 on purpose: a bare 2.0 or 1.0 makes Numba compute in float64,
    # which consumer GeForce cards run at 1/64 of their float32 speed.
    u = (comp + float32(n) * a) / (float32(2.0) * a)  # fractional node index
    u = min(max(u, float32(0.0)), float32(n - 1))     # clamp, like a clamped texture
    i0 = min(int(u), n - 2)
    w = u - float32(i0)
    for j in range(k):
        out[i * m + 2 * j + axis] = ((float32(1.0) - w) * table[i0, j] + w * table[i0 + 1, j]) * inv_pam_var


@cuda.jit
def lut_global_kernel(y_re, y_im, table, a, inv_pam_var, out):
    i = cuda.grid(1)
    if i >= y_re.shape[0]:
        return
    n, k = table.shape
    _lookup(y_re[i], table, n, k, a, 0, i, 2 * k, inv_pam_var, out)
    _lookup(y_im[i], table, n, k, a, 1, i, 2 * k, inv_pam_var, out)


@cuda.jit
def lut_shared_kernel(y_re, y_im, table, a, inv_pam_var, out):
    s_table = cuda.shared.array((MAX_NODES, MAX_PAM_BITS), float32)
    n, k = table.shape
    # Cooperative copy: thread t loads elements t, t + blockDim, ...
    for idx in range(cuda.threadIdx.x, n * k, cuda.blockDim.x):
        s_table[idx // k, idx % k] = table[idx // k, idx % k]
    cuda.syncthreads()          # every thread must reach this, so the bounds check comes AFTER it
    i = cuda.grid(1)
    if i >= y_re.shape[0]:
        return
    _lookup(y_re[i], s_table, n, k, a, 0, i, 2 * k, inv_pam_var, out)
    _lookup(y_im[i], s_table, n, k, a, 1, i, 2 * k, inv_pam_var, out)


def prepare(m: int) -> dict:
    """Constants for modulation order m (bits per symbol), as float32 device arrays."""
    pts, labels = constellation(m)
    _, T = build_table(m)
    return {
        "pts_re": cuda.to_device(pts.real.astype(np.float32)),
        "pts_im": cuda.to_device(pts.imag.astype(np.float32)),
        "labels": cuda.to_device(labels.astype(np.int8)),
        "table": cuda.to_device(T.astype(np.float32)),
        "a": np.float32(norm_a(m)),
    }


def launch(kernel: str, d_re, d_im, consts: dict, noise_var: float, d_out, block: int = 128):
    """Launch one kernel on device arrays; results land in d_out."""
    grid = (d_re.shape[0] + block - 1) // block
    if kernel == "brute":
        brute_kernel[grid, block](d_re, d_im, consts["pts_re"], consts["pts_im"], consts["labels"],
                                  np.float32(1.0 / noise_var), d_out)
    elif kernel in ("lut_global", "lut_shared"):
        k = lut_global_kernel if kernel == "lut_global" else lut_shared_kernel
        k[grid, block](d_re, d_im, consts["table"], consts["a"], np.float32(2.0 / noise_var), d_out)
    else:
        raise ValueError(f"unknown kernel {kernel!r}; choose from {KERNELS}")


def demap_cuda(y: np.ndarray, m: int, noise_var: float, kernel: str = "lut_shared",
               block: int = 128) -> np.ndarray:
    """Host wrapper: complex symbols (n,) -> LLRs (n, m) float32. Copies in and out."""
    consts = prepare(m)
    d_re = cuda.to_device(np.ascontiguousarray(y.real, dtype=np.float32))
    d_im = cuda.to_device(np.ascontiguousarray(y.imag, dtype=np.float32))
    d_out = cuda.device_array(len(y) * m, dtype=np.float32)
    launch(kernel, d_re, d_im, consts, noise_var, d_out, block)
    return d_out.copy_to_host().reshape(len(y), m)
