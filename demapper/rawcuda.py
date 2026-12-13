"""Helpers for the plain CUDA C++ kernels in cuda/demapper.cu.

compile_ptx() needs no GPU and no driver: NVRTC (NVIDIA's runtime compiler, installed by
`pip install numba-cuda[cu12]`) turns the source into PTX, the GPU's assembly language. The
tests use it to check that the source compiles and has no float64 instructions.
"""
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "cuda" / "demapper.cu"
KERNEL_NAMES = ("brute_kernel", "lut_global_kernel", "lut_shared_kernel")


def load_source() -> str:
    return SOURCE.read_text(encoding="utf-8")


def compile_ptx(source: str, arch: str = "compute_80") -> str:
    from cuda.bindings import nvrtc

    def ok(result):
        err, *rest = result
        if int(err) != 0:
            raise RuntimeError(f"NVRTC error {err}")
        return rest[0] if len(rest) == 1 else rest

    prog = ok(nvrtc.nvrtcCreateProgram(source.encode(), b"demapper.cu", 0, [], []))
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++17"]
    err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(err) != 0:
        size = ok(nvrtc.nvrtcGetProgramLogSize(prog))
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"NVRTC compile failed:\n{log.decode(errors='replace')}")
    size = ok(nvrtc.nvrtcGetPTXSize(prog))
    ptx = b" " * size
    ok(nvrtc.nvrtcGetPTX(prog, ptx))
    nvrtc.nvrtcDestroyProgram(prog)
    return ptx.decode().rstrip("\x00")


def instruction_types(ptx: str) -> dict:
    """Count PTX instructions by data type suffix (f32, f64, s32, ...)."""
    counts = {}
    for op in re.findall(r"^\s*(?:@!?%p\d+\s+)?([a-z][a-z0-9]*(?:\.[a-z0-9]+)+)", ptx, re.M):
        counts[op.split(".")[-1]] = counts.get(op.split(".")[-1], 0) + 1
    return counts
