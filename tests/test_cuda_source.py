"""Checks on the plain CUDA C++ kernels that need no GPU: NVRTC compiles them to PTX."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("cuda.bindings.nvrtc", reason="needs `pip install numba-cuda[cu12]` (installs NVRTC)")

from demapper import rawcuda  # noqa: E402


def f64_lines(ptx):
    return [ln for ln in ptx.splitlines() if ".f64" in ln.split("//")[0]]


def test_source_compiles_and_has_all_three_kernels():
    ptx = rawcuda.compile_ptx(rawcuda.load_source())
    for name in rawcuda.KERNEL_NAMES:
        assert re.search(rf"\.visible \.entry {name}\(", ptx), name


def test_no_float64_instructions():
    # GeForce cards run float64 at 1/64 of float32 speed, so one stray 2.0 is costly.
    assert f64_lines(rawcuda.compile_ptx(rawcuda.load_source())) == []


def test_the_float64_check_can_actually_fail():
    # Without this, a broken detector would pass the test above forever.
    sloppy = rawcuda.load_source().replace("2.0f", "2.0")
    assert sloppy != rawcuda.load_source()
    assert f64_lines(rawcuda.compile_ptx(sloppy)), "a bare 2.0 literal should produce float64 code"


def test_compiles_for_older_and_newer_gpus():
    for arch in ("compute_75", "compute_86", "compute_90"):
        assert rawcuda.compile_ptx(rawcuda.load_source(), arch)
