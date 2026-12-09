import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demapper import kernels  # noqa: E402
from demapper.qam import (SUPPORTED_BITS, _levels, axis_level_reference, build_table,  # noqa: E402
                          constellation, lut_llr, modulate, norm_a, reference_llr, table_size)

# First two LLR columns of NVIDIA's table_QAM16_LLR.txt (aerial-cuda-accelerated-ran, Apache-2.0),
# used only to check that tables generated here from the definition agree with theirs.
NVIDIA_QAM16 = np.array([
    [-2.529822, -2.8, -1.2], [-1.897367, -2.0, -0.8], [-1.264911, -1.2, -0.4],
    [-0.632456, -0.4, 0.0], [0.0, 0.0, 0.4], [0.632456, 0.4, 0.0],
    [1.264911, 1.2, -0.4], [1.897367, 2.0, -0.8]])


def noisy(m, n, noise_var, seed=0):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (n, m))
    y = modulate(bits, m) + np.sqrt(noise_var / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return bits, y


@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_unit_power_and_distinct_points(m):
    pts, _ = constellation(m)
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0)
    assert len(np.unique(np.round(pts, 9))) == 2 ** m


def test_known_points_from_ts_38_211():
    s2, s10 = 1 / np.sqrt(2), 1 / np.sqrt(10)
    assert modulate(np.array([[0, 0]]), 2)[0] == pytest.approx(s2 * (1 + 1j))
    assert modulate(np.array([[1, 1]]), 2)[0] == pytest.approx(s2 * (-1 - 1j))
    assert modulate(np.array([[0, 0, 0, 0]]), 4)[0] == pytest.approx(s10 * (1 + 1j))
    assert modulate(np.array([[0, 0, 1, 0]]), 4)[0] == pytest.approx(s10 * (3 + 1j))
    assert modulate(np.array([[1, 1, 1, 1]]), 4)[0] == pytest.approx(s10 * (-3 - 3j))


@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_vectorised_mapping_matches_recursive_formula(m):
    _, labels = constellation(m)
    fast = _levels(labels[:, 0::2])
    slow = [axis_level_reference(row[0::2]) for row in labels]
    assert np.array_equal(fast, slow)


@pytest.mark.parametrize("m", (4, 6, 8))
def test_gray_coding_per_axis(m):
    pts, labels = constellation(m)
    a = norm_a(m)
    for axis in (0, 1):
        bits = labels[:, axis::2]
        level = np.round((pts.real if axis == 0 else pts.imag) / a).astype(int)
        order = np.argsort(level, kind="stable")
        # neighbouring levels on one axis differ in exactly one of that axis' bits
        uniq_levels = np.unique(level)
        first = [order[np.searchsorted(level[order], v)] for v in uniq_levels]
        assert all((bits[first[i]] != bits[first[i + 1]]).sum() == 1 for i in range(len(first) - 1))


@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_noiseless_llr_sign_is_the_bit(m):
    bits, y = noisy(m, 500, 1e-6)
    llr = reference_llr(y, m, 1e-2)
    assert ((llr < 0).astype(int) == bits).all()          # positive LLR means bit 0


def test_generated_table_matches_nvidias_published_qam16_table():
    x, T = build_table(4)
    assert np.allclose(np.c_[x, T], NVIDIA_QAM16, atol=1e-5)


@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_table_shape_and_node_spacing(m):
    x, T = build_table(m)
    assert len(x) == table_size(m) and T.shape == (table_size(m), m // 2)
    assert np.allclose(np.diff(x), 2 * norm_a(m))


@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_lut_equals_brute_force_inside_table_range(m):
    _, y = noisy(m, 2000, 0.02)
    inside = (np.abs(y.real) < table_size(m) * norm_a(m)) & (np.abs(y.imag) < table_size(m) * norm_a(m))
    ref, lut = reference_llr(y, m, 0.02), lut_llr(y, m, 0.02)
    assert inside.all()
    assert np.allclose(ref, lut, rtol=1e-9, atol=1e-9)


def test_lut_clamps_far_outside_table_while_exact_demapper_keeps_growing():
    y = np.array([50.0 + 0j, 100.0 + 0j])
    lut, ref = lut_llr(y, 4, 0.1), reference_llr(y, 4, 0.1)
    assert np.allclose(lut[0], lut[1])                     # saturated
    assert 0 < ref[0, 0] < ref[1, 0]                       # far positive input: bit 0, still growing


def test_llr_scales_inversely_with_noise_variance():
    _, y = noisy(6, 100, 0.05)
    assert np.allclose(lut_llr(y, 6, 0.1), lut_llr(y, 6, 0.2) * 2)


@pytest.mark.parametrize("kernel", kernels.KERNELS)
@pytest.mark.parametrize("m", SUPPORTED_BITS)
def test_cuda_kernels_match_reference(kernel, m):
    _, y = noisy(m, 150, 0.02, seed=m)
    got = kernels.demap_cuda(y, m, 0.02, kernel, block=64)
    ref = reference_llr(y, m, 0.02)
    assert got.shape == ref.shape and got.dtype == np.float32
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-3 * np.abs(ref).max())


@pytest.mark.parametrize("n", [1, 63, 64, 65])           # around the block size: bounds checks
def test_cuda_kernels_handle_ragged_sizes(n):
    _, y = noisy(4, n, 0.02)
    ref = reference_llr(y, 4, 0.02)
    for kernel in kernels.KERNELS:
        got = kernels.demap_cuda(y, 4, 0.02, kernel, block=64)
        assert np.allclose(got, ref, rtol=1e-4, atol=1e-3)


def test_shared_memory_kernel_with_block_smaller_than_table():
    # 256-QAM table has 32 x 4 = 128 entries; a 16-thread block must loop to copy it all
    _, y = noisy(8, 50, 0.02)
    got = kernels.demap_cuda(y, 8, 0.02, "lut_shared", block=16)
    assert np.allclose(got, reference_llr(y, 8, 0.02), rtol=1e-4, atol=1e-2)


def test_unknown_kernel_name_is_rejected():
    with pytest.raises(ValueError):
        kernels.demap_cuda(np.array([0j]), 2, 0.1, "nope")
