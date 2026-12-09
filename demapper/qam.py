"""5G NR QAM mapping, a brute-force max-log demapper, and cuPHY-style lookup tables.

Mapping follows 3GPP TS 38.211 section 5.1: bits b0 b1 b2 ... alternate between the
in-phase and quadrature axes (b0, b2, b4 ... -> I; b1, b3, b5 ... -> Q), and on each axis
bit value 0 means the positive side. Unit average symbol power.

LLR convention (same as NVIDIA's reference tables): llr = log p(bit=0) / p(bit=1),
so a POSITIVE LLR means bit 0. Sionna uses the opposite sign.
"""
import numpy as np

SUPPORTED_BITS = (2, 4, 6, 8)            # QPSK, 16-, 64-, 256-QAM


def norm_a(m: int) -> float:
    """Amplitude unit A: constellation points sit at odd multiples of A on each axis."""
    return float(1.0 / np.sqrt(2.0 * (2 ** m - 1) / 3.0))      # 1/sqrt(2), 1/sqrt(10), 1/sqrt(42), 1/sqrt(170)


def axis_level_reference(axis_bits) -> int:
    """TS 38.211 nested formula for one axis, written recursively (used to cross-check `_levels`).

    16-QAM: s0 * (2 - s1); 64-QAM: s0 * (4 - s1 * (2 - s2)); and so on, with s_i = 1 - 2 b_i.
    """
    k = len(axis_bits)

    def rec(i):
        s = 1 - 2 * int(axis_bits[i])
        if i == k - 1:
            return s
        return s * (2 ** (k - 1 - i) - rec(i + 1))

    return rec(0)


def modulate(bits: np.ndarray, m: int) -> np.ndarray:
    """bits: (n, m) of 0/1 -> complex symbols (n,)."""
    assert m in SUPPORTED_BITS and bits.shape[-1] == m
    a = norm_a(m)
    i_bits, q_bits = bits[..., 0::2], bits[..., 1::2]
    return a * (_levels(i_bits) + 1j * _levels(q_bits))


def _levels(axis_bits: np.ndarray) -> np.ndarray:
    k = axis_bits.shape[-1]
    sgn = 1 - 2 * axis_bits.astype(np.int64)            # bit 0 -> +1, bit 1 -> -1
    acc = sgn[..., k - 1] * 1                           # innermost: +-1
    for j in range(k - 2, -1, -1):
        acc = sgn[..., j] * (2 ** (k - 1 - j) - acc)
    return acc.astype(np.float64)


def constellation(m: int):
    """All 2^m symbols and their bit labels (row i has the bits of integer i, MSB first)."""
    labels = ((np.arange(2 ** m)[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(np.int8)
    return modulate(labels, m), labels


def reference_llr(y: np.ndarray, m: int, noise_var: float) -> np.ndarray:
    """Brute-force max-log LLRs, shape (n, m). noise_var is the complex noise variance E|n|^2."""
    pts, labels = constellation(m)
    d2 = np.abs(y[:, None] - pts[None, :]) ** 2                    # (n, 2^m)
    out = np.empty((len(y), m))
    for b in range(m):
        d0 = d2[:, labels[:, b] == 0].min(axis=1)
        d1 = d2[:, labels[:, b] == 1].min(axis=1)
        out[:, b] = (d1 - d0) / noise_var                          # positive: bit 0 more likely
    return out


# ------------------------------------------------------------------ lookup tables

def table_size(m: int) -> int:
    """Number of table nodes per axis: twice the number of PAM levels (cuPHY: 4, 8, 16, 32)."""
    return 2 * 2 ** (m // 2)


def build_table(m: int):
    """Per-axis LLR table.

    Returns (x, T): x are the node positions (-N*A, -(N-2)*A, ..., (N-2)*A) and T[:, j] is
    the unscaled LLR of the j-th PAM bit as a function of the axis value x. The full LLR is
    T / pam_noise_var, where pam_noise_var = complex_noise_var / 2.

    The max-log LLR of one axis is piecewise linear in x with kinks at even multiples of A,
    and the nodes sit on even multiples of A, so linear interpolation between nodes is exact
    inside the table range (outside it the texture clamps, see lut_llr).
    """
    k = m // 2
    a = norm_a(m)
    n = table_size(m)
    x = (-n + 2 * np.arange(n)) * a
    labels = ((np.arange(2 ** k)[:, None] >> np.arange(k - 1, -1, -1)) & 1)
    levels = a * _levels(labels)
    d2 = (x[:, None] - levels[None, :]) ** 2                       # (n, 2^k)
    T = np.empty((n, k))
    for j in range(k):
        d0 = d2[:, labels[:, j] == 0].min(axis=1)
        d1 = d2[:, labels[:, j] == 1].min(axis=1)
        T[:, j] = (d1 - d0) / 2.0
    return x, T


def lut_llr(y: np.ndarray, m: int, noise_var: float) -> np.ndarray:
    """cuPHY-style demapper in NumPy: per-axis table lookup with linear interpolation.

    Output (n, m) with bits ordered b0 (I), b1 (Q), b2 (I), b3 (Q), ...
    Inputs beyond the table range are clamped to its end value (as a clamped GPU texture does).
    """
    a = norm_a(m)
    x, T = build_table(m)
    n = len(x)
    inv_pam_var = 2.0 / noise_var
    out = np.empty((len(y), m))
    for axis, comp in enumerate((y.real, y.imag)):
        u = np.clip((comp - x[0]) / (2 * a), 0, n - 1)              # fractional node index
        i0 = np.minimum(np.floor(u).astype(np.int64), n - 2)
        w = (u - i0)[:, None]
        vals = (1 - w) * T[i0] + w * T[i0 + 1]                       # (n, k)
        out[:, axis::2] = vals * inv_pam_var
    return out
