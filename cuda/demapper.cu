// Soft QAM demapper in plain CUDA C++: the same three kernels as demapper/kernels.py.
//
//   brute       every thread scans all constellation points for each bit
//   lut_global  per-axis lookup table + linear interpolation, table read from global memory
//   lut_shared  same, but each block first copies the table into shared memory
//
// One thread per symbol. Output layout out[symbol * m + bit], float32, positive LLR = bit 0,
// bit order b0 = I, b1 = Q, b2 = I, ... (same as demapper/qam.py).
//
// Every constant has an f suffix on purpose. A bare 2.0 is a double, and GeForce cards run
// double arithmetic at 1/64 of their float speed. tests/test_cuda_source.py checks that the
// compiled code contains no double instructions.
//
// Compiled at run time with NVRTC (no Visual Studio needed); see benchmark_raw.py.

#define MAX_NODES 32      // 256-QAM: 32 table nodes
#define MAX_PAM_BITS 4    // 256-QAM: 4 PAM bits per axis

extern "C" __global__ void brute_kernel(const float* y_re, const float* y_im,
                                        const float* pts_re, const float* pts_im,
                                        const signed char* labels, int n_pts, int m,
                                        float inv_noise_var, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float re = y_re[i];
    float im = y_im[i];
    for (int b = 0; b < m; ++b) {
        float d0 = 1e30f;
        float d1 = 1e30f;
        for (int p = 0; p < n_pts; ++p) {
            float dr = re - pts_re[p];
            float di = im - pts_im[p];
            float d = dr * dr + di * di;
            if (labels[p * m + b] == 0) d0 = fminf(d0, d);
            else                        d1 = fminf(d1, d);
        }
        out[i * m + b] = (d1 - d0) * inv_noise_var;
    }
}

// Interpolate one axis' LLRs from a table of n nodes and k PAM bits, and store them.
__device__ __forceinline__ void lookup(float comp, const float* table, int n, int k, float a,
                                       int axis, int i, int m, float inv_pam_var, float* out)
{
    float u = (comp + (float)n * a) / (2.0f * a);   // fractional node index
    u = fminf(fmaxf(u, 0.0f), (float)(n - 1));      // clamp, like a clamped texture
    int i0 = min((int)u, n - 2);
    float w = u - (float)i0;
    for (int j = 0; j < k; ++j) {
        out[i * m + 2 * j + axis] =
            ((1.0f - w) * table[i0 * k + j] + w * table[(i0 + 1) * k + j]) * inv_pam_var;
    }
}

extern "C" __global__ void lut_global_kernel(const float* y_re, const float* y_im,
                                             const float* table, int n_nodes, int k, float a,
                                             float inv_pam_var, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int m = 2 * k;
    lookup(y_re[i], table, n_nodes, k, a, 0, i, m, inv_pam_var, out);
    lookup(y_im[i], table, n_nodes, k, a, 1, i, m, inv_pam_var, out);
}

extern "C" __global__ void lut_shared_kernel(const float* y_re, const float* y_im,
                                             const float* table, int n_nodes, int k, float a,
                                             float inv_pam_var, float* out, int n)
{
    __shared__ float s_table[MAX_NODES * MAX_PAM_BITS];
    // Cooperative copy: thread t loads elements t, t + blockDim, ...
    for (int idx = threadIdx.x; idx < n_nodes * k; idx += blockDim.x) s_table[idx] = table[idx];
    __syncthreads();     // every thread must reach this, so the bounds check comes AFTER it
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int m = 2 * k;
    lookup(y_re[i], s_table, n_nodes, k, a, 0, i, m, inv_pam_var, out);
    lookup(y_im[i], s_table, n_nodes, k, a, 1, i, m, inv_pam_var, out);
}
