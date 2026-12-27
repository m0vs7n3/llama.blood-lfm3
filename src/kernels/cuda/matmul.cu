// Quantized matrix products Y = X * W^T, the CUDA port of ../matmul_dec.metal and ../matmul_pre.metal.
// Weights decode to float, and sums stay float.
#include "common.cuh"

// Decode: M = 1, 8, or 16 rows of X. A warp owns F output columns and reads each weight once for all M
// rows. n_in is a multiple of 256, and in every run of 256 inputs a lane owns 8 neighbors.
template <class Q, uint32_t M, uint32_t F>
static __device__ __forceinline__ void mul_mm_dec(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    const uint32_t o0 = (blockIdx.x * warps + warp) * F;
    const uint32_t part = lane % 4, k0 = lane / 4 * 32;

    float acc[F][M] = {};
    for (uint32_t k = k0; k < p.n_in; k += 256) {
        float v[F][8];
#pragma unroll
        for (uint32_t f = 0; f < F; f++) Q::decode8(w + (size_t)(o0 + f) * p.row_bytes, k, part, v[f]);
#pragma unroll
        for (uint32_t a = 0; a < M; a++) {
            const float *xp = x + (size_t)a * p.n_in + k + 8 * part;
            const float4 x0 = *(const float4 *)xp, x1 = *(const float4 *)(xp + 4);
#pragma unroll
            for (uint32_t f = 0; f < F; f++) {
                acc[f][a] += v[f][0] * x0.x + v[f][1] * x0.y + v[f][2] * x0.z + v[f][3] * x0.w
                           + v[f][4] * x1.x + v[f][5] * x1.y + v[f][6] * x1.z + v[f][7] * x1.w;
            }
        }
    }
#pragma unroll
    for (uint32_t f = 0; f < F; f++) {
#pragma unroll
        for (uint32_t a = 0; a < M; a++) {
            const float s = warp_sum(acc[f][a]);
            if (lane == 0) y[(size_t)a * p.n_out + o0 + f] = s;
        }
    }
}

// Prefill: 1 to 512 rows. A block covers 64 rows by 64 outputs and takes 32 inputs per step. The 256
// threads each sum a tile of 4 rows by 4 outputs.
#define PRE_R 64u        // rows of X per block, matches enc_matmul_pre.blood
#define PRE_O 64u        // outputs per block, matches enc_matmul_pre.blood
#define PRE_K 32u        // inputs per step
#define PRE_THREADS 256u // matches enc_matmul_pre.blood

template <class Q>
static __device__ __forceinline__ void mul_mm_pre(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    __shared__ float4 xs[PRE_K][PRE_R / 4]; // 8 KB, 4 rows per element
    __shared__ float4 ws[PRE_K][PRE_O / 4]; // 8 KB, 4 outputs per element

    const uint32_t tid = threadIdx.x;
    const uint32_t o0 = blockIdx.x * PRE_O, r0 = blockIdx.y * PRE_R;
    // Decoding: 64 outputs times 4 quarters of 8 weights.
    const uint32_t wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const uint8_t *wrow = w + (size_t)(w_ok ? o0 + wo : 0u) * p.row_bytes;
    // Summing: 16 output tiles times 16 row tiles.
    const uint32_t tc = tid % 16, tr = tid / 16;

    float acc[4][4] = {};
    for (uint32_t k = 0; k < p.n_in; k += PRE_K) {
        for (uint32_t e = tid; e < PRE_R * PRE_K; e += PRE_THREADS) {
            const uint32_t r = e / PRE_K, j = e % PRE_K;
            ((float *)xs[j])[r] = r0 + r < p.n_rows ? x[(size_t)(r0 + r) * p.n_in + k + j] : 0.0f;
        }
        float v[8] = {};
        if (w_ok) Q::decode8(wrow, k, part, v);
        for (uint32_t i = 0; i < 8; i++) ((float *)ws[8 * part + i])[wo] = v[i];
        __syncthreads();
        for (uint32_t j = 0; j < PRE_K; j++) {
            const float4 a = xs[j][tr], b = ws[j][tc];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (uint32_t r = 0; r < 4; r++)
#pragma unroll
                for (uint32_t c = 0; c < 4; c++) acc[r][c] += av[r] * bv[c];
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t r = 0; r < 4; r++) {
#pragma unroll
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t row = r0 + 4 * tr + r, col = o0 + 4 * tc + c;
            if (row < p.n_rows && col < p.n_out) y[(size_t)row * p.n_out + col] = acc[r][c];
        }
    }
}

#define MM_KERNEL(NAME, THREADS, CALL)                                                                       \
    extern "C" __global__ __launch_bounds__(THREADS) void NAME(const uint8_t *w, const float *x, float *y,   \
                                                               MmParams p, Consts) { CALL(w, x, y, p); }
// R8 is the thread count for 8 rows. A block makes 16 outputs, or 32 for 16 rows, as in enc_matmul.blood.
#define MM_KERNELS(NAME, Q, R8)                                                                              \
    MM_KERNEL(mul_mm_dec_##NAME##_r1, 128, (mul_mm_dec<Q, 1, 4>))                                            \
    MM_KERNEL(mul_mm_dec_##NAME##_r8, R8, (mul_mm_dec<Q, 8, 16 * 32 / R8>))                                  \
    MM_KERNEL(mul_mm_dec_##NAME##_r16, 256, (mul_mm_dec<Q, 16, 4>))                                          \
    MM_KERNEL(mul_mm_pre_##NAME, PRE_THREADS, (mul_mm_pre<Q>))
MM_KERNELS(q4_0, Q4_0, 512)
MM_KERNELS(q4_1, Q4_1, 512)
MM_KERNELS(q4_K, Q4_K, 256)
MM_KERNELS(q6_K, Q6_K, 256)
MM_KERNELS(q8_0, Q8_0, 256)
MM_KERNELS(f16, F16, 256)
MM_KERNELS(bf16, BF16, 256)
