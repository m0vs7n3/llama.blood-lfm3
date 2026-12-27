// Attention: shared prefix, private tail, causal prefill, and the merge of partial results. The CUDA
// port of ../attn_prefix.metal and ../attn_tail.metal.
//
// The first three share attend(). A block covers one KV head and M query rows, and walks the tokens in
// steps of T, one token per thread. In each step:
//   1. every thread scores its own token against all rows,
//   2. each row's running maximum grows, and the scores become weights exp(score - maximum),
//   3. every thread adds the weighted V of all T tokens for its own output column.
// K and V are read once per group of ATTN_ROWS query rows, whatever the number of agents.
#include "common.cuh"

#define ATTN_ROWS 32u // query rows per pass. Keeps R = 8, B = 8, D = 128 at 33 KB of shared memory

static __device__ __forceinline__ float half_bits(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)v)); }
// Four neighboring halves at an 8-byte aligned address, as every K and V row is.
static __device__ __forceinline__ void load_half4(const __half *p, float *out) {
    const uint2 u = *(const uint2 *)p;
    out[0] = half_bits(u.x & 0xFFFFu); out[1] = half_bits(u.x >> 16);
    out[2] = half_bits(u.y & 0xFFFFu); out[3] = half_bits(u.y >> 16);
}

// Row r of a block is agent (or prefill query) r % B and query head r / B of the KV head. This is its
// place among the [row, head] rows of q and of the output.
static __device__ __forceinline__ uint32_t attn_row(uint32_t r, uint32_t b, uint32_t heads) { return r % b * heads + r / b; }

// B * R rows of D columns, T threads. Row r sees tokens 0 to seen(r % B) - 1, all below `total`. When it
// sees none, its q is not read, because it can lie past the last query. store(r, c, o, m, z) gets the sum o = Σ w * v of column c, with w = exp(score - m) and z = Σ w.
template <uint32_t B, uint32_t R, uint32_t D, uint32_t T, class Seen, class Store>
static __device__ __forceinline__ void attend(const float *q, const __half *k, const __half *v, uint32_t heads, uint32_t total,
                                              float scale, const Seen &seen, const Store &store) {
    constexpr uint32_t M = B * R;
    constexpr uint32_t N = M < ATTN_ROWS ? (M + 3) / 4 * 4 : ATTN_ROWS; // rows per pass, in fours
    constexpr uint32_t W = T / 32;
    __shared__ float4 qs[D][N / 4];                                     // queries by column
    __shared__ float4 ws[T][N / 4];                                     // weights by token
    __shared__ float part[W][N];                                        // one value per warp and row

    const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (uint32_t first = 0; first < M; first += N) {
        for (uint32_t i = tid; i < N * D; i += T) {
            const uint32_t r = first + i / D, c = i % D;
            ((float *)qs[c])[i / D] = r < M && seen(r % B) > 0 ? q[(size_t)attn_row(r, B, heads) * D + c] : 0.0f;
        }
        float o[N], m[N], z[N];
#pragma unroll
        for (uint32_t r = 0; r < N; r++) { o[r] = 0.0f; m[r] = -FLT_MAX; z[r] = 0.0f; }
        __syncthreads();

        for (uint32_t t0 = 0; t0 < total; t0 += T) {
            const uint32_t t = t0 + tid;
            // 1. Scores.
            float s[N];
#pragma unroll
            for (uint32_t r = 0; r < N; r++) s[r] = 0.0f;
            if (t < total) {
                const __half *kt = k + (size_t)t * D;
                for (uint32_t c = 0; c < D; c += 4) {
                    float kv[4];
                    load_half4(kt + c, kv);
#pragma unroll
                    for (uint32_t j = 0; j < 4; j++) {
#pragma unroll
                        for (uint32_t i = 0; i < N / 4; i++) {
                            const float4 x = qs[c + j][i];
                            s[4 * i] += x.x * kv[j];
                            s[4 * i + 1] += x.y * kv[j];
                            s[4 * i + 2] += x.z * kv[j];
                            s[4 * i + 3] += x.w * kv[j];
                        }
                    }
                }
            }
            // 2. Maximum of each row, then weights.
#pragma unroll
            for (uint32_t r = 0; r < N; r++) {
                const bool valid = first + r < M && t < seen((first + r) % B);
                s[r] = valid ? s[r] * scale : -FLT_MAX;
                const float top = warp_max(s[r]);
                if (lane == 0) part[warp][r] = top;
            }
            __syncthreads();
#pragma unroll
            for (uint32_t r = 0; r < N; r++) {
                const float old = m[r];
                for (uint32_t i = 0; i < W; i++) m[r] = fmaxf(m[r], part[i][r]);
                const float f = expf(old - m[r]);
                const float w = s[r] > -FLT_MAX ? expf(s[r] - m[r]) : 0.0f;
                ((float *)ws[tid])[r] = w;
                o[r] *= f;
                z[r] = z[r] * f + warp_sum(w);
            }
            __syncthreads();
            // 3. Weighted V.
            if (tid < D) {
                const uint32_t used = min(T, total - t0);
                const __half *vt = v + (size_t)t0 * D + tid;
                for (uint32_t j = 0; j < used; j++) {
                    const float x = __half2float(vt[(size_t)j * D]);
#pragma unroll
                    for (uint32_t i = 0; i < N / 4; i++) {
                        const float4 w = ws[j][i];
                        o[4 * i] += w.x * x;
                        o[4 * i + 1] += w.y * x;
                        o[4 * i + 2] += w.z * x;
                        o[4 * i + 3] += w.w * x;
                    }
                }
            }
            __syncthreads();
        }

        if (lane == 0)
            for (uint32_t r = 0; r < N; r++) part[warp][r] = z[r];
        __syncthreads();
#pragma unroll
        for (uint32_t r = 0; r < N; r++) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < W; i++) sum += part[i][r];
            if (first + r < M && tid < D) store(first + r, tid, o[r], m[r], sum);
        }
        // The next pass overwrites part and qs.
        __syncthreads();
    }
}

// One partial result: o, and (m, z) once per row. An empty part has m = -infinity and z = 0.
struct StorePart {
    float *part_o; float2 *part_ms; uint32_t b, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t c, float o, float m, float z) const {
        const uint32_t row = attn_row(r, b, heads);
        part_o[(size_t)row * d + c] = o;
        if (c == 0) part_ms[row] = make_float2(z > 0.0f ? m : -INFINITY, z);
    }
};
struct SeenAll {
    uint32_t n;
    __device__ __forceinline__ uint32_t operator()(uint32_t) const { return n; }
};

// Grid: (slices of B agents, KV heads, chunks of the prefix). Threads: D.
template <uint32_t B, uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefix(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                   const AttnParams &p, const Consts &c) {
    const uint32_t g = blockIdx.y, start = blockIdx.z * c.chunk;
    const uint32_t n = start < p.prefix_len ? min(c.chunk, p.prefix_len - start) : 0;
    const size_t row = (size_t)blockIdx.x * B * c.heads + g * R, out = (size_t)blockIdx.z * c.rows * c.heads + row;
    const size_t kv = ((size_t)g * p.prefix_cap + start) * D;
    attend<B, R, D, D>(q + row * D, k + kv, v + kv, c.heads, n, p.scale, SeenAll{n},
                       StorePart{part_o + out * D, part_ms + out, B, c.heads, D});
}

// Grid: (KV heads, agents). Writes part p.n_prefix_parts.
#define TAIL_THREADS 128u // matches enc_attn_tail.blood
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_tail(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                 const AttnParams &p, const uint32_t *tail_len, const Consts &c) {
    const uint32_t g = blockIdx.x, a = blockIdx.y, n = tail_len[a];
    const size_t row = (size_t)a * c.heads + g * R, out = (size_t)p.n_prefix_parts * c.rows * c.heads + row;
    const size_t kv = (size_t)a * p.agent_stride + (size_t)g * p.tail_cap * D;
    attend<1, R, D, TAIL_THREADS>(q + row * D, k + kv, v + kv, c.heads, n, p.scale, SeenAll{n},
                                  StorePart{part_o + out * D, part_ms + out, 1, c.heads, D});
}

// Query i of a block of 8 sees the tokens up to its own. Queries past the last one see nothing.
struct SeenCausal {
    uint32_t base, count;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const { return i < count ? base + i + 1 : 0; }
};
struct StoreOut {
    float *out; uint32_t count, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t c, float o, float, float z) const {
        if (r % 8 < count) out[(size_t)attn_row(r, 8, heads) * d + c] = z > 0.0f ? o / z : 0.0f;
    }
};

// Grid: (KV heads, ceil(n / 8)). Threads: D.
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefill(const float *q, const __half *k, const __half *v, float *out, const AttnParams &p,
                                                    uint32_t n, const Consts &c) {
    const uint32_t g = blockIdx.x, q0 = blockIdx.y * 8;
    if (q0 >= n) return;
    const uint32_t count = min(8u, n - q0);
    const size_t row = ((size_t)q0 * c.heads + g * R) * D, kv = (size_t)g * p.prefix_cap * D;
    attend<8, R, D, D>(q + row, k + kv, v + kv, c.heads, p.pos0 + q0 + count, p.scale, SeenCausal{p.pos0 + q0, count},
                       StoreOut{out + row, count, c.heads, D});
}

#define ATTN_ARGS const float *q, const __half *k, const __half *v
#define ATTN_PREFIX(B, R, D)                                                                                 \
    extern "C" __global__ __launch_bounds__(D) void attn_prefix_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, Consts c) { attn_prefix<B, R, D>(q, k, v, part_o, part_ms, p, c); }
#define ATTN_TAIL(B, R, D)                                                                                   \
    extern "C" __global__ __launch_bounds__(TAIL_THREADS) void attn_tail_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, const uint32_t *tail_len, Consts c) { attn_tail<R, D>(q, k, v, part_o, part_ms, p, tail_len, c); }
#define ATTN_KERNELS(R, D)                                                                                   \
    ATTN_PREFIX(1, R, D)                                                                                     \
    ATTN_PREFIX(8, R, D)                                                                                     \
    ATTN_TAIL(1, R, D)                                                                                       \
    ATTN_TAIL(8, R, D)                                                                                       \
    ATTN_TAIL(16, R, D)                                                                                      \
    extern "C" __global__ __launch_bounds__(D) void attn_prefill_r##R##_d##D(ATTN_ARGS, float *out,          \
        AttnParams p, uint32_t n, Consts c) { attn_prefill<R, D>(q, k, v, out, p, n, c); }
ATTN_KERNELS(2, 64)
ATTN_KERNELS(2, 128)
ATTN_KERNELS(3, 64)
ATTN_KERNELS(3, 128)
ATTN_KERNELS(4, 64)
ATTN_KERNELS(4, 128)
ATTN_KERNELS(8, 64)
ATTN_KERNELS(8, 128)

// One block per query row, one thread per 4 output columns.
extern "C" __global__ void attn_merge(const float4 *part_o, const float2 *part_ms, float4 *out, AttnParams p, Consts c) {
    const uint32_t row = blockIdx.x, col = threadIdx.x, rows = c.rows * c.heads, width = c.head_dim / 4;
    float top = -FLT_MAX;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (mz.y > 0.0f) top = fmaxf(top, mz.x);
    }
    float4 o = {0.0f, 0.0f, 0.0f, 0.0f};
    float z = 0.0f;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (!(mz.y > 0.0f)) continue;
        const float f = expf(mz.x - top);
        const float4 x = part_o[((size_t)i * rows + row) * width + col];
        o.x += f * x.x; o.y += f * x.y; o.z += f * x.z; o.w += f * x.w;
        z += f * mz.y;
    }
    const float inv = z > 0.0f ? 1.0f / z : 0.0f;
    out[(size_t)row * width + col] = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}
