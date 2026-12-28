#include "gated-delta-net-mma.cuh"
#include "mma.cuh"

#include <climits>
#include <cstdlib>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            ggml_cuda_memcpy_1<4>(t.x + i, data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

// ---- pipelined version (NVIDIA, sm_80+), GGML_CUDA_GDN_PIPE=0: off
// The same recurrence and the same BF16 pairs as gdn_single, split in two kernels: gdn_pipe_prep computes what does not depend on the state
// (per chunk and head: (I + A)^-1 diag(beta), P and the decays); gdn_pipe carries the state across the chunks. Per block, warps 0..V/8-1 own 8
// value columns each and never wait for one another (the state goes from the MMA accumulators to MMA operands by movmatrix), and two warps stage
// q, k and the prep results PIPE_ST chunks ahead. The structure (warp-owned state, staged producer, chunk control computed apart) follows Basalt's
// gdn_prompt.cu (MIT) and the Apache-2.0 work it credits, Infernix and ninfer; the arithmetic is gdn_single's.
struct alignas(16) gdn_pipe_ctl {
    matrix<16, 16> solve, p;            // (I + A)^-1 diag(beta); P = tril(Q K^T decay)
    float          prefix[16];          // exp(G_t)
    float          suffix[16];          // exp(G_last - G_t)
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
constexpr int PIPE_C = 16, PIPE_ST = 2;

// x as BF16 plus the BF16 rounding's rest and x itself in FP16. The two small terms of a product, x * rest(y) and rest(x) * y, are accumulated in
// FP16 (GeForce cards run FP32 accumulation at half rate); they are ~2^-9 of the product, so their FP16 rounding is below the pair's own.
template <int R> struct matrix3 {
    static_assert(D == 128, "swizzle");
    nv_bfloat162 hi[R * D/2];
    half2        lo[R * D/2], full[R * D/2];
    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int          i = ggml_cuda_mma::swizzle<D/2, nv_bfloat162>(r * (D/2) + c/2, r);
        const nv_bfloat162 h = __float22bfloat162_rn(x);
        const float2       y = __bfloat1622float2(h);
        hi[i] = h; lo[i] = __floats2half2_rn(x.x - y.x, x.y - y.y); full[i] = __floats2half2_rn(x.x, x.y);
    }
};

struct alignas(16) gdn_pipe_stage {
    matrix3<PIPE_C>   q, k;
    gdn_pipe_ctl      ctl;
};
struct alignas(16) gdn_pipe_shared {
    gdn_pipe_stage stage[PIPE_ST];
    uint64_t       full[PIPE_ST], empty[PIPE_ST];
};

#ifdef AMPERE_MMA_AVAILABLE
struct gdn_prep_shared {
    matrix<PIPE_C, D> q, k;
    gdn_pipe_ctl      ctl;
    float             gram[PIPE_C*PIPE_C], qk[PIPE_C*PIPE_C], lower[PIPE_C*PIPE_C];
    float             prefix[PIPE_C], beta[PIPE_C];
};

static __device__ __forceinline__ unsigned gdn_smem(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ void gdn_mbar_init(uint64_t * b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(gdn_smem(b)), "r"(n) : "memory");
}
static __device__ __forceinline__ void gdn_mbar_arrive(uint64_t * b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(gdn_smem(b)) : "memory");
}
static __device__ __forceinline__ void gdn_mbar_wait(uint64_t * b, unsigned parity) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n.reg .pred done;\nwait_%=:\nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n@!done bra wait_%=;\n}"
                 :: "r"(gdn_smem(b)), "r"(parity) : "memory");
#else // RTX 30 / 40: no try_wait, test_wait returns at once instead of pausing
    asm volatile("{\n.reg .pred done;\nwait_%=:\nmbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n@!done bra wait_%=;\n}"
                 :: "r"(gdn_smem(b)), "r"(parity) : "memory");
#endif
}
template <typename T> static __device__ __forceinline__ T gdn_trans(T x) {
    static_assert(sizeof(T) == 4, "two 16-bit values");
    unsigned r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(*reinterpret_cast<unsigned *>(&x)));
    return *reinterpret_cast<T *>(&r);
}
using acc16   = tile<16, 4, half2>;
using a16     = tile<16, 8, half2>;
using b16     = tile<8, 8, half2>;
// an accumulator (16 rows x 8 columns) as the B operand of a product over its rows, high and residual BF16
static __device__ __forceinline__ void gdn_acc_to_b(const acc & x, b_tile & hi, b_tile & lo) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float        a = x.x[2*i], b = x.x[2*i + 1];
        const nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
        const float2       r = __bfloat1622float2(h);
        hi.x[i] = gdn_trans(h);
        lo.x[i] = gdn_trans(__float22bfloat162_rn(make_float2(a - r.x, b - r.y)));
    }
}
// the same with FP16 small parts (matrix3)
static __device__ __forceinline__ void gdn_acc_to_b3(const acc & x, b_tile & hi, b16 & lo, b16 & full) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float        a = x.x[2*i], b = x.x[2*i + 1];
        const nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
        const float2       r = __bfloat1622float2(h);
        hi.x[i]   = gdn_trans(h);
        lo.x[i]   = gdn_trans(__floats2half2_rn(a - r.x, b - r.y));
        full.x[i] = gdn_trans(__floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, a)), fmaxf(-65504.f, fminf(65504.f, b))));
    }
}
template <bool TRANS, typename T> static __device__ __forceinline__ tile<16, 8, T> gdn_load_a(const T * data, int row, int col) {
    tile<16, 8, T> t;
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<D/2>(t, data, col*(D/2) + row/2);
    } else {
        load_ldmatrix_swizzled<D/2>(t, data, row*(D/2) + col/2);
    }
    return t;
}
static __device__ __forceinline__ void gdn_add(acc & x, const acc16 & y) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 v = __half22float2(y.x[i]);
        x.x[2*i] += v.x; x.x[2*i + 1] += v.y;
    }
}
static __device__ __forceinline__ void gdn_read4(const float * p, float4 & x) {
    if (((uintptr_t) p & 15) == 0) {
        x = *reinterpret_cast<const float4 *>(p);
    } else {
        x = make_float4(p[0], p[1], p[2], p[3]);
    }
}
#endif // AMPERE_MMA_AVAILABLE

// block: (chunk, value head, seq); 4 warps
static __global__ void __launch_bounds__(128) gdn_pipe_prep(const ggml_cuda_gdn_mma_args a, gdn_pipe_ctl * out) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int C = PIPE_C;
    __shared__ gdn_prep_shared s;
    const int     lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
    const int     chunk = blockIdx.x, h = blockIdx.y, seq = blockIdx.z;
    const int64_t t0    = (int64_t) chunk * C;
    const int     valid = min((int64_t) C, a.n_tokens - t0);
    const int64_t qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t goff  = seq * a.sb3 + h * a.sb1;
    float4 q[C/4], k[C/4];
#pragma unroll
    for (int j = 0; j < C/4; ++j) {
        const int t = warp + 4*j;
        q[j] = k[j] = make_float4(0, 0, 0, 0);
        if (t < valid) {
            gdn_read4(a.q + qoff + (t0 + t)*a.sq2 + 4*lane, q[j]);
            gdn_read4(a.k + qoff + (t0 + t)*a.sq2 + 4*lane, k[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < C/4; ++j) {
        const int t = warp + 4*j, d = 4*lane;
        s.q.store2(t, d,     make_float2(q[j].x * a.scale, q[j].y * a.scale));
        s.q.store2(t, d + 2, make_float2(q[j].z * a.scale, q[j].w * a.scale));
        s.k.store2(t, d,     make_float2(k[j].x, k[j].y));
        s.k.store2(t, d + 2, make_float2(k[j].z, k[j].w));
    }
    if (warp == 0) {
        float       g    = lane < valid ? a.g[goff + (t0 + lane) * a.sb2] : 0.f;
        const float beta = lane < valid ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const float prev = __shfl_up_sync(0xffffffffu, g, o);
            if (lane >= o) { g += prev; }
        }
        const float last = __shfl_sync(0xffffffffu, g, 31);
        if (lane < C) {
            s.prefix[lane]     = g;
            s.beta[lane]       = beta;
            s.ctl.prefix[lane] = expf(g);
            s.ctl.suffix[lane] = expf(last - g);
        }
    }
    __syncthreads();
    {
        const int c = (warp % 2) * 8;
        acc x;
        if (warp < 2) { product<D>(x, s.k, s.k, 0, c); } else { product<D>(x, s.q, s.k, 0, c); }
        float * dst = warp < 2 ? s.gram : s.qk;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) { dst[acc::get_i(i)*C + c + acc::get_j(i)] = x.x[i]; }
    }
    __syncthreads();
#pragma unroll
    for (int e = tid; e < C*C; e += 128) {
        const int   r = e / C, c = e % C;
        const bool  on = r < valid && c <= r;
        const float decay = on ? expf(s.prefix[r] - s.prefix[c]) : 0.f;
        s.lower[e] = c < r ? s.gram[e] * decay * s.beta[r] : 0.f;
        s.qk[e]    = on ? s.qk[e] * decay : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int e = tid; e < C*C/2; e += 128) {
        const int r = e / (C/2), c = 2*(e % (C/2));
        s.ctl.p.store2(r, c, make_float2(s.qk[r*C + c], s.qk[r*C + c + 1]));
    }
    // rows of (I + A)^-1 by substitution, one row per warp at a time
    for (int row = warp; row < C; row += 4) {
        float x = lane == row ? 1.f : (lane < row ? -s.lower[row*C + lane] : 0.f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = __shfl_sync(0xffffffffu, x, pivot);
            if (lane < pivot) { x -= xp * s.lower[pivot*C + lane]; }
        }
        if (lane < C) { s.gram[row*C + lane] = x * s.beta[lane]; }
    }
    __syncthreads();
#pragma unroll
    for (int e = tid; e < C*C/2; e += 128) {
        const int r = e / (C/2), c = 2*(e % (C/2));
        s.ctl.solve.store2(r, c, make_float2(s.gram[r*C + c], s.gram[r*C + c + 1]));
    }
    __syncthreads();
    const int64_t chunks = (a.n_tokens + C - 1) / C;
    uint4       * d = reinterpret_cast<uint4 *>(out + ((int64_t) seq * a.H + h) * chunks + chunk);
    const uint4 * c = reinterpret_cast<const uint4 *>(&s.ctl);
#pragma unroll
    for (int i = tid; i < (int) (sizeof(gdn_pipe_ctl)/16); i += 128) { d[i] = c[i]; }
#else
    GGML_UNUSED_VARS(a, out);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

template <int V>
static __global__ void __launch_bounds__((V/8 + 2)*32, 1) gdn_pipe(const ggml_cuda_gdn_mma_args a, const gdn_pipe_ctl * ctl) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int C = PIPE_C, WC = V/8, KT = D/16;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<gdn_pipe_shared *>(bytes);
    const int     lane = threadIdx.x, warp = threadIdx.y;
    const int     slice = blockIdx.x % (D/V), h = (blockIdx.x / (D/V)) % a.H, seq = blockIdx.x / ((D/V) * a.H);
    const int     v0 = slice*V;
    const int     chunks = (a.n_tokens + C - 1) / C;
    if (warp == 0 && lane == 0) {
#pragma unroll
        for (int i = 0; i < PIPE_ST; ++i) {
            gdn_mbar_init(&s.full[i], 2);
            gdn_mbar_init(&s.empty[i], WC);
        }
    }
    __syncthreads();

    if (warp >= WC) {
        // staging: warp WC q, warp WC + 1 k and the control packet
        const int     w    = warp - WC;
        const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
        const float * src  = (w == 0 ? a.q : a.k) + qoff;
        const float   sc   = w == 0 ? a.scale : 1.f;
        ctl += ((int64_t) seq * a.H + h) * chunks;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % PIPE_ST;
            float4 x[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                const int64_t tt = (int64_t) chunk*C + t;
                x[t] = make_float4(0, 0, 0, 0);
                if (tt < a.n_tokens) { gdn_read4(src + tt*a.sq2 + 4*lane, x[t]); }
            }
            constexpr int NCT = sizeof(gdn_pipe_ctl)/16;
            uint4 ct[(NCT + 31)/32];
            if (w == 1) {
#pragma unroll
                for (int i = 0; i < (NCT + 31)/32; ++i) {
                    if (lane + 32*i < NCT) { ct[i] = reinterpret_cast<const uint4 *>(ctl + chunk)[lane + 32*i]; }
                }
            }
            if (chunk >= PIPE_ST) { gdn_mbar_wait(&s.empty[slot], (chunk/PIPE_ST - 1) & 1); }
            auto & st  = s.stage[slot];
            auto & dst = w == 0 ? st.q : st.k;
#pragma unroll
            for (int t = 0; t < C; ++t) {
                dst.store2(t, 4*lane,     make_float2(x[t].x * sc, x[t].y * sc));
                dst.store2(t, 4*lane + 2, make_float2(x[t].z * sc, x[t].w * sc));
            }
            if (w == 1) {
#pragma unroll
                for (int i = 0; i < (NCT + 31)/32; ++i) {
                    if (lane + 32*i < NCT) { reinterpret_cast<uint4 *>(&st.ctl)[lane + 32*i] = ct[i]; }
                }
            }
            __syncwarp();
            if (lane == 0) { gdn_mbar_arrive(&s.full[slot]); }
        }
        return;
    }

    const int     g = lane/4, col = warp*8 + (lane % 4)*2;    // rows g and g + 8 of the accumulator, columns col, col + 1
    const int64_t soff = ((int64_t) seq*a.H + h)*D*D + (int64_t) (v0 + col)*D;
    const float * vsrc = a.v + seq*a.sv3 + h*a.sv1 + v0 + col;
    float       * out  = a.dst + ((int64_t) seq*a.n_tokens*a.H + h)*D + v0 + col;
    acc S[KT];
#pragma unroll
    for (int m = 0; m < KT; ++m) {
        const float * p = a.state + soff + m*16 + g;
        S[m].x[0] = p[0]; S[m].x[1] = p[D]; S[m].x[2] = p[8]; S[m].x[3] = p[D + 8];
    }
    auto read_v = [&](int chunk) {
        const int64_t t = (int64_t) chunk*C + g;
        float4 r = make_float4(0, 0, 0, 0);
        if (t     < a.n_tokens) { const float * p = vsrc + t*a.sv2;       r.x = p[0]; r.y = p[1]; }
        if (t + 8 < a.n_tokens) { const float * p = vsrc + (t + 8)*a.sv2; r.z = p[0]; r.w = p[1]; }
        return r;
    };
    float4 vnext = read_v(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int    slot = chunk % PIPE_ST;
        const float4 v    = vnext;
        vnext = read_v(chunk + 1);
        gdn_mbar_wait(&s.full[slot], (chunk/PIPE_ST) & 1);
        const auto & st = s.stage[slot];
        // K S and Q S: one accumulator per kind of term, so six chains overlap
        acc   ks, qs;
        acc16 kc[2], qc[2];
#pragma unroll
        for (int m = 0; m < KT; ++m) {
            b_tile bh;
            b16    bl, bf;
            gdn_acc_to_b3(S[m], bh, bl, bf);
            mma(ks,    gdn_load_a<false>(st.k.hi,   0, m*16), bh);
            mma(qs,    gdn_load_a<false>(st.q.hi,   0, m*16), bh);
            mma(kc[0], gdn_load_a<false>(st.k.lo,   0, m*16), bf);
            mma(qc[0], gdn_load_a<false>(st.q.lo,   0, m*16), bf);
            mma(kc[1], gdn_load_a<false>(st.k.full, 0, m*16), bl);
            mma(qc[1], gdn_load_a<false>(st.q.full, 0, m*16), bl);
        }
        gdn_add(ks, kc[0]); gdn_add(ks, kc[1]);
        gdn_add(qs, qc[0]); gdn_add(qs, qc[1]);
        const float e0 = st.ctl.prefix[g], e1 = st.ctl.prefix[g + 8];
        acc r, d, o;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float e  = i < 2 ? e0 : e1;
            const float vv = i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
            r.x[i] = vv - e * ks.x[i];
            o.x[i] = e * qs.x[i];
        }
        b_tile bh, bl;
        gdn_acc_to_b(r, bh, bl);
        {
            const auto mh = load<a_tile, false>(st.ctl.solve, 0, 0, false);
            const auto ml = load<a_tile, false>(st.ctl.solve, 0, 0, true);
            acc x, y;
            mma(d, mh, bh);
            mma(x, ml, bh);
            mma(y, mh, bl);
#pragma unroll
            for (int i = 0; i < 4; ++i) { d.x[i] += x.x[i] + y.x[i]; }
        }
        // out += P delta, S = decay S + K^T (suffix delta)
        const float f0 = st.ctl.suffix[g], f1 = st.ctl.suffix[g + 8], decay = st.ctl.prefix[C - 1];
        acc p[3], e;
        e.x[0] = d.x[0]*f0; e.x[1] = d.x[1]*f0; e.x[2] = d.x[2]*f1; e.x[3] = d.x[3]*f1;
        {
            gdn_acc_to_b(d, bh, bl);
            const auto mh = load<a_tile, false>(st.ctl.p, 0, 0, false);
            const auto ml = load<a_tile, false>(st.ctl.p, 0, 0, true);
            mma(p[0], mh, bh);
            mma(p[1], ml, bh);
            mma(p[2], mh, bl);
        }
        b16 dl, df;
        gdn_acc_to_b3(e, bh, dl, df);
        acc16 c[KT];
#pragma unroll
        for (int m = 0; m < KT; ++m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { S[m].x[i] *= decay; }
            mma(S[m], gdn_load_a<true>(st.k.hi, m*16, 0), bh);
            mma(c[m], gdn_load_a<true>(st.k.lo, m*16, 0), df);
        }
#pragma unroll
        for (int m = 0; m < KT; ++m) { mma(c[m], gdn_load_a<true>(st.k.full, m*16, 0), dl); }
        __syncwarp();
        if (lane == 0) { gdn_mbar_arrive(&s.empty[slot]); }
#pragma unroll
        for (int m = 0; m < KT; ++m) { gdn_add(S[m], c[m]); }
        const int64_t t = (int64_t) chunk*C + g;
#pragma unroll
        for (int i = 0; i < 4; ++i) { o.x[i] += p[0].x[i] + (p[1].x[i] + p[2].x[i]); }
        if (t < a.n_tokens) {
            float * y = out + t*a.H*D;
            y[0] = o.x[0]; y[1] = o.x[1];
        }
        if (t + 8 < a.n_tokens) {
            float * y = out + (t + 8)*a.H*D;
            y[0] = o.x[2]; y[1] = o.x[3];
        }
    }
#pragma unroll
    for (int m = 0; m < KT; ++m) {
        float * p = a.state_out + soff + m*16 + g;
        p[0] = S[m].x[0]; p[D] = S[m].x[1]; p[8] = S[m].x[2]; p[D + 8] = S[m].x[3];
    }
#else
    GGML_UNUSED_VARS(a, ctl);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

template <int V> static bool gdn_pipe_launch(int device, const ggml_cuda_gdn_mma_args & a, const gdn_pipe_ctl * ctl, cudaStream_t stream) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           ok[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        ok[device] = sizeof(gdn_pipe_shared) <= ggml_cuda_info().devices[device].smpbo &&
            cudaFuncSetAttribute((const void *) gdn_pipe<V>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(gdn_pipe_shared)) == cudaSuccess;
        if (!ok[device]) { (void) cudaGetLastError(); }
    });
    if (!ok[device]) { return false; }
    if (ctl) { gdn_pipe<V><<<a.H * a.n_seqs * (D/V), dim3(32, V/8 + 2), sizeof(gdn_pipe_shared), stream>>>(a, ctl); }
    return true;
}
// the narrowest stripes that still leave every block its own SM (ctl == nullptr: only checks)
static bool gdn_pipe_run(int device, const ggml_cuda_gdn_mma_args & a, const gdn_pipe_ctl * ctl, cudaStream_t stream) {
    const int64_t heads = a.H * a.n_seqs, nsm = ggml_cuda_info().devices[device].nsm;
    if (heads*4 <= nsm) { return gdn_pipe_launch<32>(device, a, ctl, stream); }
    if (heads*2 <= nsm) { return gdn_pipe_launch<64>(device, a, ctl, stream); }
    return gdn_pipe_launch<128>(device, a, ctl, stream);
}
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head
};

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

size_t ggml_cuda_gdn_pipe_size(int device, const ggml_cuda_gdn_mma_args & a) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_PIPE"); return !e || atoi(e) != 0; }();
    if (on && ggml_cuda_gdn_mma_supported(device, a) && gdn_pipe_run(device, a, nullptr, nullptr)) {
        return sizeof(gdn_pipe_ctl) * a.H * a.n_seqs * ((a.n_tokens + PIPE_C - 1)/PIPE_C);
    }
#else
    GGML_UNUSED_VARS(device, a);
#endif // !GGML_USE_HIP && !GGML_USE_MUSA
    return 0;
}

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream, void * scratch) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (scratch) {   // sized by ggml_cuda_gdn_pipe_size() > 0
        gdn_pipe_ctl * ctl = (gdn_pipe_ctl *) scratch;
        gdn_pipe_prep<<<dim3((a.n_tokens + PIPE_C - 1)/PIPE_C, a.H, a.n_seqs), dim3(32, 4), 0, stream>>>(a, ctl);
        gdn_pipe_run(device, a, ctl, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif // !GGML_USE_HIP && !GGML_USE_MUSA
    GGML_UNUSED(scratch);
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
