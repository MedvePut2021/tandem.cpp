// tandem.cpp: dst = Q8_0 matrix x a prompt batch, for Blackwell. MMQ loads each piece of the operands, waits for it and multiplies; at 2048 tokens the tensor
// cores then sit idle most of the time (2048 -> 12288 values: 370 us on a 5090 whose int8 rate allows ~110). Here a warp of its own requests the pieces ahead
// of time (TMA) into a ring in shared memory, the other warps only multiply. This needs the int8 values in rows of their own ("planes") instead of the 34-byte
// blocks of Q8_0; the weights are rearranged on the fly, which costs a few percent, and kept while the same layer's batches follow each other.
//
// The idea (planes made on the fly, TMA + int8 tensor cores), the swizzled shared memory layout and the fragment order follow Basalt's src/prefill/q8_gemm.cu
// (MIT License, Copyright (c) 2026 Jesús Gulfo); the pipeline is our own. The arithmetic per output value, and its order, are MMQ's.
#include "q8-dense.cuh"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstring>

static std::atomic<uint64_t> g_q8_dense_gen{1};

void ggml_cuda_q8_dense_weights_changed() {
    g_q8_dense_gen.fetch_add(1, std::memory_order_relaxed);
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_mul_mat_q8_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
}

#else

#include <cuda.h>

static constexpr int BT = 128;  // tokens per block
static constexpr int BR = 128;  // matrix rows per block
static constexpr int KP = 128;  // values of a row per piece: the swizzle span
static constexpr int S  = 2;    // ring slots; GeForce cards allow 100 KiB of shared memory per block. Smaller pieces and more slots, or 256 tokens, were no faster
static constexpr int NW = 16;   // multiplying warps, 32 tokens x 32 rows each

struct alignas(64) q8d_map { uint64_t w[16]; };
static_assert(sizeof(q8d_map) == sizeof(CUtensorMap), "tensor map size");

struct q8d_args {
    q8d_map y, y_d, x, x_d;  // activations [tokens][K] and their scales [K/32][tokens], weights [rows][K] and their scales [K/32][rows]
    float * dst;
    int64_t stride;          // of a token in dst
    int     ntok, nrow, nt, nr, nk;
};

// one ring slot: the values, and the scales of their blocks of 32
struct q8d_slot {
    int8_t y[BT*KP];
    int8_t x[BR*KP];
    float  y_d[KP/32*BT];
    float  x_d[KP/32*BR];
};
static_assert(sizeof(q8d_slot) % 1024 == 0, "the swizzle needs 1024-byte alignment");

static constexpr size_t q8d_smem = S*(sizeof(q8d_slot) + 2*sizeof(uint64_t));

#ifdef BLACKWELL_MMA_AVAILABLE
static __device__ __forceinline__ unsigned q8d_s(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }

static __device__ __forceinline__ void q8d_tma(void * d, const q8d_map * m, const int c0, const int c1, uint64_t * bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :: "r"(q8d_s(d)), "l"(m), "r"(c0), "r"(c1), "r"(q8d_s(bar)) : "memory");
}
static __device__ __forceinline__ void q8d_wait(uint64_t * bar, const unsigned parity) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n@!done bra wait_%=;\n}"
        :: "r"(q8d_s(bar)), "r"(parity) : "memory");
}
static __device__ __forceinline__ void q8d_ld4(unsigned * r, const int8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(q8d_s(p)));
}
// offset of byte k of row i in a slot's plane, CU_TENSOR_MAP_SWIZZLE_128B: address bits 4-6 flipped by bits 7-9
static __device__ __forceinline__ int q8d_sw(const int i, const int k) { return i*KP + (k ^ ((i & 7) << 4)); }
#endif // BLACKWELL_MMA_AVAILABLE

// older CUDA 12 compilers (12.6) refuse __grid_constant__ in the passes for cards before Volta, where the kernel is empty anyway (as CCCL's _CCCL_GRID_CONSTANT)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define Q8D_GRID_CONSTANT __grid_constant__
#else
#define Q8D_GRID_CONSTANT
#endif

__launch_bounds__((NW + 1)*32, 1)
static __global__ void mul_mat_q8_dense(const Q8D_GRID_CONSTANT q8d_args p) {
#ifdef BLACKWELL_MMA_AVAILABLE
    extern __shared__ __align__(1024) char q8d_mem[];
    q8d_slot * slot = (q8d_slot *) q8d_mem;
    uint64_t * full  = (uint64_t *) (slot + S);
    uint64_t * empty = full + S;

    if (threadIdx.x == 0) {
        for (int s = 0; s < S; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"  :: "r"(q8d_s(full + s)) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(q8d_s(empty + s)), "r"(NW) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    // neighbouring blocks share the rows' pieces: groups of 8 row tiles, all of a group's row tiles for a token tile first
    constexpr int G = 8;
    const int grp = blockIdx.x / (G*p.nt);
    const int rem = blockIdx.x - grp*G*p.nt;
    const int ng  = min(G, p.nr - grp*G);
    const int r0  = (grp*G + rem % ng)*BR;
    const int t0  = (rem / ng)*BT;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    if (warp == NW) {
        if (lane == 0) {
            for (int k = 0; k < p.nk; ++k) {
                const int s = k % S;
                if (k >= S) {
                    q8d_wait(empty + s, (k/S - 1) & 1);
                }
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(q8d_s(full + s)), "r"((unsigned) sizeof(q8d_slot)) : "memory");
                q8d_tma(slot[s].y,   &p.y,   k*KP, t0, full + s);
                q8d_tma(slot[s].x,   &p.x,   k*KP, r0, full + s);
                q8d_tma(slot[s].y_d, &p.y_d, t0, k*(KP/32), full + s);
                q8d_tma(slot[s].x_d, &p.x_d, r0, k*(KP/32), full + s);
            }
        }
        return;
    }

    // a product: 16 tokens (A) x 8 rows (B) x 32 values
    constexpr int MT = 2, MR = 4;
    const int wt = (warp / 4)*32, wr = (warp % 4)*32;
    const int m  = lane >> 3;
    const int a_i = (lane & 7) + ((m & 1) << 3), a_k = (m >> 1)*16;  // matrices: rows 0-7 / 8-15, then values 0-15 / 16-31
    const int b_i = (lane & 7) + ((m >> 1) << 3), b_k = (m & 1)*16;  // two B tiles at once: values 0-15 / 16-31, then the next 8 rows
    const int ci = lane >> 2, cj = 2*(lane & 3);

    float acc[MT][MR][4] = {};

    for (int k = 0; k < p.nk; ++k) {
        const int s = k % S;
        const q8d_slot & q = slot[s];
        q8d_wait(full + s, (k/S) & 1);

#pragma unroll
        for (int ks = 0; ks < KP/32; ++ks) {
            unsigned a[MT][4], b[MR][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q8d_ld4(a[mt], q.y + q8d_sw(wt + mt*16 + a_i, ks*32 + a_k));
            }
#pragma unroll
            for (int mr = 0; mr < MR; mr += 2) {
                q8d_ld4(b[mr], q.x + q8d_sw(wr + mr*8 + b_i, ks*32 + b_k));  // fills b[mr] and b[mr + 1]
            }
            float da[MT][2], db[MR][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                da[mt][0] = q.y_d[ks*BT + wt + mt*16 + ci];
                da[mt][1] = q.y_d[ks*BT + wt + mt*16 + ci + 8];
            }
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const float2 d = *(const float2 *) &q.x_d[ks*BR + wr + mr*8 + cj];
                db[mr][0] = d.x;
                db[mr][1] = d.y;
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c[4];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                        : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]), "r"(b[mr][0]), "r"(b[mr][1]), "r"(0));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[mt][mr][l] += c[l]*db[mr][l & 1]*da[mt][l >> 1];
                    }
                }
            }
        }

        __syncwarp();
        if (lane == 0) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(q8d_s(empty + s)) : "memory");
        }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + wt + mt*16 + h*8 + ci;
            if (t >= p.ntok) {
                continue;
            }
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = r0 + wr + mr*8 + cj;
                if (r < p.nrow) {
                    *(float2 *) (p.dst + t*p.stride + r) = make_float2(acc[mt][mr][2*h], acc[mt][mr][2*h + 1]);
                }
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // BLACKWELL_MMA_AVAILABLE
}

// 34-byte blocks -> planes, 4 blocks per warp, 4 values per thread; the same bytes, the scales widened to FP32
static __global__ void q8_dense_weights(const uint16_t * __restrict__ x, int * __restrict__ q, float * __restrict__ d, const int nrow, const int nb, const int64_t stride_d) {
    const int64_t i = (int64_t) blockIdx.x*(blockDim.x/8) + threadIdx.x/8;
    if (i >= (int64_t) nrow*nb) {
        return;
    }
    const int l = threadIdx.x % 8;
    const uint16_t * b = x + i*17;
    q[i*8 + l] = (int) b[1 + 2*l] | ((int) b[2 + 2*l] << 16);
    if (l == 0) {
        d[(i % nb)*stride_d + i/nb] = __half2float(*(const half *) b);
    }
}

// as quantize_mmq_q8_1, into planes
static __global__ void q8_dense_quantize(const float4 * __restrict__ x, char4 * __restrict__ q, float * __restrict__ d, const int ntok, const int nb, const int64_t stride_x, const int64_t stride_d) {
    const int64_t i = (int64_t) blockIdx.x*(blockDim.x/8) + threadIdx.x/8;
    if (i >= (int64_t) ntok*nb) {
        return;
    }
    const int l = threadIdx.x % 8;
    const int t = i / nb, k = i % nb;
    const float4 v = x[t*stride_x + k*8 + l];
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fabsf(v.z)), fabsf(v.w));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFu << (threadIdx.x % 32 / 8 * 8), amax, o));
    }
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    q[i*8 + l] = make_char4(roundf(v.x*d_inv), roundf(v.y*d_inv), roundf(v.z*d_inv), roundf(v.w*d_inv));
    if (l == 0) {
        d[k*stride_d + t] = amax > 0.0f ? 1.0f / d_inv : 0.0f;
    }
}

typedef CUresult (*q8d_encode_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *, const cuuint32_t *,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static q8d_encode_t q8d_encode() {
    static const q8d_encode_t f = []() -> q8d_encode_t {
        void * p = nullptr;
        cudaDriverEntryPointQueryResult st;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &st) != cudaSuccess || st != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return (q8d_encode_t) p;
    }();
    return f;
}

static bool q8d_make_map(q8d_map & out, const void * data, const bool codes, const int64_t n0, const int64_t n1, const int64_t stride_bytes, const int b0, const int b1) {
    CUtensorMap m;
    const cuuint64_t dim[2] = { (cuuint64_t) n0, (cuuint64_t) n1 }, str[1] = { (cuuint64_t) stride_bytes };
    const cuuint32_t box[2] = { (cuuint32_t) b0, (cuuint32_t) b1 }, one[2] = { 1, 1 };
    if (q8d_encode()(&m, codes ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<void *>(data), dim, str, box, one,
            CU_TENSOR_MAP_INTERLEAVE_NONE, codes ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    memcpy(&out, &m, sizeof(m));
    return true;
}

// planes of [n][k] values: the codes, then the scales
static size_t q8d_off(const int64_t n, const int64_t k) { return GGML_PAD((size_t) (n*k), 256); }
static size_t q8d_size(const int64_t n, const int64_t k) { return q8d_off(n, k) + GGML_PAD((size_t) (k/32*GGML_PAD(n, 128)*sizeof(float)), 256); }

bool ggml_cuda_mul_mat_q8_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // GGML_CUDA_Q8_DENSE=0: off
    static const bool on = !getenv("GGML_CUDA_Q8_DENSE") || atoi(getenv("GGML_CUDA_Q8_DENSE")) != 0;
    const int64_t K = src0->ne[0], R = src0->ne[1], T = src1->ne[1];
    if (!on || dst->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            K < 512 || K % KP != 0 || R < 1024 || R % 2 != 0 || T < 512 || ggml_nrows(src0) != R || ggml_nrows(src1) != T ||
            src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || src1->nb[1] % 16 != 0 || dst->nb[1] % 8 != 0 || (uintptr_t) src1->data % 16 != 0 || (uintptr_t) dst->data % 8 != 0 ||
            ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc < GGML_CUDA_CC_BLACKWELL || ggml_cuda_highest_compiled_arch(dev.cc) < GGML_CUDA_CC_BLACKWELL || dev.cc >= GGML_CUDA_CC_RUBIN || q8d_encode() == nullptr) {
        return false;
    }
    cudaStream_t stream = ctx.stream();

    // the weights' planes: kept in a ring of a layer's size (layer-major prompts run all batches of a layer in a row). Not while a CUDA graph is captured
    // (its replays would write the ring behind our back) and not on a second stream: there from the pool, made each time
    auto & c = ctx.q8_dense;
    const ggml_backend_buffer_t wb = src0->view_src ? src0->view_src->buffer : src0->buffer;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    const size_t need = q8d_size(R, K);
    // GGML_CUDA_Q8_DENSE_KEEP=0: never kept
    static const bool keep_on = !getenv("GGML_CUDA_Q8_DENSE_KEEP") || atoi(getenv("GGML_CUDA_Q8_DENSE_KEEP")) != 0;
    bool keep = keep_on && cap == cudaStreamCaptureStatusNone && ctx.curr_stream_no == 0 && wb && ggml_backend_buffer_get_usage(wb) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && need <= c.SIZE;
    if (keep && c.mem == nullptr && (c.failed || cudaMalloc((void **) &c.mem, c.SIZE) != cudaSuccess)) {
        (void) cudaGetLastError();
        c.mem    = nullptr;
        c.failed = true;
        keep     = false;
    }

    ggml_cuda_pool_alloc<char> wp(ctx.pool());
    char * w    = nullptr;
    bool   have = false;
    if (keep) {
        const uint64_t gen = g_q8_dense_gen.load(std::memory_order_relaxed);
        if (c.gen != gen) {
            c.gen = gen;
            for (auto & e : c.e) { e.data = nullptr; }
        }
        for (auto & e : c.e) {
            if (e.data == src0->data && e.k == K && e.r == R) {
                w    = c.mem + e.off;
                have = true;
            }
        }
        if (!have) {
            if (c.pos + need > c.SIZE) {
                c.pos = 0;
            }
            int slot = -1;
            for (int i = 0; i < c.N; ++i) {
                auto & e = c.e[i];
                if (e.data != nullptr && e.off < c.pos + need && c.pos < e.off + e.size) {
                    e.data = nullptr;
                }
                if (e.data == nullptr) {
                    slot = i;
                }
            }
            if (slot < 0) {
                slot = c.next++ % c.N;
            }
            c.e[slot] = { src0->data, K, R, c.pos, need };
            w      = c.mem + c.pos;
            c.pos += need;
        }
    } else {
        w = wp.alloc(need);
    }
    const int64_t sr = GGML_PAD(R, 128), st = GGML_PAD(T, 128);
    ggml_cuda_pool_alloc<char> yp(ctx.pool(), q8d_size(T, K) + 256);
    char * y = (char *) GGML_PAD((uintptr_t) yp.get(), 256);

    q8d_args a;
    if ((uintptr_t) w % 128 != 0 ||
            !q8d_make_map(a.y,   y,                true,  K,  T,    K,    KP,    BT) || !q8d_make_map(a.y_d, y + q8d_off(T, K), false, T, K/32, st*4, BT, KP/32) ||
            !q8d_make_map(a.x,   w,                true,  K,  R,    K,    KP,    BR) || !q8d_make_map(a.x_d, w + q8d_off(R, K), false, R, K/32, sr*4, BR, KP/32)) {
        if (keep && !have) {
            for (auto & e : c.e) { e.data = nullptr; }
        }
        return false;
    }
    a.dst    = (float *) dst->data;
    a.stride = dst->nb[1]/sizeof(float);
    a.ntok   = T;
    a.nrow   = R;
    a.nt     = (T + BT - 1)/BT;
    a.nr     = (R + BR - 1)/BR;
    a.nk     = K/KP;

    if (!have) {
        q8_dense_weights<<<(R*(K/32) + 31)/32, 256, 0, stream>>>((const uint16_t *) src0->data, (int *) w, (float *) (w + q8d_off(R, K)), R, K/32, sr);
    }
    q8_dense_quantize<<<(T*(K/32) + 31)/32, 256, 0, stream>>>((const float4 *) src1->data, (char4 *) y, (float *) (y + q8d_off(T, K)), T, K/32, src1->nb[1]/16, st);

    static bool attr[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(mul_mat_q8_dense, cudaFuncAttributeMaxDynamicSharedMemorySize, q8d_smem));
        attr[ctx.device] = true;
    }
    mul_mat_q8_dense<<<a.nt*a.nr, (NW + 1)*32, q8d_smem, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP || GGML_USE_MUSA
