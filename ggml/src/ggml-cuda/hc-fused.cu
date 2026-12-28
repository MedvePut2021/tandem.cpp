// Fused hyper-connection mix (qwen4exp, GGML_CUDA_HC_MIX_FUSE): replaces the node run
//   RMS_NORM -> MUL(norm weight) -> [views] -> MUL_MAT(down, BF16) -> SILU -> MUL_MAT(up, BF16) -> [views] -> DSV4_HC_PRE(gated)
// with two kernels for small batches:
//   A: per-stream RMS norm, the down projection over the normed input and SiLU (block 0 also stores the per-stream
//      norm scales); when the next node is the inject projection of the same normed input (MUL_MAT, BF16), extra
//      blocks compute it too
//   B: the normed input (written out as hc_norm), the up projection, the sigmoid gate and the scaled sum over the streams
// GGML_CUDA_HC_MIX_POST=1: when the run is preceded by the DSV4_HC_POST that produces its input, A also computes that
// post on the fly (every block for its own reads, block 0 writes it), with the same float operations as the post kernel.
// The sums run in a different order than the separate kernels, so results match to rounding, not bit for bit;
// the folded post and the normed input are the same values as the separate kernels give.
// Q8_0 weights (down, inject, up all Q8_0; e.g. llama-quantize COPY --tensor-type "hc_.*=q8_0"): the same kernels read the
// int8 codes and their block scales (8 codes as four 2-byte loads: a 34-byte block is only 2-byte aligned); the
// activations stay f32 (weight-only int8, as Basalt's hc8). Batches past HCF_MAX_TOK use ggml's Q8_0 matmul.
#include "hc-fused.cuh"
#include "hc-prompt.cuh"
#include "unary.cuh"  // ggml_cuda_op_silu_single (the GDN conv fusion)

#include <array>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_bf16.h> // HIP/MUSA: vendors/*.h (via common.cuh) map the bf16 types
#endif

static constexpr int HCF_HC        = 4;   // streams
static constexpr int HCF_MAX_TOK   = 8;   // tokens per launch (decode, speculative verify)
static constexpr int HCF_A_THREADS = 256;
static constexpr int HCF_B_E       = 8;   // outputs per block (one warp each)

// the DSV4_HC_POST folded into kernel A: x[i0, s, t] = (bo[i0, t] + add[i0, t]*sigmoid(gate[t]))*pv(s, t) + res[i0, s, t]
struct hcf_post {
    const float * bo;   // [n_embd, NT] block output, null when no post is folded
    const float * res;  // [n_embd, hc, NT] residual in
    const float * pl;   // post logits, (s, t) at s*sp0 + t*sp1
    const float * add;  // [n_embd, NT] or null
    const float * gate; // [1, NT] (t at t*sg1)
    int64_t sbo_t, sres_t, sp0, sp1, sadd_t, sg1;
    int   sig;
    float p_in, p_out;
};

// Q8_0: the 8 codes of 8-element group k8 of a row (as two little-endian words) and their block's scale
static __device__ __forceinline__ uint2 hcf_q8_codes(const block_q8_0 * row, int k8, float & d) {
    const block_q8_0 * b = row + (k8 >> 2);
    const uint16_t * q = (const uint16_t *) (b->qs + 8*(k8 & 3));
    d = __half2float(b->d);
    return make_uint2((uint32_t) q[0] | (uint32_t) q[1] << 16, (uint32_t) q[2] | (uint32_t) q[3] << 16);
}
static __device__ __forceinline__ float4 hcf_i8x4(uint32_t v) {
    return make_float4((float) (int8_t) v, (float) (int8_t) (v >> 8), (float) (int8_t) (v >> 16), (float) (int8_t) (v >> 24));
}

// one word of each 32-byte sector of the byte ranges, in order
struct side_warm_args { const char * p[4]; size_t n[4]; int nr; uint32_t * sink; };
static __global__ void k_side_warm(const side_warm_args w) {
    const size_t step = (size_t) gridDim.x*blockDim.x;
    const size_t i0   = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    for (int r = 0; r < w.nr; ++r) {
        const volatile uint32_t * p = (const volatile uint32_t *) w.p[r];
        for (size_t i = i0; i < w.n[r]/32; i += step) {
            acc ^= p[8*i];
        }
    }
    if (acc == 0x5bd1e995u) {
        *w.sink = acc; // keeps the loads
    }
}

void ggml_cuda_side_warm_join(ggml_backend_cuda_context & ctx) {
    if (ctx.side_open) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ctx.side_ev[1], 0));
        ctx.side_open = false;
    }
}

void ggml_cuda_side_warm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool rec) {
    static const std::array<size_t, 3> mib = [&ctx] {
        std::array<int, 3> v = { 0, 0, 0 };
        if (const char * e = getenv("GGML_CUDA_SIDE_WARM")) {
            if (atoi(e) < 0) {
                int l2 = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, ctx.device));
#endif
                if (l2 >= 30 << 20) {
                    v = { 16, 4, 8 }; // best or level with the best on a 5090, 5070 Ti and 5060 Ti (2026-12-26); untested on a smaller L2: off
                }
            } else {
                sscanf(e, "%d,%d,%d", &v[0], &v[1], &v[2]);
            }
        }
        return std::array<size_t, 3>{ (size_t) std::max(0, v[0]) << 20, (size_t) std::max(0, v[1]) << 20, (size_t) std::max(0, v[2]) << 20 };
    }();
    // blocks of 256 threads: the pace. Too fast slows the kernels beside it, too slow makes the join wait: 48 on a 5090 (170 SMs) and a 5070 Ti (70),
    // 32 on a 5060 Ti (36)
    static const int n_blk = getenv("GGML_CUDA_SIDE_WARM_BLK") ? std::max(1, atoi(getenv("GGML_CUDA_SIDE_WARM_BLK"))) :
        std::max(1, std::min(48, ggml_cuda_info().devices[ctx.device].nsm*8/9));
    if (mib[0] + mib[1] + mib[2] == 0 || ctx.curr_stream_no != 0) {
        return;
    }
    side_warm_args w = {};
    size_t left = 0;
    bool ffn = false, first = true;
    for (int k = i; k < cgraph->n_nodes && w.nr < 4; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_MOE_DOORBELL || t->op == GGML_OP_HOST_ADD) {
            break; // the GPU-CPU split stages its own weights
        }
        ffn = ffn || t->op == GGML_OP_MUL_MAT_ID;
        if (t->op != GGML_OP_MUL_MAT || ggml_nbytes(t->src[0]) < ((size_t) 4 << 20)) {
            continue;
        }
        const ggml_tensor * q = t->src[0];
        const ggml_backend_buffer_t buf = q->view_src ? q->view_src->buffer : q->buffer;
        if (q->op != GGML_OP_NONE || !ggml_is_contiguous(q) || buf == nullptr || ggml_backend_buffer_is_host(buf) ||
                ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        if (first) {
            first = false;
            left  = rec ? mib[2] : ffn ? mib[1] : mib[0];
        }
        size_t & done = ctx.side_done[q->data];
        const size_t n = std::min(left, ggml_nbytes(q) - std::min(done, ggml_nbytes(q))) & ~(size_t) 127;
        if (n > 0) {
            w.p[w.nr] = (const char *) q->data + done;
            w.n[w.nr] = n;
            w.nr++;
            done += n;
            left -= n;
        }
        if (left < 128) {
            break;
        }
    }
    if (w.nr == 0) {
        return;
    }
    ggml_cuda_side_warm_join(ctx);
    if (ctx.side_sink == nullptr) {
        CUDA_CHECK(cudaMalloc(&ctx.side_sink, sizeof(uint32_t)));
        for (auto & e : ctx.side_ev) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
    }
    w.sink = ctx.side_sink;
    cudaStream_t aux = ctx.stream(ctx.device, GGML_CUDA_MAX_STREAMS - 2);
    CUDA_CHECK(cudaEventRecord(ctx.side_ev[0], ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(aux, ctx.side_ev[0], 0));
    k_side_warm<<<n_blk, 256, 0, aux>>>(w);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ctx.side_ev[1], aux));
    ctx.side_open = true;
}


// threads are split by stream (HCF_A_THREADS/HC per stream), so each thread keeps one sum of squares and one partial
// dot per row and token; RPB rows per block: more rows per block means fewer blocks re-reading x, which matters as the
// token count grows (x traffic = blocks * D * NT)
template <int NT, int RPB, bool Q8>
static __global__ void __launch_bounds__(HCF_A_THREADS) hc_mix_a(
        const hcf_post pp,
        float * x,                // [n_embd, hc, NT] residual (written by block 0 when a post is folded)
        const float * w_norm,     // [n_embd*hc]
        const void * w_dn,        // [D, R] row-major: row r at r*D (BF16, or Q8_0 blocks)
        const void * w_inj,       // [D, n_inj] or null: rows R.. R+n_inj-1
        float * rs_out,           // [NT][HC] norm scale per token and stream
        float * lo_out,           // [R, NT] silu(down)
        float * inj_out,          // [n_inj, NT] inject (no activation)
        const int n_embd, const int R, const int n_rows, const float eps,
        const int64_t sx_t, const int64_t slo_t, const int64_t sinj_t, const float dscale) {
    constexpr int TPS = HCF_A_THREADS/HCF_HC;   // threads per stream
    constexpr int WPS = TPS/32;                 // warps per stream
    constexpr int NV  = (RPB + 1)*NT;           // values per thread to reduce: dots and the sum of squares
    const int D   = n_embd*HCF_HC;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int s   = tid / TPS, u = tid % TPS;   // this thread's stream
    const int r0  = blockIdx.x*RPB;

    __shared__ float s_red[HCF_A_THREADS/32][NV];
    __shared__ float s_pv[NT][HCF_HC], s_g[NT];

    const char * w_row[RPB];
    const int64_t rsb = Q8 ? (int64_t) (D/QK8_0)*sizeof(block_q8_0) : (int64_t) D*sizeof(nv_bfloat16); // row bytes
#pragma unroll
    for (int j = 0; j < RPB; ++j) {
        const int r = r0 + j;
        w_row[j] = r < R ? (const char *) w_dn + r*rsb : (r < n_rows ? (const char *) w_inj + (r - R)*rsb : nullptr);
    }

    ggml_cuda_pdl_sync();

    float ss[NT], p[RPB][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ss[t] = 0.0f;
#pragma unroll
        for (int j = 0; j < RPB; ++j) { p[j][t] = 0.0f; }
    }
    if (pp.bo) {
        if (tid < NT*HCF_HC) {
            const int t = tid / HCF_HC, q = tid % HCF_HC;
            float pv = pp.pl[q*pp.sp0 + t*pp.sp1];
            if (pp.sig) {
                // same operations as the post kernel
                pv = pp.p_out * (1.0f / (1.0f + expf(-(pp.p_in * pv))));
            }
            s_pv[t][q] = pv;
        }
        if (tid < NT && pp.add) {
            s_g[tid] = 1.0f / (1.0f + expf(-pp.gate[tid*pp.sg1]));
        }
        __syncthreads();
    }
    const float4 * x4  = (const float4 *) x;
    const float4 * wn4 = (const float4 *) w_norm;
    const int E8 = n_embd/8;
    // 16-byte weight loads: 8 elements per row and iteration, as two float4 halves (n_embd % 8 == 0)
    for (int k8 = s*E8 + u; k8 < (s + 1)*E8; k8 += TPS) {
        uint4 raw[RPB];
        float qd[RPB];
#pragma unroll
        for (int j = 0; j < RPB; ++j) {
            if constexpr (Q8) {
                qd[j] = 0.0f;
                const uint2 c = w_row[j] ? hcf_q8_codes((const block_q8_0 *) w_row[j], k8, qd[j]) : make_uint2(0, 0);
                raw[j] = make_uint4(c.x, c.y, 0, 0);
            } else {
                raw[j] = w_row[j] ? ((const uint4 *) w_row[j])[k8] : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int    k4 = 2*k8 + h;
            const float4 wn = wn4[k4];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float4 v;
                if (pp.bo) {
                    const int i0 = 4*k4 - s*n_embd;
                    float4 xb = *(const float4 *) (pp.bo + i0 + t*pp.sbo_t);
                    if (pp.add) {
                        const float4 a = *(const float4 *) (pp.add + i0 + t*pp.sadd_t);
                        const float  g = s_g[t];
                        xb = make_float4(__fadd_rn(xb.x, __fmul_rn(a.x, g)), __fadd_rn(xb.y, __fmul_rn(a.y, g)),
                                         __fadd_rn(xb.z, __fmul_rn(a.z, g)), __fadd_rn(xb.w, __fmul_rn(a.w, g)));
                    }
                    const float  pv = s_pv[t][s];
                    const float4 r  = *(const float4 *) (pp.res + 4*k4 + t*pp.sres_t);
                    // the post kernel's x*pv + residual compiles to one fma
                    v = make_float4(__fmaf_rn(xb.x, pv, r.x), __fmaf_rn(xb.y, pv, r.y), __fmaf_rn(xb.z, pv, r.z), __fmaf_rn(xb.w, pv, r.w));
                    if (blockIdx.x == 0) {
                        ((float4 *) x)[k4 + t*(sx_t/4)] = v;
                    }
                } else {
                    v = x4[k4 + t*(sx_t/4)];
                }
                ss[t] += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
                const float4 xw = make_float4(v.x*wn.x, v.y*wn.y, v.z*wn.z, v.w*wn.w);
#pragma unroll
                for (int j = 0; j < RPB; ++j) {
                    if constexpr (Q8) {
                        const float4 w = hcf_i8x4(h ? raw[j].y : raw[j].x);
                        p[j][t] += qd[j]*(w.x*xw.x + w.y*xw.y + w.z*xw.z + w.w*xw.w);
                    } else {
                        const unsigned int u0 = h ? raw[j].z : raw[j].x, u1 = h ? raw[j].w : raw[j].y;
                        const float2 lo2 = __bfloat1622float2(*(const nv_bfloat162 *) &u0);
                        const float2 hi2 = __bfloat1622float2(*(const nv_bfloat162 *) &u1);
                        p[j][t] += lo2.x*xw.x + lo2.y*xw.y + hi2.x*xw.z + hi2.y*xw.w;
                    }
                }
            }
        }
    }
    // reduce within each warp, then over the warps of a stream
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        float v = i < RPB*NT ? p[i / NT][i % NT] : ss[i - RPB*NT];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { v += ggml_cuda_shfl_xor(v, o, 32); }
        if (lane == 0) { s_red[warp][i] = v; }
    }
    __syncthreads();
    // per stream totals: stream q is warps q*WPS .. q*WPS + WPS-1
    auto tot = [&](int q, int i) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < WPS; ++w) { v += s_red[q*WPS + w][i]; }
        return v;
    };
    if (tid < RPB*NT) {
        const int j = tid / NT, t = tid % NT;
        const int r = r0 + j;
        if (r < n_rows) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < HCF_HC; ++q) {
                v += rsqrtf(tot(q, RPB*NT + t) / (float) n_embd + eps) * tot(q, j*NT + t);
            }
            v *= dscale;   // 1 unless the merged form's SCALE node is folded (x*1 is exact)
            if (r >= R) {
                inj_out[(r - R) + t*sinj_t] = v;
            } else {
                lo_out[r + t*slo_t] = v / (1.0f + expf(-v));
            }
        }
    }
    if (blockIdx.x == 0 && tid < NT*HCF_HC) {
        const int t = tid / HCF_HC, q = tid % HCF_HC;
        rs_out[tid] = rsqrtf(tot(q, RPB*NT + t) / (float) n_embd + eps);
    }
}

template <int NT, bool Q8>
static __global__ void hc_mix_b(
        const float * x,          // [D, NT] residual
        const float * w_norm,     // [D]
        const float * rs,         // [NT][HC] norm scales from A
        const float * lo,         // [R, NT]
        const void * w_up,        // [R, D] row-major: row d at d*R (BF16, or Q8_0 blocks)
        float * xn,               // [D, NT] normed input (hc_norm), written here
        float * mixed,            // [n_embd, NT]
        const float * inj_src,    // inject from A's scratch, copied to inj_dst (or null)
        float * inj_dst, const int n_inj_vals,
        const int n_embd, const int R, const float scale,
        const int64_t sx_t, const int64_t sxn_t, const int64_t slo_t, const int64_t smx_t) {
    extern __shared__ float s_lo[]; // [NT][R]
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < R*NT; i += blockDim.x) {
        s_lo[i] = lo[(i % R) + (i / R)*slo_t];
    }
    if (inj_src && blockIdx.x == 0) {
        for (int i = threadIdx.x; i < n_inj_vals; i += blockDim.x) { inj_dst[i] = inj_src[i]; }
    }
    __syncthreads();

    // one warp per output e: 8 lanes per gate row (lane/8 = stream s), each lane one partial sum per token over a
    // 16-byte column stride of 8; 3 shuffles per token sum a row, 2 more the gated terms of the 4 streams
    // (llama-moe: 7900 XTX 15.4 -> 14.4 us at 4 tokens vs 32 lanes over all 4 rows; the second pass of that layout ran
    // 8 of 32 lanes with R = 320)
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = blockIdx.x*HCF_B_E + warp;
    if (e >= n_embd) {
        return;
    }
    static_assert(HCF_HC*8 == 32, "8 lanes per stream row");
    const int s = lane / 8, q = lane % 8;
    const int64_t rw = (int64_t) (s*n_embd + e);
    const uint4 * row = (const uint4 *) ((const nv_bfloat16 *) w_up + rw*R);
    const block_q8_0 * rowq = (const block_q8_0 *) w_up + rw*(R/QK8_0);
    float g[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { g[t] = 0.0f; }
    for (int j8 = q; j8 < R/8; j8 += 8) {
        if constexpr (Q8) {
            float d;
            const uint2 c = hcf_q8_codes(rowq, j8, d);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4 w = hcf_i8x4(h ? c.y : c.x);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 l = *(const float4 *) &s_lo[t*R + 8*j8 + 4*h];
                    g[t] += d*(w.x*l.x + w.y*l.y + w.z*l.z + w.w*l.w);
                }
            }
            continue;
        }
        const uint4 raw = row[j8];
        const unsigned int u[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 wv = __bfloat1622float2(*(const nv_bfloat162 *) &u[c]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float2 l = *(const float2 *) &s_lo[t*R + 8*j8 + 2*c];
                g[t] += wv.x*l.x + wv.y*l.y;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) { g[t] += ggml_cuda_shfl_xor(g[t], o, 32); }
    }
    float term = 0.0f;
    if (q < NT) {
        const int t = q;
        float gv = 0.0f;
#pragma unroll
        for (int k = 0; k < NT; ++k) { gv = k == t ? g[k] : gv; }
        const int k = s*n_embd + e;
        // same operations as rms_norm -> mul
        const float xnv = (x[k + t*sx_t]*rs[t*HCF_HC + s])*w_norm[k];
        xn[k + t*sxn_t] = xnv;
        term = xnv * (1.0f / (1.0f + expf(-gv)));
    }
    term += ggml_cuda_shfl_xor(term, 8, 32);
    term += ggml_cuda_shfl_xor(term, 16, 32);
    if (lane < NT) {
        mixed[e + lane*smx_t] = scale*term;
    }
}

static bool hcf_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// the tensor whose memory a view chain ends in
static const ggml_tensor * hcf_base(const ggml_tensor * t) {
    while (t->view_src) { t = t->view_src; }
    return t;
}

static bool hcf_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// does any node after `after` read tensor t (or a view of it)
bool ggml_backend_cuda_context::read_after(const ggml_cgraph * cgraph, int after, const ggml_tensor * t) {
    auto & ix = last_reader;
    const auto at = [&](const ggml_tensor * p) {
        size_t h = (size_t) (((uint64_t) (uintptr_t) p >> 4)*0x9E3779B97F4A7C15ull >> 20) & (ix.slots.size() - 1);
        while (ix.slots[h].first != nullptr && ix.slots[h].first != p) { h = (h + 1) & (ix.slots.size() - 1); }
        return h;
    };
    if (ix.epoch != q8_cache_epoch || ix.graph != cgraph) {
        size_t n_src = 0;
        for (int k = 0; k < cgraph->n_nodes; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) { n_src += cgraph->nodes[k]->src[s] != nullptr; }
        }
        size_t n = 1024;
        while (n < 2*n_src) { n *= 2; }
        ix.slots.assign(n, { nullptr, -1 });
        for (int k = 0; k < cgraph->n_nodes; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[k]->src[s]) {
                    const ggml_tensor * b = hcf_base(cgraph->nodes[k]->src[s]);
                    ix.slots[at(b)] = { b, k };
                }
            }
        }
        ix.epoch = q8_cache_epoch;
        ix.graph = cgraph;
    }
    return ix.slots[at(t)].second > after;   // an empty slot holds -1
}

static int hc_mix_fuse_at(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, const ggml_tensor * post);

int ggml_cuda_hc_mix_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_HC_MIX_FUSE") != nullptr && atoi(getenv("GGML_CUDA_HC_MIX_FUSE")) != 0;
    if (!enabled) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_DSV4_HC_POST) {
        // opt-in: every A block then reads the post inputs instead of x (+50% bytes), which costs more than the
        // saved kernel once the speculative verify windows grow (MTP smoke: -4%), and is about even at one token
        static const bool post_on = getenv("GGML_CUDA_HC_MIX_POST") != nullptr && atoi(getenv("GGML_CUDA_HC_MIX_POST")) != 0;
        if (!post_on && !ggml_cuda_hc_prompt_ok(node->ne[2])) {
            return 0;
        }
        int j = i + 1;
        while (j < cgraph->n_nodes && hcf_is_view(cgraph->nodes[j])) { ++j; }
        if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RMS_NORM && hcf_base(cgraph->nodes[j]->src[0]) == node) {
            const int r = hc_mix_fuse_at(ctx, cgraph, j, node);
            if (r > 0) {
                return r + (j - i);
            }
        }
        return 0; // the post runs alone, the run after it may still fuse
    }
    return hc_mix_fuse_at(ctx, cgraph, i, nullptr);
}

static int hc_mix_fuse_at(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, const ggml_tensor * post) {
    const int n = cgraph->n_nodes;
    ggml_tensor * nd[6];
    int idx[6];
    const ggml_op want[6] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
    // the merged form (one down_inject matrix: R down rows then the inject rows; build_hc_mix): MUL_MAT -> SCALE (1/hc)
    // -> VIEW(the down rows) -> SILU; the inject rows stay in the SCALE output, which the next hc post reads by a view
    ggml_tensor * sc = nullptr;
    int j = i;
    for (int k = 0; k < 6; ++k) {
        while (k > 0 && j < n && hcf_is_view(cgraph->nodes[j])) { ++j; }
        if (k == 3 && j < n && cgraph->nodes[j]->op == GGML_OP_SCALE && sc == nullptr) {
            sc = cgraph->nodes[j]; ++j;
            while (j < n && hcf_is_view(cgraph->nodes[j])) { ++j; }
        }
        if (j >= n || cgraph->nodes[j]->op != want[k]) {
            return 0;
        }
        nd[k] = cgraph->nodes[j]; idx[k] = j; ++j;
    }
    ggml_tensor * rn = nd[0], * mul = nd[1], * dn = nd[2], * act = nd[3], * up = nd[4], * pre = nd[5];
    static const bool merged_off = getenv("GGML_CUDA_HC_MIX_MERGED") && atoi(getenv("GGML_CUDA_HC_MIX_MERGED")) == 0; // A/B switch
    if (sc && merged_off) return 0;
    const ggml_tensor * x = rn->src[0];
    const int64_t n_embd = x->ne[0], nt = x->ne[2];

    // more tokens: the prompt kernels (hc-prompt.cu), Q8_0 and the merged matrix only
    const bool prompt = nt > HCF_MAX_TOK && ggml_cuda_hc_prompt_ok(nt);
    if (prompt && (sc == nullptr || nd[2]->src[0]->type != GGML_TYPE_Q8_0)) return 0;

    // shapes, types, wiring
    if (x->type != GGML_TYPE_F32 || x->ne[1] != HCF_HC || nt < 1 || (nt > HCF_MAX_TOK && !prompt) || !ggml_is_contiguous(x)) return 0;
    if (mul->src[0] != rn || mul->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul->src[1]) != n_embd*HCF_HC || !ggml_is_contiguous(mul->src[1])) return 0;
    if (!ggml_is_contiguous(mul)) return 0;
    const ggml_tensor * wd = dn->src[0], * wu = up->src[0];
    const int64_t D = n_embd*HCF_HC, R = sc ? act->ne[0] : wd->ne[1];   // down rows
    float dscale = 1.0f;
    int64_t n_inj_m = 0;   // merged form: inject rows after the R down rows of wd
    if (sc) {
        const ggml_tensor * av = act->src[0];
        if (sc->src[0] != dn || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sc, 1) != 0.0f) return 0;
        if (hcf_base(av) != sc || av->view_offs != 0 || av->ne[0] != R || av->nb[1] != sc->nb[1] || av->ne[1] != sc->ne[1]) return 0;
        n_inj_m = wd->ne[1] - R;
        if (n_inj_m < 0 || n_inj_m > 64 || dn->ne[0] != wd->ne[1]) return 0;
        dscale = ggml_get_op_params_f32(sc, 0);
    }
    const bool q8 = wd->type == GGML_TYPE_Q8_0;
    static const bool q8_off = getenv("GGML_CUDA_HC_MIX_Q8") && atoi(getenv("GGML_CUDA_HC_MIX_Q8")) == 0; // A/B switch
    if (q8 && (q8_off || R % QK8_0 != 0 || D % QK8_0 != 0)) return 0;
    if ((wd->type != GGML_TYPE_BF16 && !q8) || wd->ne[0] != D || !ggml_is_contiguous(wd) || R % 8 != 0 || n_embd % 8 != 0) return 0;
    if (hcf_base(dn->src[1]) != hcf_base(mul) || dn->src[1]->data != mul->data || dn->ne[1] != nt || !ggml_is_contiguous(dn)) return 0;
    if (ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || (sc == nullptr && act->src[0] != dn) || !ggml_is_contiguous(act)) return 0;
    if (wu->type != wd->type || wu->ne[0] != R || wu->ne[1] != D || !ggml_is_contiguous(wu)) return 0;
    if (up->src[1] != act || !ggml_is_contiguous(up)) return 0;
    if (ggml_get_op_params_i32(pre, 1) == 0) return 0; // gated only
    if (pre->src[0]->data != mul->data || pre->src[1]->data != up->data || !ggml_is_contiguous(pre)) return 0;
    // written: mul (hc_norm), act (lo), pre (hc_mixed). Not written: rn, dn, up, which must have no reader past the run
    if (ctx.read_after(cgraph, idx[5], rn) || ctx.read_after(cgraph, idx[5], dn) || ctx.read_after(cgraph, idx[5], up)) return 0;
    // A reads x and writes lo; B reads x and lo while it writes mul and pre (each B warp reads only the x it normalizes)
    if (hcf_overlap(pre, mul) || hcf_overlap(pre, x) || hcf_overlap(mul, x) || hcf_overlap(act, x) || hcf_overlap(act, mul)) return 0;
    if (sc) {
        // A writes the inject rows into sc while blocks read x; B writes mul and pre: no overlap. Past the run only the
        // inject rows of sc may be read (the down rows are never written)
        if (hcf_overlap(sc, x) || hcf_overlap(sc, mul) || hcf_overlap(sc, act) || hcf_overlap(sc, pre)) return 0;
        // (ggml views keep the root in view_src and the absolute offset in view_offs)
        const size_t lim = (size_t) R*sizeof(float);
        for (int k = idx[5] + 1; k < n; ++k) {
            const ggml_tensor * nk = cgraph->nodes[k];
            for (int q = 0; q < GGML_MAX_SRC; ++q) {
                const ggml_tensor * sq = nk->src[q];
                if (sq == nullptr) continue;
                if (sq == sc) {
                    if (!hcf_is_view(nk) || nk->view_offs < lim) return 0;   // only views into the inject rows
                    continue;
                }
                if (sq->view_src == sc && sq->view_offs < lim) return 0;
            }
        }
    }

    // optional: the inject projection of the same normed input, next in the node order (see build_hc_mix)
    int last = idx[5];
    const ggml_tensor * inj = nullptr;
    static const bool inj_off = getenv("GGML_CUDA_HC_MIX_NOINJ") != nullptr; // A/B switch
    if (!inj_off && sc == nullptr) {
        int j2 = idx[5] + 1;
        while (j2 < n && hcf_is_view(cgraph->nodes[j2])) { ++j2; }
        if (j2 < n) {
            const ggml_tensor * c = cgraph->nodes[j2];
            const ggml_tensor * wi = c->src[0];
            if (c->op == GGML_OP_MUL_MAT && wi->type == wd->type && wi->ne[0] == D && ggml_is_contiguous(wi) &&
                    wi->ne[2] == 1 && wi->ne[3] == 1 && c->src[1]->data == mul->data &&
                    hcf_base(c->src[1]) == hcf_base(mul) && c->type == GGML_TYPE_F32 && c->ne[1] == nt && ggml_is_contiguous(c) &&
                    !hcf_overlap(c, x) && !hcf_overlap(c, mul) && !hcf_overlap(c, act) && !hcf_overlap(c, pre)) {
                inj  = c;
                last = j2;
            }
        }
    }

    // the folded post: its inputs die at the post, so the allocator may hand their memory to what this run writes.
    // x must not overlap them (block 0 writes it while the other blocks read them); lo and inject go to scratch
    // buffers when they would, and B (which runs after every read of A) copies inject into place
    hcf_post pp = {};
    bool lo_scratch  = hcf_overlap(pre, act); // the allocator often places pre over act (dead after up)
    bool inj_scratch = false;
    if (post) {
        const ggml_tensor * bo = post->src[0], * res = post->src[1], * pl = post->src[2];
        const ggml_tensor * add = post->src[4], * gate = post->src[5];
        auto al16 = [](const ggml_tensor * t, int64_t s) { return ((uintptr_t) t->data % 16) == 0 && s % 4 == 0; };
        if (post->src[3] != nullptr || x->data != post->data || !ggml_is_contiguous(post) || ggml_nelements(post) != ggml_nelements(x) ||
                bo->type != GGML_TYPE_F32 || bo->ne[0] != n_embd || bo->ne[1] != nt || bo->nb[0] != sizeof(float) ||
                res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || ggml_nelements(res) != D*nt ||
                pl->type != GGML_TYPE_F32 || (add && (add->type != GGML_TYPE_F32 || add->nb[0] != sizeof(float) || gate == nullptr)) ||
                !al16(bo, bo->nb[1]/sizeof(float)) || !al16(res, D) || (add && !al16(add, add->nb[1]/sizeof(float)))) {
            return 0;
        }
        const ggml_tensor * ins[5] = { bo, res, pl, add, gate };
        for (const ggml_tensor * t : ins) {
            if (t == nullptr) {
                continue;
            }
            if (hcf_overlap(post, t)) {
                return 0;
            }
            lo_scratch  = lo_scratch  || hcf_overlap(act, t);
            inj_scratch = inj_scratch || (inj && hcf_overlap(inj, t));
        }
        pp.bo = (const float *) bo->data; pp.res = (const float *) res->data; pp.pl = (const float *) pl->data;
        pp.add = add ? (const float *) add->data : nullptr; pp.gate = add ? (const float *) gate->data : nullptr;
        pp.sbo_t = bo->nb[1]/sizeof(float); pp.sres_t = D; // res is contiguous
        pp.sp0 = pl->nb[0]/sizeof(float); pp.sp1 = pl->nb[1]/sizeof(float);
        pp.sadd_t = add ? add->nb[1]/sizeof(float) : 0; pp.sg1 = add ? gate->nb[1]/sizeof(float) : 0;
        pp.sig = ggml_get_op_params_i32(post, 0); pp.p_in = ggml_get_op_params_f32(post, 1); pp.p_out = ggml_get_op_params_f32(post, 2);
    }
    if (prompt) {
        // the rows of the normed input and of lo are not written; every kernel of the run ends before the next one starts, and the post's inputs
        // are read by the first one only
        if (n_embd % 512 != 0 || n_embd > 4096 || R % 32 != 0 || R + n_inj_m > 512 || n_inj_m % 4 != 0 || n_inj_m == 0 || wu->ne[2] != 1 || wd->ne[2] != 1 ||
                ctx.read_after(cgraph, idx[5], mul) || ctx.read_after(cgraph, idx[5], act)) {
            return 0;
        }
        hcp_args a = {};
        a.post = { pp.bo, pp.res, pp.pl, pp.add, pp.gate, pp.sbo_t, pp.sres_t, pp.sp0, pp.sp1, pp.sadd_t, pp.sg1, pp.sig, pp.p_in, pp.p_out };
        if (post && pp.sig == 2) return 0;
        a.x = (float *) x->data; a.w_norm = (const float *) mul->src[1]->data; a.wd = wd; a.wu = wu;
        a.dn = (float *) dn->data; a.sc = (float *) sc->data; a.mixed = (float *) pre->data;
        a.n_embd = (int) n_embd; a.nt = (int) nt; a.R = (int) R; a.n_inj = (int) n_inj_m;
        a.sx_t = x->nb[2]/sizeof(float); a.s_sc = sc->nb[1]/sizeof(float); a.smx_t = pre->nb[1]/sizeof(float);
        a.eps = ggml_get_op_params_f32(rn, 0); a.dscale = dscale; a.scale = ggml_get_op_params_f32(pre, 0);
        ggml_cuda_hc_prompt(ctx, a);
        return last - i;
    }
    // lo in scratch: act is then never written, so nothing past the run may read it
    if (lo_scratch && ctx.read_after(cgraph, idx[5], act)) {
        return 0;
    }

    const int64_t n_inj = inj ? inj->ne[0] : n_inj_m;
    ggml_cuda_pool_alloc<float> rs_tmp(ctx.pool(), nt*HCF_HC);
    ggml_cuda_pool_alloc<float> lo_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float> inj_tmp(ctx.pool());
    float * lo_d  = lo_scratch  ? lo_tmp.alloc(R*nt) : (float *) act->data;
    float * inj_d = inj ? (inj_scratch ? inj_tmp.alloc(n_inj*nt) : (float *) inj->data) : (sc && n_inj_m > 0 ? (float *) sc->data + R : nullptr);

    const float eps   = ggml_get_op_params_f32(rn, 0);
    const float scale = ggml_get_op_params_f32(pre, 0);
    cudaStream_t st = ctx.stream();
    const int64_t sx_t = x->nb[2]/sizeof(float), sxn_t = D; // mul is contiguous [n_embd, hc, nt]
    const int64_t slo_t = R, smx_t = pre->nb[1]/sizeof(float);
    const int64_t sinj_t = inj ? (inj_scratch ? n_inj : (int64_t) (inj->nb[1]/sizeof(float))) : (sc ? (int64_t) (sc->nb[1]/sizeof(float)) : 0);
    // rows per block: GGML_CUDA_HC_MIX_RPB1 (one token, default 2) and GGML_CUDA_HC_MIX_RPBN (more, default 4; HIP 2)
    static const int rpb1 = getenv("GGML_CUDA_HC_MIX_RPB1") ? atoi(getenv("GGML_CUDA_HC_MIX_RPB1")) : 2;
    // HIP default 2 (llama-moe, 7900 XTX kernel A at 4 tokens: 12.4 us vs 13.4 at 4 rows); CUDA keeps 4
#if defined(GGML_USE_HIP)
    static const int rpbn = getenv("GGML_CUDA_HC_MIX_RPBN") ? atoi(getenv("GGML_CUDA_HC_MIX_RPBN")) : 2;
#else
    static const int rpbn = getenv("GGML_CUDA_HC_MIX_RPBN") ? atoi(getenv("GGML_CUDA_HC_MIX_RPBN")) : 4;
#endif
    const int rpb = nt == 1 ? rpb1 : rpbn;
    const int n_rows_a = (int) (R + n_inj);
    const dim3 ga((n_rows_a + rpb - 1)/rpb), gb((n_embd + HCF_B_E - 1)/HCF_B_E);
    const int64_t rsb_h = q8 ? (int64_t) (D/QK8_0)*sizeof(block_q8_0) : (int64_t) D*2;
    const void * wi_d = inj ? inj->src[0]->data : (sc && n_inj_m > 0 ? (const void *) ((const char *) wd->data + R*rsb_h) : nullptr);
    // scratch inject is packed [n_inj, nt]; the copy needs the destination packed the same way
    if (inj_scratch && sinj_t != (int64_t) (inj->nb[1]/sizeof(float))) {
        return 0;
    }
    const size_t shb = R*nt*sizeof(float);
    ggml_cuda_side_warm(ctx, cgraph, i, false);
#define HCF_LAUNCH_A(NT, RPB, Q) \
    ggml_cuda_kernel_launch_own(hc_mix_a<NT, RPB, Q>, ggml_cuda_kernel_launch_params(ga, dim3(HCF_A_THREADS), (size_t) 0, st), pp, (float *) x->data, (const float *) mul->src[1]->data, \
        wd->data, wi_d, rs_tmp.get(), lo_d, inj_d, (int) n_embd, (int) R, n_rows_a, eps, sx_t, slo_t, sinj_t, dscale)
#define HCF_LAUNCH_Q(NT, Q) \
    switch (rpb) { \
        case 4:  HCF_LAUNCH_A(NT, 4, Q); break; \
        case 8:  HCF_LAUNCH_A(NT, 8, Q); break; \
        default: HCF_LAUNCH_A(NT, 2, Q); break; \
    } \
    ggml_cuda_kernel_launch_own(hc_mix_b<NT, Q>, ggml_cuda_kernel_launch_params(gb, dim3(HCF_B_E*32), shb, st), (const float *) x->data, (const float *) mul->src[1]->data, rs_tmp.get(), \
        (const float *) lo_d, wu->data, (float *) mul->data, (float *) pre->data, \
        inj_scratch ? inj_d : nullptr, inj ? (float *) inj->data : nullptr, inj ? (int) (n_inj*nt) : 0, \
        (int) n_embd, (int) R, scale, sx_t, sxn_t, slo_t, smx_t)
#define HCF_LAUNCH(NT) if (q8) { HCF_LAUNCH_Q(NT, true); } else { HCF_LAUNCH_Q(NT, false); }
    switch (nt) {
        case 1: HCF_LAUNCH(1); break;
        case 2: HCF_LAUNCH(2); break;
        case 3: HCF_LAUNCH(3); break;
        case 4: HCF_LAUNCH(4); break;
        case 5: HCF_LAUNCH(5); break;
        case 6: HCF_LAUNCH(6); break;
        case 7: HCF_LAUNCH(7); break;
        case 8: HCF_LAUNCH(8); break;
    }
#undef HCF_LAUNCH
#undef HCF_LAUNCH_Q
#undef HCF_LAUNCH_A
    CUDA_CHECK(cudaGetLastError());
    return last - i; // nodes to skip
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_GDN_CONV_FUSE (default on; =0 off) (qwen4exp decode, one sequence, one token): the GDN layer's run
//   CONCAT(conv state [d_conv-1, C], x^T) -> CPY(tail -> each rollback slot of the conv cache) -> SSM_CONV -> SILU
//   -> RMS_NORM(q heads) -> SCALE -> RMS_NORM(k heads) -> SCALE
// as one kernel, one block per head of HD channels: the convolution over the old columns and the new one (the same
// products and order as ssm_conv_f32), the cache tails, the SiLU output (the GDN op reads v from it), and for the q and
// k heads the L2 norm (rms_norm with eps/n, then the scale; the sum of squares in another order: rounding, not bits).
// Nodes in between that are views or empty (the zero-row state copies) are allowed; anything else stops the match.
static constexpr int GCF_DCONV = 4;
static constexpr int GCF_MAX_TAILS = 8;
struct gcf_tails { float * dst[GCF_MAX_TAILS]; int off[GCF_MAX_TAILS]; int n; };

template <int HD>
static __global__ void __launch_bounds__(HD) gdn_conv_fused(const float * __restrict__ state, const float * __restrict__ xin,
        const float * __restrict__ w, float * __restrict__ y, float * __restrict__ qo, float * __restrict__ ko,
        const gcf_tails tails, const int q_heads, const int k_heads, const float eps_q, const float eps_k,
        const float sq, const float bq, const float sk, const float bk) {
    const int head = blockIdx.x, tid = threadIdx.x, c = head*HD + tid;
    float in[GCF_DCONV];
#pragma unroll
    for (int j = 0; j < GCF_DCONV - 1; ++j) { in[j] = state[c*(GCF_DCONV - 1) + j]; }
    in[GCF_DCONV - 1] = xin[c];
    for (int t = 0; t < tails.n; ++t) {   // each slot keeps d_conv-1 columns starting at column off
#pragma unroll
        for (int j = 0; j < GCF_DCONV - 1; ++j) { tails.dst[t][c*(GCF_DCONV - 1) + j] = in[tails.off[t] + j]; }
    }
    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < GCF_DCONV; ++j) { sumf += in[j]*w[c*GCF_DCONV + j]; }
    const float v = ggml_cuda_op_silu_single(sumf);
    y[c] = v;
    const bool is_q = head < q_heads, is_k = !is_q && head < q_heads + k_heads;
    if (!is_q && !is_k) {
        return;
    }
    // sum of squares over the head: warp sums, then the block
    float ss = v*v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss += ggml_cuda_shfl_xor(ss, o, 32); }
    __shared__ float s_w[HD/32];
    if (tid % 32 == 0) { s_w[tid/32] = ss; }
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < HD/32; ++i) { tot += s_w[i]; }
    const float eps = is_q ? eps_q : eps_k;
    const float scale = rsqrtf(tot / (float) HD + eps);
    const float r = scale*v;
    if (is_q) {
        qo[c] = r*sq + bq;
    } else {
        ko[c - q_heads*HD] = r*sk + bk;
    }
}

// stages the state and the token row into scratch when the run's outputs share their memory (the allocator reuses the
// dead state rows for the SiLU output): the fused kernel's blocks would otherwise read rows another block already wrote
static __global__ void gcf_stage(const float * __restrict__ st, const float * __restrict__ x, float * __restrict__ dst, const int n_st, const int n_x) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n_st + n_x; i += gridDim.x*blockDim.x) {
        dst[i] = i < n_st ? st[i] : x[i - n_st];
    }
}

static bool gcf_skippable(const ggml_tensor * t) {
    return hcf_is_view(t) || ggml_is_empty(t) || t->op == GGML_OP_NONE;
}

// GGML_CUDA_GDN_CONV_DEBUG=1: say once which check refused a concat that starts a candidate run
#define GCF_FAIL() do { static bool told = false; static const bool dbg = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr; \
    if (dbg && !told) { told = true; fprintf(stderr, "ggml_cuda_gdn_conv_fuse: no match at hc-fused.cu:%d (node %d %s)\n", __LINE__, i, cat->name); } \
    return 0; } while (0)
int ggml_cuda_gdn_conv_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    // on by default since 2026-11-30 (+0.8%, KL within run-to-run noise); GGML_CUDA_GDN_CONV_FUSE=0 turns it off
    static const bool enabled = getenv("GGML_CUDA_GDN_CONV_FUSE") == nullptr || atoi(getenv("GGML_CUDA_GDN_CONV_FUSE")) != 0;
    const ggml_tensor * cat = cgraph->nodes[i];
    if (!enabled || cat->op != GGML_OP_CONCAT) {
        return 0;
    }
    const int n = cgraph->n_nodes;
    const ggml_tensor * st = cat->src[0], * xt = cat->src[1];
    // [d_conv, C, 1] from [d_conv-1, C, 1] and the transposed [C] token row
    if (cat->type != GGML_TYPE_F32 || cat->ne[0] != GCF_DCONV || cat->ne[2] != 1 || cat->ne[3] != 1 || ggml_get_op_params_i32(cat, 0) != 0) GCF_FAIL();
    if (st->type != GGML_TYPE_F32 || st->ne[0] != GCF_DCONV - 1 || st->ne[1] != cat->ne[1] || !ggml_is_contiguous(st)) GCF_FAIL();
    if (xt->type != GGML_TYPE_F32 || xt->ne[0] != 1 || xt->ne[1] != cat->ne[1] || xt->nb[1] != sizeof(float)) GCF_FAIL();
    const int64_t C = cat->ne[1];
    constexpr int HD = 128;
    if (C % HD != 0) GCF_FAIL();

    gcf_tails tails = {};
    const ggml_tensor * conv = nullptr, * silu = nullptr, * rn[2] = {}, * sc[2] = {};
    int j = i + 1, stage = 0, last = -1;
    for (; j < n && last < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (stage == 0 && t->op == GGML_OP_CPY && hcf_base(t->src[0]) == cat) {
            // a tail: [d_conv-1, C] view of cat (row stride as cat) into a contiguous [d_conv-1, C] slot
            const ggml_tensor * s = t->src[0], * d = t->src[1];
            if (tails.n == GCF_MAX_TAILS || s->ne[0] != GCF_DCONV - 1 || s->ne[1] != C || s->nb[1] != cat->nb[1] ||
                    d->type != GGML_TYPE_F32 || d->ne[0]*d->ne[1]*d->ne[2] != (GCF_DCONV - 1)*C || !ggml_is_contiguous(d) ||
                    (const char *) s->data < (const char *) cat->data || ((const char *) s->data - (const char *) cat->data) % sizeof(float) != 0) {
                GCF_FAIL();
            }
            const int off = (int) (((const char *) s->data - (const char *) cat->data)/sizeof(float));
            if (off < 0 || off > 1) GCF_FAIL();
            tails.dst[tails.n] = (float *) d->data; tails.off[tails.n] = off; tails.n++;
            continue;
        }
        if (gcf_skippable(t)) continue;
        if (stage == 0 && t->op == GGML_OP_SSM_CONV && t->src[0] == cat) {
            const ggml_tensor * cw = t->src[1];
            if (cw->type != GGML_TYPE_F32 || cw->ne[0] != GCF_DCONV || cw->ne[1] != C || !ggml_is_contiguous(cw) ||
                    t->ne[0] != C || t->ne[1] != 1 || t->ne[2] != 1) GCF_FAIL();
            conv = t; stage = 1; continue;
        }
        if (stage == 1 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == conv && ggml_is_contiguous(t)) {
            silu = t; stage = 2; continue;
        }
        if ((stage == 2 || stage == 4) && t->op == GGML_OP_RMS_NORM && hcf_base(t->src[0]) == silu && t->src[0]->ne[0] == HD &&
                t->src[0]->nb[1] == HD*sizeof(float) && t->src[0]->ne[2] == 1 && ggml_is_contiguous(t)) {
            rn[stage/2 - 1] = t; stage++; continue;
        }
        if ((stage == 3 || stage == 5) && t->op == GGML_OP_SCALE && t->src[0] == rn[stage/2 - 1] && ggml_is_contiguous(t)) {
            sc[stage/2 - 1] = t; stage++;
            if (stage == 6) last = j;
            continue;
        }
        GCF_FAIL();   // another node inside the run
    }
    if (last < 0 || tails.n == 0) GCF_FAIL();
    // q heads at the start of the SiLU output, k heads right after them
    const ggml_tensor * qv = rn[0]->src[0], * kv = rn[1]->src[0];
    const size_t qoff = (const char *) qv->data - (const char *) silu->data, koff = (const char *) kv->data - (const char *) silu->data;
    const int q_heads = (int) qv->ne[1], k_heads = (int) kv->ne[1];
    if (qoff != 0 || koff != (size_t) q_heads*HD*sizeof(float) || (int64_t) (q_heads + k_heads)*HD > C) GCF_FAIL();
    // written: the tails, silu, the two scales; not written: cat, conv, the two norms (no reader past the run)
    if (ctx.read_after(cgraph, last, cat) || ctx.read_after(cgraph, last, conv) || ctx.read_after(cgraph, last, rn[0]) ||
            ctx.read_after(cgraph, last, rn[1])) GCF_FAIL();
    const bool stage_in = hcf_overlap(silu, st) || hcf_overlap(silu, xt) || hcf_overlap(sc[0], st) || hcf_overlap(sc[1], st) ||
            hcf_overlap(sc[0], xt) || hcf_overlap(sc[1], xt);
    for (int t = 0; t < tails.n; ++t) {
        // a tail slot may be the state's own row (read before the write in the same thread: fine), never x or the outputs
        const char * d = (const char *) tails.dst[t];
        const size_t db = (GCF_DCONV - 1)*C*sizeof(float);
        auto ov = [&](const ggml_tensor * o) { const char * a = (const char *) o->data; return d < a + ggml_nbytes(o) && a < d + db; };
        if (ov(xt) || ov(silu) || ov(sc[0]) || ov(sc[1])) GCF_FAIL();
    }
    const float eq = ggml_get_op_params_f32(rn[0], 0), ek = ggml_get_op_params_f32(rn[1], 0);
    const float sq = ggml_get_op_params_f32(sc[0], 0), bq = ggml_get_op_params_f32(sc[0], 1);
    const float sk = ggml_get_op_params_f32(sc[1], 0), bk = ggml_get_op_params_f32(sc[1], 1);
    const float * st_d = (const float *) st->data, * x_d = (const float *) xt->data;
    ggml_cuda_pool_alloc<float> stage_buf(ctx.pool());
    if (stage_in) {
        float * b = stage_buf.alloc((GCF_DCONV - 1)*C + C);
        gcf_stage<<<(int) std::min<int64_t>((GCF_DCONV*C + 255)/256, 256), 256, 0, ctx.stream()>>>(st_d, x_d, b, (int) ((GCF_DCONV - 1)*C), (int) C);
        st_d = b; x_d = b + (GCF_DCONV - 1)*C;
    }
    ggml_cuda_side_warm(ctx, cgraph, i, true);
    gdn_conv_fused<HD><<<(int) (C/HD), HD, 0, ctx.stream()>>>(st_d, x_d,
        (const float *) conv->src[1]->data, (float *) silu->data, (float *) sc[0]->data, (float *) sc[1]->data, tails,
        q_heads, k_heads, eq, ek, sq, bq, sk, bk);
    CUDA_CHECK(cudaGetLastError());
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "ggml_cuda_gdn_conv_fuse: fused %d nodes (%d tails, %d q + %d k heads%s)\n", last - i + 1, tails.n, q_heads, k_heads, stage_in ? ", inputs staged" : ""); }
    return last - i;
}


// ---- multi-token form of the conv fusion (rebased replay graph, 2026-12-12) ----
// CONT(TRANSPOSE(cat)) -> SSM_CONV(+SiLU) -> q/k RMS_NORM + SCALE, cat = [C, d_conv-1+n] token-major (history columns then the
// n new tokens; built and stored into the state earlier in the graph). One block per (head, token); the conv sum, SiLU and
// norm arithmetic as ssm_conv_f32 and gdn_conv_fused above. GGML_CUDA_GDN_CONV2_FUSE=0 turns it off.
template <int HD>
static __global__ void __launch_bounds__(HD) gdn_conv_cat_fused(const float * cat, const int cs, const int cc,
        const float * w, const int ws, float * y, const int ys,
        float * qo, const int qs, float * ko, const int ks,
        const int q_heads, const int k_heads, const float eps_q, const float eps_k,
        const float sq, const float bq, const float sk, const float bk) {
    const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, c = head*HD + tid;
    float x[GCF_DCONV], wr[GCF_DCONV];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int j = 0; j < GCF_DCONV; ++j) { wr[j] = w[c*ws + j]; x[j] = cat[(t + j)*cs + c*cc]; }
    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < GCF_DCONV; ++j) { sumf += x[j]*wr[j]; }
    sumf += 0.0f;
    const float v = ggml_cuda_op_silu_single(sumf);
    y[t*ys + c] = v;
    const bool is_q = head < q_heads, is_k = !is_q && head < q_heads + k_heads;
    if (!is_q && !is_k) {
        return;
    }
    float ss = v*v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss += ggml_cuda_shfl_xor(ss, o, 32); }
    __shared__ float s_w[HD/32];
    if (tid % 32 == 0) { s_w[tid/32] = ss; }
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < HD/32; ++i) { tot += s_w[i]; }
    const float eps = is_q ? eps_q : eps_k;
    const float scale = rsqrtf(tot / (float) HD + eps);
    const float r = scale*v;
    if (is_q) {
        qo[t*qs + c] = r*sq + bq;
    } else {
        ko[t*ks + c - q_heads*HD] = r*sk + bk;
    }
}

#define GC2_FAIL() do { static bool told = false; static const bool dbg = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr; \
    if (dbg && !told) { told = true; fprintf(stderr, "ggml_cuda_gdn_conv2_fuse: no match at hc-fused.cu:%d (node %d %s)\n", __LINE__, i, cont->name); } \
    return 0; } while (0)
int ggml_cuda_gdn_conv2_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_GDN_CONV2_FUSE") == nullptr || atoi(getenv("GGML_CUDA_GDN_CONV2_FUSE")) != 0;
    // two forms: (a) the replay graph's CONT(TRANSPOSE(cat)) with cat = [C, T] token-major (hook at the CONT; the copy is
    // skipped), (b) SSM_CONV straight on a channel-major [T, C] input (hook at the SSM_CONV; perplexity / non-replay graphs)
    const ggml_tensor * cont = cgraph->nodes[i];
    const bool form_a = cont->op == GGML_OP_CONT && cont->src[0] != nullptr && cont->src[0]->op == GGML_OP_TRANSPOSE;
    if (!enabled || (!form_a && cont->op != GGML_OP_SSM_CONV)) {
        return 0;
    }
    const ggml_tensor * cat = nullptr, * conv = nullptr;
    int64_t C, T; int cs, cc;
    if (form_a) {
        const ggml_tensor * tr = cont->src[0];
        cat = tr->src[0];
        if (cat == nullptr || hcf_base(tr) != hcf_base(cat) || tr->data != cat->data) GC2_FAIL();
        if (cat->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 || cat->nb[0] != sizeof(float) || cat->ne[2] != 1 || cat->ne[3] != 1) GC2_FAIL();
        C = cat->ne[0]; T = cat->ne[1]; cs = (int) (cat->nb[1]/sizeof(float)); cc = 1;
        if (cont->ne[0] != T || cont->ne[1] != C) GC2_FAIL();
    } else {
        cat = cont->src[0];
        if (cat->type != GGML_TYPE_F32 || cat->nb[0] != sizeof(float) || cat->ne[2] != 1 || cat->ne[3] != 1) GC2_FAIL();
        T = cat->ne[0]; C = cat->ne[1]; cs = 1; cc = (int) (cat->nb[1]/sizeof(float));
    }
    const int64_t nt = T - (GCF_DCONV - 1);
    constexpr int HD = 128;
    // GGML_CUDA_GDN_CONV2_MAX=N (test switch, default 16): largest token count; a prompt ubatch otherwise transposes its columns
    // for ssm_conv, which transposes them back (16k prompt: ~90 ms). One block per head and token: the grid's y limit is 65535
    static const int64_t nt_max = getenv("GGML_CUDA_GDN_CONV2_MAX") ? std::min<int64_t>(65535, atoll(getenv("GGML_CUDA_GDN_CONV2_MAX"))) : 16;
    if (C % HD != 0 || nt < 1 || nt > nt_max) GC2_FAIL();
    const int n = cgraph->n_nodes;
    const ggml_tensor * silu = nullptr, * rn[2] = {}, * sc[2] = {};
    int stage = 0, last = -1;
    if (!form_a) {
        const ggml_tensor * cw = cont->src[1];
        if (cont->src[2] != nullptr || cw->type != GGML_TYPE_F32 || cw->ne[0] != GCF_DCONV || cw->ne[1] != C || cw->nb[0] != sizeof(float) ||
                cont->ne[0] != C || cont->ne[1] != nt || cont->ne[2] != 1 || cont->nb[0] != sizeof(float)) GC2_FAIL();
        conv = cont; stage = 1;
    }
    for (int j = i + 1; j < n && last < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (gcf_skippable(t)) continue;
        if (stage == 0 && t->op == GGML_OP_SSM_CONV && t->src[0] == cont && t->src[2] == nullptr) {
            const ggml_tensor * cw = t->src[1];
            if (cw->type != GGML_TYPE_F32 || cw->ne[0] != GCF_DCONV || cw->ne[1] != C || cw->nb[0] != sizeof(float) ||
                    t->ne[0] != C || t->ne[1] != nt || t->ne[2] != 1 || t->nb[0] != sizeof(float)) GC2_FAIL();
            conv = t; stage = 1; continue;
        }
        if (stage == 1 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == conv && ggml_is_contiguous(t)) {
            silu = t; stage = 2; continue;
        }
        if ((stage == 2 || stage == 4) && t->op == GGML_OP_RMS_NORM && hcf_base(t->src[0]) == silu && t->src[0]->ne[0] == HD &&
                t->src[0]->nb[1] == HD*sizeof(float) && t->src[0]->ne[2] == nt && t->src[0]->nb[2] == silu->nb[1] &&
                t->src[0]->ne[3] == 1 && ggml_is_contiguous(t)) {
            rn[stage/2 - 1] = t; stage++; continue;
        }
        if ((stage == 3 || stage == 5) && t->op == GGML_OP_SCALE && t->src[0] == rn[stage/2 - 1] && ggml_is_contiguous(t)) {
            sc[stage/2 - 1] = t; stage++;
            if (stage == 6) last = j;
            continue;
        }
        {
            static int told = 0; static const bool dbg = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr;
            if (dbg && told < 4) { told++; fprintf(stderr, "ggml_cuda_gdn_conv2_fuse: stage %d of node %d %s: node %d %s %s src0 %s\n", stage, i,
                cont->name, j, ggml_op_desc(t), t->name, t->src[0] ? t->src[0]->name : "-"); }
        }
        return 0;
    }
    if (last < 0) GC2_FAIL();
    const ggml_tensor * qv = rn[0]->src[0], * kv = rn[1]->src[0];
    const size_t qoff = (const char *) qv->data - (const char *) silu->data, koff = (const char *) kv->data - (const char *) silu->data;
    const int q_heads = (int) qv->ne[1], k_heads = (int) kv->ne[1];
    if (qoff != 0 || koff != (size_t) q_heads*HD*sizeof(float) || (int64_t) (q_heads + k_heads)*HD > C) GC2_FAIL();
    // not written: cont, conv (if SiLU is not in place), the two norms (if the scales are not in place)
    if ((form_a && ctx.read_after(cgraph, last, cont)) || (conv->data != silu->data && ctx.read_after(cgraph, last, conv)) ||
            (rn[0]->data != sc[0]->data && ctx.read_after(cgraph, last, rn[0])) ||
            (rn[1]->data != sc[1]->data && ctx.read_after(cgraph, last, rn[1]))) GC2_FAIL();
    // the outputs must not overlap the inputs (cat is dead after the CONT and may be reused) nor each other
    // (when an output reuses cat's memory, cat is staged into scratch first: blocks would otherwise read columns
    // another block already overwrote)
    const ggml_tensor * outs[3] = { silu, sc[0], sc[1] };
    bool stage_in = false;
    for (int a = 0; a < 3; ++a) {
        stage_in = stage_in || hcf_overlap(outs[a], cat);
        if (hcf_overlap(outs[a], conv->src[1])) GC2_FAIL();
        for (int b = a + 1; b < 3; ++b) { if (hcf_overlap(outs[a], outs[b])) GC2_FAIL(); }
    }
    const float * cat_d = (const float *) cat->data;
    ggml_cuda_pool_alloc<float> stage_buf(ctx.pool());
    if (stage_in) {
        if (!ggml_is_contiguous(cat)) GC2_FAIL();
        const int ne = (int) ggml_nelements(cat);
        float * b = stage_buf.alloc(ne);
        CUDA_CHECK(cudaMemcpyAsync(b, cat->data, ne*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        cat_d = b;
    }
    const float eq = ggml_get_op_params_f32(rn[0], 0), ek = ggml_get_op_params_f32(rn[1], 0);
    const float sq = ggml_get_op_params_f32(sc[0], 0), bq = ggml_get_op_params_f32(sc[0], 1);
    const float sk = ggml_get_op_params_f32(sc[1], 0), bk = ggml_get_op_params_f32(sc[1], 1);
    const dim3 grid((unsigned) (C/HD), (unsigned) nt);
    ggml_cuda_kernel_launch_own(gdn_conv_cat_fused<HD>, ggml_cuda_kernel_launch_params(grid, dim3(HD), (size_t) 0, ctx.stream()), cat_d, cs, cc,
        (const float *) conv->src[1]->data, (int) (conv->src[1]->nb[1]/sizeof(float)), (float *) silu->data, (int) (silu->nb[1]/sizeof(float)),
        (float *) sc[0]->data, (int) (sc[0]->nb[2]/sizeof(float)), (float *) sc[1]->data, (int) (sc[1]->nb[2]/sizeof(float)),
        q_heads, k_heads, eq, ek, sq, bq, sk, bk);
    CUDA_CHECK(cudaGetLastError());
    static int said = 0; static const bool dbg2 = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr;
    if (said == 0 || (dbg2 && said < 6)) { said++; fprintf(stderr, "ggml_cuda_gdn_conv2_fuse: fused %d nodes (staged %d, form %c, %d q + %d k heads, %lld tokens)\n", last - i + 1, (int) stage_in, form_a ? 'a' : 'b', q_heads, k_heads, (long long) nt); }
    return last - i;
}


// ---- GDN middle (2026-12-25): what runs between the input matmul and the GDN op of the replay graph, in one kernel ----
//   GET_ROWS(conv history, window columns) [before the input matmul] ... CONCAT(window, x) -> CPY(columns -> history)
//   -> up to 3 GET_ROWS (one-row copies of the pending k, v, gate/beta) -> CONT(TRANSPOSE) -> SSM_CONV -> SILU -> q/k RMS_NORM + SCALE
// One block per 128-channel head: a thread reads all columns of its channel before it writes any (the window and the stored
// columns are in the same cache row), then runs the arithmetic of gdn_conv_cat_fused for each token. Further blocks copy the
// pending rows. GGML_CUDA_GDN_MID_FUSE=0: off. ggml_cuda_gdn_conv2_fuse stays for longer batches and other forms.
static constexpr int GMF_MAX_TOK = 8;
static constexpr int GMF_MAX_CP  = 3;
struct gmf_args {
    const float * hist; int64_t hs; const int32_t * ids; int64_t is;  // [C, n] columns at stride hs, window column ids at stride is
    const float * x;    int64_t xs;                                   // [C, nt]
    float * store;      int64_t ss; int off, n_store;                 // columns off .. off + n_store - 1 of [window | x]
    const float * w;    int64_t ws;
    float * y;  int64_t ys;
    float * qo; int64_t qs;
    float * ko; int64_t ks;
    int q_heads, k_heads, n_blocks;
    float eps_q, eps_k, sq, bq, sk, bk;
    int n_cp;
    const float4 * cs[GMF_MAX_CP]; const int32_t * ci[GMF_MAX_CP]; int64_t cr[GMF_MAX_CP]; // source, its row id, row stride (float4)
    float4 * cd[GMF_MAX_CP]; int cn[GMF_MAX_CP];                                           // destination, float4 per row
};

template <int HD, int NT>
static __global__ void __launch_bounds__(HD) gdn_mid_fused(const gmf_args a) {
    const int tid = threadIdx.x;
    ggml_cuda_pdl_sync();
    if ((int) blockIdx.x >= a.n_blocks) {
        int i = ((int) blockIdx.x - a.n_blocks)*HD + tid;
        for (int k = 0; k < a.n_cp; ++k) {
            if (i < a.cn[k]) {
                a.cd[k][i] = a.cs[k][(int64_t) a.ci[k][0]*a.cr[k] + i];
                return;
            }
            i -= a.cn[k];
        }
        return;
    }
    const int head = blockIdx.x, c = head*HD + tid;
    float x[GCF_DCONV - 1 + NT], wr[GCF_DCONV], v[NT];
#pragma unroll
    for (int j = 0; j < GCF_DCONV; ++j) { wr[j] = a.w[c*a.ws + j]; }
#pragma unroll
    for (int j = 0; j < GCF_DCONV - 1; ++j) { x[j] = a.hist[a.ids[j*a.is]*a.hs + c]; }
#pragma unroll
    for (int t = 0; t < NT; ++t) { x[GCF_DCONV - 1 + t] = a.x[t*a.xs + c]; }
#pragma unroll
    for (int j = 0; j < GCF_DCONV - 1 + NT; ++j) {
        if (j >= a.off && j < a.off + a.n_store) { a.store[(j - a.off)*a.ss + c] = x[j]; }
    }
    const bool is_q = head < a.q_heads, is_k = !is_q && head < a.q_heads + a.k_heads;
    __shared__ float s_w[NT][HD/32];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < GCF_DCONV; ++j) { sumf += x[t + j]*wr[j]; }
        sumf += 0.0f;
        v[t] = ggml_cuda_op_silu_single(sumf);
        a.y[t*a.ys + c] = v[t];
        if (is_q || is_k) {
            float ss = v[t]*v[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { ss += ggml_cuda_shfl_xor(ss, o, 32); }
            if (tid % 32 == 0) { s_w[t][tid/32] = ss; }
        }
    }
    if (!is_q && !is_k) {
        return;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < HD/32; ++i) { tot += s_w[t][i]; }
        const float scale = rsqrtf(tot / (float) HD + (is_q ? a.eps_q : a.eps_k));
        const float r = scale*v[t];
        if (is_q) {
            a.qo[t*a.qs + c] = r*a.sq + a.bq;
        } else {
            a.ko[t*a.ks + c - a.q_heads*HD] = r*a.sk + a.bk;
        }
    }
}

#define GMF_FAIL() do { static bool told = false; static const bool dbg = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr; \
    if (dbg && !told) { told = true; fprintf(stderr, "ggml_cuda_gdn_mid_fuse: no match at hc-fused.cu:%d (node %d %s)\n", __LINE__, i, cat->name); } \
    return 0; } while (0)
// i: the CONCAT. Fills a and nt, returns the last node of the run (0: no match)
static int gmf_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, gmf_args & a, int & nt_out) {
    constexpr int HD = 128;
    const ggml_tensor * cat = cgraph->nodes[i];
    const ggml_tensor * gr = cat->src[0], * x = cat->src[1];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 1 || gr->op != GGML_OP_GET_ROWS || cat->type != GGML_TYPE_F32 ||
            cat->ne[2] != 1 || cat->ne[3] != 1 || cat->ne[0] % HD != 0) return 0;
    const int64_t C = cat->ne[0], nt = x->ne[1];
    const ggml_tensor * hist = gr->src[0], * ids = gr->src[1];
    if (gr->ne[1] != GCF_DCONV - 1 || nt < 1 || nt > GMF_MAX_TOK) return 0;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != C || hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) ||
            hist->ne[0] != C || hist->ne[2] != 1 || ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || hist->nb[1] % (C*sizeof(float)) != 0) GMF_FAIL();
    const ggml_tensor * cpy = nullptr, * cont = nullptr, * conv = nullptr, * silu = nullptr, * rn[2] = {}, * sc[2] = {}, * cp[GMF_MAX_CP] = {};
    int n_cp = 0, stage = 0, last = -1;
    const int n = cgraph->n_nodes;
    for (int j = i + 1; j < n && last < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (gcf_skippable(t)) continue;
        if (stage == 0 && t->op == GGML_OP_CPY && cpy == nullptr && hcf_base(t->src[0]) == cat) { cpy = t; continue; }
        if (stage == 0 && t->op == GGML_OP_GET_ROWS && n_cp < GMF_MAX_CP) {
            const ggml_tensor * r = t->src[0];
            if (r->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1 ||
                    t->ne[0] % 4 != 0 || (uintptr_t) r->data % 16 != 0 || (uintptr_t) t->data % 16 != 0 || t->src[1]->type != GGML_TYPE_I32) GMF_FAIL();
            cp[n_cp++] = t; continue;
        }
        if (stage == 0 && t->op == GGML_OP_CONT && t->src[0]->op == GGML_OP_TRANSPOSE && t->src[0]->src[0] == cat && cpy) { cont = t; stage = 1; continue; }
        if (stage == 1 && t->op == GGML_OP_SSM_CONV && t->src[0] == cont && t->src[2] == nullptr) {
            const ggml_tensor * cw = t->src[1];
            if (cw->type != GGML_TYPE_F32 || cw->ne[0] != GCF_DCONV || cw->ne[1] != C || cw->nb[0] != sizeof(float) ||
                    t->ne[0] != C || t->ne[1] != nt || t->ne[2] != 1 || t->nb[0] != sizeof(float)) GMF_FAIL();
            conv = t; stage = 2; continue;
        }
        if (stage == 2 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == conv && ggml_is_contiguous(t)) {
            silu = t; stage = 3; continue;
        }
        if ((stage == 3 || stage == 5) && t->op == GGML_OP_RMS_NORM && hcf_base(t->src[0]) == silu && t->src[0]->ne[0] == HD &&
                t->src[0]->nb[1] == HD*sizeof(float) && t->src[0]->ne[2] == nt && t->src[0]->nb[2] == silu->nb[1] &&
                t->src[0]->ne[3] == 1 && ggml_is_contiguous(t)) {
            rn[stage/2 - 1] = t; stage++; continue;
        }
        if ((stage == 4 || stage == 6) && t->op == GGML_OP_SCALE && t->src[0] == rn[stage/2 - 2] && ggml_is_contiguous(t)) {
            sc[stage/2 - 2] = t; stage++;
            if (stage == 7) last = j;
            continue;
        }
        GMF_FAIL();
    }
    if (last < 0) GMF_FAIL();
    // the stored columns: a run of columns of cat, into the history with the column stride a whole number of columns
    const ggml_tensor * tail = cpy->src[0];
    const int64_t toff = (const char *) tail->data - (const char *) cat->data;
    if (tail->ne[0] != C || tail->nb[1] != cat->nb[1] || tail->ne[2] != 1 || tail->ne[3] != 1 || toff % (int64_t) cat->nb[1] != 0 || !ggml_is_contiguous(cat) ||
            cpy->type != GGML_TYPE_F32 || !ggml_are_same_shape(tail, cpy) || cpy->nb[0] != sizeof(float) || cpy->nb[1] % (C*sizeof(float)) != 0) GMF_FAIL();
    const ggml_tensor * qv = rn[0]->src[0], * kv = rn[1]->src[0];
    const size_t qoff = (const char *) qv->data - (const char *) silu->data, koff = (const char *) kv->data - (const char *) silu->data;
    const int q_heads = (int) qv->ne[1], k_heads = (int) kv->ne[1];
    if (qoff != 0 || koff != (size_t) q_heads*HD*sizeof(float) || (int64_t) (q_heads + k_heads)*HD > C) GMF_FAIL();
    // not written: the gathered window, cat, cont, conv, the norms (unless the next one is in place)
    if (ctx.read_after(cgraph, i, gr) || ctx.read_after(cgraph, last, cat) || ctx.read_after(cgraph, last, cont) ||
            (conv->data != silu->data && ctx.read_after(cgraph, last, conv)) ||
            (rn[0]->data != sc[0]->data && ctx.read_after(cgraph, last, rn[0])) ||
            (rn[1]->data != sc[1]->data && ctx.read_after(cgraph, last, rn[1]))) GMF_FAIL();
    // everything is written at the CONCAT's place: an output must not overlap an input or another output. The one exception:
    // the stored columns and the window, whole columns apart (a thread reads its channel before it writes it)
    const ggml_tensor * outs[4 + GMF_MAX_CP] = { cpy, silu, sc[0], sc[1] };
    const ggml_tensor * ins[4 + 2*GMF_MAX_CP] = { hist, x, ids, conv->src[1] };
    int no = 4, ni = 4;
    for (int k = 0; k < n_cp; ++k) { outs[no++] = cp[k]; ins[ni++] = cp[k]->src[0]; ins[ni++] = cp[k]->src[1]; }
    for (int o = 0; o < no; ++o) {
        for (int q = 0; q < ni; ++q) {
            if (o == 0 && q == 0 && ((const char *) cpy->data - (const char *) hist->data) % (int64_t) (C*sizeof(float)) == 0) continue;
            if (hcf_overlap(outs[o], ins[q])) GMF_FAIL();
        }
        for (int q = o + 1; q < no; ++q) { if (hcf_overlap(outs[o], outs[q])) GMF_FAIL(); }
    }
    a = {};
    a.hist = (const float *) hist->data; a.hs = hist->nb[1]/sizeof(float); a.ids = (const int32_t *) ids->data; a.is = ids->nb[0]/sizeof(int32_t);
    a.x = (const float *) x->data; a.xs = x->nb[1]/sizeof(float);
    a.store = (float *) cpy->data; a.ss = cpy->nb[1]/sizeof(float); a.off = (int) (toff/(int64_t) cat->nb[1]); a.n_store = (int) tail->ne[1];
    a.w = (const float *) conv->src[1]->data; a.ws = conv->src[1]->nb[1]/sizeof(float);
    a.y = (float *) silu->data; a.ys = silu->nb[1]/sizeof(float);
    a.qo = (float *) sc[0]->data; a.qs = sc[0]->nb[2]/sizeof(float);
    a.ko = (float *) sc[1]->data; a.ks = sc[1]->nb[2]/sizeof(float);
    a.q_heads = q_heads; a.k_heads = k_heads; a.n_blocks = (int) (C/HD);
    a.eps_q = ggml_get_op_params_f32(rn[0], 0); a.eps_k = ggml_get_op_params_f32(rn[1], 0);
    a.sq = ggml_get_op_params_f32(sc[0], 0); a.bq = ggml_get_op_params_f32(sc[0], 1);
    a.sk = ggml_get_op_params_f32(sc[1], 0); a.bk = ggml_get_op_params_f32(sc[1], 1);
    a.n_cp = n_cp;
    for (int k = 0; k < n_cp; ++k) {
        a.cs[k] = (const float4 *) cp[k]->src[0]->data; a.ci[k] = (const int32_t *) cp[k]->src[1]->data;
        a.cr[k] = cp[k]->src[0]->nb[1]/sizeof(float4);  a.cd[k] = (float4 *) cp[k]->data; a.cn[k] = (int) (cp[k]->ne[0]/4);
        if (cp[k]->src[0]->nb[1] % sizeof(float4) != 0) GMF_FAIL();
    }
    nt_out = (int) nt;
    return last;
}

// returns the nodes to skip after i; -1: node i itself is left to the CONCAT that follows (the window's GET_ROWS)
int ggml_cuda_gdn_mid_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_GDN_MID_FUSE") == nullptr || atoi(getenv("GGML_CUDA_GDN_MID_FUSE")) != 0;
    const ggml_tensor * t = cgraph->nodes[i];
    if (!enabled || (t->op != GGML_OP_GET_ROWS && t->op != GGML_OP_CONCAT)) return 0;
    // the match made at the GET_ROWS, for its CONCAT in the same evaluation
    static thread_local struct { const ggml_cgraph * g = nullptr; const ggml_tensor * cat = nullptr; int i = -1, last = 0, nt = 0; gmf_args a; } m;
    if (t->op == GGML_OP_GET_ROWS) {
        m.cat = nullptr;
        if (t->ne[1] != GCF_DCONV - 1 || t->type != GGML_TYPE_F32) return 0;
        int j = i + 1;
        while (j < cgraph->n_nodes && gcf_skippable(cgraph->nodes[j])) ++j;
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT) return 0;
        const ggml_tensor * mm = cgraph->nodes[j++];
        while (j < cgraph->n_nodes && gcf_skippable(cgraph->nodes[j])) ++j;
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONCAT || cgraph->nodes[j]->src[0] != t) return 0;
        // the matmul runs before the gather now: it must leave the gather's inputs alone
        if (hcf_overlap(mm, t->src[0]) || hcf_overlap(mm, t->src[1])) return 0;
        const int last = gmf_match(ctx, cgraph, j, m.a, m.nt);
        if (last == 0) return 0;
        m.g = cgraph; m.cat = cgraph->nodes[j]; m.i = j; m.last = last;
        return -1;
    }
    if (m.cat != t || m.g != cgraph || m.i != i) return 0;   // not deferred: the window was gathered as usual
    m.cat = nullptr;
    constexpr int HD = 128;
    int n4 = 0;
    for (int k = 0; k < m.a.n_cp; ++k) { n4 += m.a.cn[k]; }
    const ggml_cuda_kernel_launch_params lp(dim3(m.a.n_blocks + (n4 + HD - 1)/HD), dim3(HD), (size_t) 0, ctx.stream());
    ggml_cuda_side_warm(ctx, cgraph, i, true);
    switch (m.nt) {
        case 1: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 1>, lp, m.a); break;
        case 2: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 2>, lp, m.a); break;
        case 3: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 3>, lp, m.a); break;
        case 4: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 4>, lp, m.a); break;
        case 5: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 5>, lp, m.a); break;
        case 6: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 6>, lp, m.a); break;
        case 7: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 7>, lp, m.a); break;
        case 8: ggml_cuda_kernel_launch_own(gdn_mid_fused<HD, 8>, lp, m.a); break;
    }
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "ggml_cuda_gdn_mid_fuse: fused %d nodes (%d tokens, %d stored columns, %d pending copies)\n", m.last - i + 1, m.nt, m.a.n_store, m.a.n_cp); }
    return m.last - i;
}

// ---- GDN gates (2026-12-12): ADD(alpha, dt_bias) -> SOFTPLUS -> MUL(ssm_a) and SIGMOID(beta) in one kernel ----
// alpha and beta are views of the same beta_alpha matmul output; per element the same expressions as bin_bcast (x + b, x * a),
// op_softplus and op_sigmoid (unary.cu), so the outputs are the same bits. GGML_CUDA_GDN_GATES_FUSE=0 turns it off.
static __global__ void gdn_gates_fused(const float * al, const int sa, const float * be, const int sb,
        const float * bias, const float * A, float * g, const int sg,
        float * bs, const int ss, const int H, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (i >= H*n) return;
    const int h = i % H, t = i / H;
    const float x  = al[t*sa + h] + bias[h];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g[t*sg + h]  = sp * A[h];
    bs[t*ss + h] = 1.0f / (1.0f + expf(-be[t*sb + h]));
}

// beta: [1, H, n, 1] (heads on dim 1, element stride; tokens on dim 2)
static bool gg_beta_ok(const ggml_tensor * t, const int64_t H, const int64_t n) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == 1 && t->ne[1] == H && t->ne[2] == n && t->ne[3] == 1 && t->nb[1] == sizeof(float);
}
int ggml_cuda_gdn_gates_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = getenv("GGML_CUDA_GDN_GATES_FUSE") == nullptr || atoi(getenv("GGML_CUDA_GDN_GATES_FUSE")) != 0;
    static const bool dbg = getenv("GGML_CUDA_GDN_CONV_DEBUG") != nullptr;
    const ggml_tensor * add = cgraph->nodes[i];
    if (!enabled || add->op != GGML_OP_ADD) return 0;
    const ggml_tensor * al = add->src[0], * bias = add->src[1];
    if (al->view_src == nullptr || al->view_src->op != GGML_OP_MUL_MAT) return 0;
    const ggml_tensor * ba = al->view_src;
    const int64_t H = al->ne[0], n = al->ne[1];
    auto f32row = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[2] == 1 && t->ne[3] == 1; };
    if (!f32row(al) || !f32row(add) || bias->type != GGML_TYPE_F32 || bias->ne[0] != H || ggml_nelements(bias) != H || !ggml_is_contiguous(bias) || n > 64) return 0;
    const int nn = cgraph->n_nodes;
    int j = i + 1;
    auto next = [&]() -> const ggml_tensor * { while (j < nn && gcf_skippable(cgraph->nodes[j])) ++j; return j < nn ? cgraph->nodes[j++] : nullptr; };
    const ggml_tensor * sp = next();
    if (!sp || sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add || !f32row(sp)) return 0;
    const ggml_tensor * mul = next();
    if (!mul || mul->op != GGML_OP_MUL || !f32row(mul) || mul->ne[0] != H || mul->ne[1] != n) return 0;
    const ggml_tensor * A = mul->src[0] == sp ? mul->src[1] : (mul->src[1] == sp ? mul->src[0] : nullptr);
    if (!A || A->type != GGML_TYPE_F32 || A->ne[0] != H || ggml_nelements(A) != H || !ggml_is_contiguous(A)) return 0;
    const ggml_tensor * sg = next();
    const int last = j - 1;
    if (!sg || sg->op != GGML_OP_UNARY || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID || sg->src[0]->view_src != ba ||
            !gg_beta_ok(sg->src[0], H, n) || !gg_beta_ok(sg, H, n) || !ggml_is_contiguous(sg)) {
        if (dbg) { static int told = 0; if (told++ < 2) fprintf(stderr, "ggml_cuda_gdn_gates_fuse: no sigmoid after node %d %s (%s)\n", i, add->name, sg ? sg->name : "-"); }
        return 0;
    }
    const ggml_tensor * be = sg->src[0];
    if (ctx.read_after(cgraph, last, add) || ctx.read_after(cgraph, last, sp)) return 0;
    // the gate and beta outputs must not overlap the matmul output they read, the weights, or each other
    if (hcf_overlap(mul, ba) || hcf_overlap(sg, ba) || hcf_overlap(mul, sg) || hcf_overlap(mul, bias) || hcf_overlap(mul, A)) {
        if (dbg) { static int told = 0; if (told++ < 2) fprintf(stderr, "ggml_cuda_gdn_gates_fuse: overlap at node %d %s\n", i, add->name); }
        return 0;
    }
    const int tot = (int) (H*n);
    ggml_cuda_kernel_launch_own(gdn_gates_fused, ggml_cuda_kernel_launch_params(dim3((tot + 127)/128), dim3(128), (size_t) 0, ctx.stream()), (const float *) al->data, (int) (al->nb[1]/sizeof(float)),
        (const float *) be->data, (int) (be->nb[2]/sizeof(float)), (const float *) bias->data, (const float *) A->data,
        (float *) mul->data, (int) (mul->nb[1]/sizeof(float)), (float *) sg->data, (int) (sg->nb[2]/sizeof(float)), (int) H, (int) n);
    CUDA_CHECK(cudaGetLastError());
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "ggml_cuda_gdn_gates_fuse: fused %d nodes (%lld heads x %lld tokens)\n", last - i + 1, (long long) H, (long long) n); }
    return last - i;
}

// ---------------------------------------------------------------------------------------------------------------------
// the GDN layer's run of a prompt batch (hc-prompt.cu, GGML_CUDA_HC_PROMPT): at the CONCAT only the columns that others read are written, the kernel
// at the CONT(TRANSPOSE) reads the matmul's output in place. One matcher for both places: they must agree
struct gcp_match { int icat, icont, last, n_end; const ggml_tensor * cat, * x, * conv, * silu, * rn[2], * sc[2]; bool y_all; };
static bool gcp_find(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int icat, gcp_match & m) {
    const ggml_tensor * cat = cgraph->nodes[icat];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 1 || cat->type != GGML_TYPE_F32 || cat->view_src != nullptr) return false;
    const ggml_tensor * st = cat->src[0], * x = cat->src[1];
    const int64_t C = cat->ne[0], nt = x->ne[1];
    if (!ggml_cuda_hc_prompt_ok(nt) || C % 128 != 0 || st->ne[1] != GCF_DCONV - 1 || cat->ne[2] != 1 || cat->ne[3] != 1 || !ggml_is_contiguous(cat) ||
            st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || st->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || x->view_src == nullptr) return false;
    const auto al16 = [](const ggml_tensor * t) { return (uintptr_t) t->data % 16 == 0 && t->nb[1] % 16 == 0; };
    if (!al16(x) || !al16(cat) || !al16(st)) return false;
    const int n = cgraph->n_nodes;
    m = {}; m.icat = icat; m.icont = -1; m.last = -1; m.n_end = GCF_DCONV - 1; m.cat = cat; m.x = x;
    // readers of the concat: views of its last 3 columns (up to 8 more when the last tokens stay pending), one transpose
    const ggml_tensor * tr = nullptr;
    for (int j = icat + 1; j < n; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * q = t->src[s];
            if (q == nullptr || hcf_base(q) != cat) continue;
            if (q == cat && t->op == GGML_OP_TRANSPOSE && tr == nullptr) { tr = t; continue; }
            if (q == tr && t->op == GGML_OP_CONT && m.icont < 0) { m.icont = j; continue; }
            const ggml_tensor * v = q == cat ? t : q;   // the view node itself, or a reader of it
            if ((q == cat && t->op != GGML_OP_VIEW) || v->view_offs < (size_t) (nt - 8)*cat->nb[1] || v == tr) return false;
            m.n_end = std::max<int>(m.n_end, (int) (nt + GCF_DCONV - 1 - (int64_t) (v->view_offs/cat->nb[1])));
        }
    }
    if (tr == nullptr || m.icont < 0) return false;
    const ggml_tensor * cont = cgraph->nodes[m.icont];
    int stage = 0;
    for (int j = m.icont + 1; j < n && m.last < 0; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (gcf_skippable(t)) continue;
        if (stage == 0 && t->op == GGML_OP_SSM_CONV && t->src[0] == cont && t->src[2] == nullptr) {
            const ggml_tensor * cw = t->src[1];
            if (cw->type != GGML_TYPE_F32 || cw->ne[0] != GCF_DCONV || cw->ne[1] != C || cw->nb[0] != sizeof(float) || !al16(cw) || t->ne[0] != C || t->ne[1] != nt || t->ne[2] != 1) return false;
            m.conv = t; stage = 1; continue;
        }
        if (stage == 1 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == m.conv && ggml_is_contiguous(t)) { m.silu = t; stage = 2; continue; }
        if ((stage == 2 || stage == 4) && t->op == GGML_OP_RMS_NORM && hcf_base(t->src[0]) == hcf_base(m.silu) && t->src[0]->ne[0] == 128 && t->src[0]->nb[1] == 128*sizeof(float) &&
                t->src[0]->ne[2] == nt && t->src[0]->nb[2] == m.silu->nb[1] && t->src[0]->ne[3] == 1 && ggml_is_contiguous(t)) { m.rn[stage/2 - 1] = t; stage++; continue; }
        if ((stage == 3 || stage == 5) && t->op == GGML_OP_SCALE && t->src[0] == m.rn[stage/2 - 1] && ggml_is_contiguous(t) && ggml_get_op_params_f32(t, 1) == 0.0f) {
            m.sc[stage/2 - 1] = t; stage++;
            if (stage == 6) m.last = j;
            continue;
        }
        return false;
    }
    if (m.last < 0) return false;
    const ggml_tensor * qv = m.rn[0]->src[0], * kv = m.rn[1]->src[0];
    const size_t qk = (size_t) (qv->ne[1] + kv->ne[1])*128*sizeof(float);
    if (qv->data != m.silu->data || (const char *) kv->data != (const char *) m.silu->data + qv->ne[1]*128*sizeof(float) || qk > m.silu->nb[1]) return false;
    // x is read at the CONT: its memory must still be its own then
    if (!ctx.read_after(cgraph, m.last, hcf_base(x)) || ctx.read_after(cgraph, m.last, cont) || (m.conv->data != m.silu->data && ctx.read_after(cgraph, m.last, m.conv)) ||
            (m.rn[0]->data != m.sc[0]->data && ctx.read_after(cgraph, m.last, m.rn[0])) || (m.rn[1]->data != m.sc[1]->data && ctx.read_after(cgraph, m.last, m.rn[1]))) return false;
    const ggml_tensor * outs[3] = { m.silu, m.sc[0], m.sc[1] };
    for (int a = 0; a < 3; ++a) {
        if (!al16(outs[a]) || hcf_overlap(outs[a], hcf_base(x)) || hcf_overlap(outs[a], m.conv->src[1])) return false;
        for (int b = a + 1; b < 3; ++b) { if (hcf_overlap(outs[a], outs[b])) return false; }
    }
    // the q and k heads of the silu output: written only when somebody else reads them
    for (int j = m.last + 1; j < n && !m.y_all; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * q = cgraph->nodes[j]->src[s];
            if (q == nullptr || hcf_base(q) != hcf_base(m.silu)) continue;
            if (q == m.silu && gcf_skippable(cgraph->nodes[j]) && cgraph->nodes[j]->op != GGML_OP_CPY) continue;   // a view: its readers count
            const size_t off = ((const char *) q->data - (const char *) m.silu->data) % m.silu->nb[1];
            const bool rows = q->nb[0] == sizeof(float) && q->nb[1] == q->ne[0]*sizeof(float) && q->nb[2] == m.silu->nb[1];
            if (!rows || off < qk || off + q->ne[0]*q->ne[1]*sizeof(float) > m.silu->nb[1]) { m.y_all = true; }
        }
    }
    return true;
}

int ggml_cuda_gcp_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    static const bool check = getenv("GGML_CUDA_HC_PROMPT_CHECK") && atoi(getenv("GGML_CUDA_HC_PROMPT_CHECK")) != 0;
    gcp_match m;
    if (node->op == GGML_OP_CONCAT) {
        if (check || !gcp_find(ctx, cgraph, i, m)) return 0;
        const ggml_tensor * st = node->src[0];
        ggml_cuda_gcp_cat(ctx, (const float *) st->data, (const float *) m.x->data, (float *) node->data, st->nb[1]/sizeof(float), m.x->nb[1]/sizeof(float),
            node->nb[1]/sizeof(float), (int) node->ne[0], (int) m.x->ne[1], m.n_end);
        return -1;   // this node only
    }
    if (node->op == GGML_OP_CONT && node->src[0]->op == GGML_OP_TRANSPOSE && node->src[0]->src[0]->op == GGML_OP_CONCAT) {
        const ggml_tensor * cat = node->src[0]->src[0];
        int ic = i - 1;
        while (ic >= 0 && cgraph->nodes[ic] != cat) { --ic; }
        if (ic < 0 || !gcp_find(ctx, cgraph, ic, m) || m.icont != i) return 0;
        gcp_args a = {};
        a.x = (const float *) m.x->data; a.w = (const float *) m.conv->src[1]->data;
        a.y = (float *) m.silu->data; a.qo = (float *) m.sc[0]->data; a.ko = (float *) m.sc[1]->data;
        a.sx = m.x->nb[1]/sizeof(float); a.ws = m.conv->src[1]->nb[1]/sizeof(float); a.sy = m.silu->nb[1]/sizeof(float);
        a.sq = m.sc[0]->nb[2]/sizeof(float); a.sk = m.sc[1]->nb[2]/sizeof(float);
        a.C = (int) cat->ne[0]; a.nt = (int) m.x->ne[1]; a.q_heads = (int) m.rn[0]->ne[1]; a.k_heads = (int) m.rn[1]->ne[1]; a.y_all = m.y_all;
        a.eps_q = ggml_get_op_params_f32(m.rn[0], 0); a.eps_k = ggml_get_op_params_f32(m.rn[1], 0);
        a.sc_q = ggml_get_op_params_f32(m.sc[0], 0); a.sc_k = ggml_get_op_params_f32(m.sc[1], 0);
        ggml_cuda_gcp_prep(ctx, a, (const float *) cat->data);
        return m.last - i;
    }
    if (node->op == GGML_OP_RMS_NORM && node->ne[0] == 128 && node->ne[2] >= 64) {
        // RMS_NORM(o) -> MUL(weight [128]) -> UNARY(SIGMOID, z) -> MUL -> views -> MUL_MAT(Q8_0)
        const int64_t H = node->ne[1], nt = node->ne[2];
        if (!ggml_cuda_hc_prompt_ok(nt) || H % 4 != 0 || node->ne[3] != 1) return 0;
        const ggml_tensor * o = node->src[0], * t[4] = {};
        const ggml_op want[4] = { GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT };
        int j = i + 1, idx[4];
        for (int k = 0; k < 4; ++k) {
            while (j < cgraph->n_nodes && hcf_is_view(cgraph->nodes[j])) { ++j; }
            if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != want[k]) return 0;
            idx[k] = j; t[k] = cgraph->nodes[j++];
        }
        const ggml_tensor * wn = t[0]->src[1], * z = t[1]->src[0], * mm = t[3], * wo = mm->src[0];
        const auto f32heads = [&](const ggml_tensor * q) {
            return q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && q->nb[1] == 128*sizeof(float) && q->ne[0] == 128 && q->ne[1] == H && q->ne[2] == nt &&
                (uintptr_t) q->data % 16 == 0 && q->nb[2] % 16 == 0;
        };
        if (t[0]->src[0] != node || wn->type != GGML_TYPE_F32 || ggml_nelements(wn) != 128 || !ggml_is_contiguous(wn) || (uintptr_t) wn->data % 16 != 0 ||
                ggml_get_unary_op(t[1]) != GGML_UNARY_OP_SIGMOID || !f32heads(z) || !f32heads(o) ||
                !((t[2]->src[0] == t[0] && t[2]->src[1] == t[1]) || (t[2]->src[0] == t[1] && t[2]->src[1] == t[0])) || !ggml_are_same_shape(t[0], t[1]) || !ggml_is_contiguous(t[2]) ||
                hcf_base(mm->src[1]) != hcf_base(t[2]) || mm->src[1]->data != t[2]->data || !ggml_is_contiguous(mm->src[1]) || mm->src[1]->ne[0] != H*128 || mm->src[1]->ne[1] != nt ||
                wo->type != GGML_TYPE_Q8_0 || wo->ne[0] != H*128 || (H*128) % 512 != 0 || wo->ne[2] != 1 || !ggml_is_contiguous(wo) || mm->type != GGML_TYPE_F32 ||
                mm->ne[2] != 1 || mm->ne[3] != 1 || ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE || ggml_get_src_scale(mm, 0)) return 0;
        if (ctx.read_after(cgraph, idx[3], node) || ctx.read_after(cgraph, idx[3], t[0]) || ctx.read_after(cgraph, idx[3], t[1]) || ctx.read_after(cgraph, idx[3], t[2])) return 0;
        ggml_cuda_gcp_gate(ctx, (const float *) o->data, (const float *) z->data, (const float *) wn->data, wo, (float *) mm->data,
            o->nb[2]/sizeof(float), z->nb[2]/sizeof(float), mm->nb[1]/sizeof(float), (int) H, (int) nt, ggml_get_op_params_f32(node, 0));
        return idx[3] - i;
    }
    return 0;
}
