// The hyper-connection mix of a prompt batch (qwen4exp, Q8_0 mix weights, the merged down + inject matrix), 2026-12-26.
// The separate kernels move the 4 streams (F32, 82 MB per 2000 tokens) through memory about eight times: post (r, w), rms_norm * weight (r, w),
// quantize (r), up matmul (w), hc_pre (r, r). Here:
//   hcp_norm_quant : the hc post that made x (optional) -> x, the per-stream rms norm scales, normed x * weight quantized for the down matmul
//   MMQ            : the down matmul from that quantized input (ggml_cuda_mul_mat_q_prequant)
//   hcp_lo         : 1/hc scale, the inject rows, silu(down rows) quantized
//   hcp_up_mix     : the up matmul (MMQ tiles, 2 x 2 streams per tile), sigmoid gate, the normed x from x and the scales, the mean over the streams
// The same operations in the same order as the separate kernels: bit-identical (GGML_CUDA_HC_PROMPT_CHECK=1 compares). =0: GGML_CUDA_HC_PROMPT
#include "hc-prompt.cuh"
#include "mmq.cuh"
#include "unary.cuh"

static constexpr int HCP_HC = 4;

template <bool has_post>
static __global__ void __launch_bounds__(512) hcp_norm_quant(
        const hcp_post pp, float * __restrict__ x, const float * __restrict__ w_norm, float * __restrict__ rs, block_q8_1_mmq * __restrict__ y,
        const int n_embd, const int nt, const int64_t sx_t, const float eps) {
    __shared__ float s_sum[32];
    const int s = blockIdx.y, t = blockIdx.x, tid = threadIdx.x;
    float4 * xc = (float4 *) (x + s*(int64_t) n_embd + t*sx_t);
    const int n4 = n_embd/4;

    float pv = 0.0f, g = 0.0f;
    if constexpr (has_post) {
        pv = pp.pl[s*pp.sp0 + t*pp.sp1];
        if (pp.sig) {
            pv = pp.p_out * (1.0f / (1.0f + expf(-(pp.p_in * pv))));
        }
        if (pp.add) {
            g = 1.0f / (1.0f + expf(-pp.gate[t*pp.sg1]));
        }
    }
    float4 v[2];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k*512;
        if (i < n4) {
            if constexpr (has_post) {
                float4 xb = ((const float4 *) (pp.bo + t*pp.sbo_t))[i];
                if (pp.add) {
                    const float4 a = ((const float4 *) (pp.add + t*pp.sadd_t))[i];
                    xb = make_float4(__fadd_rn(xb.x, __fmul_rn(a.x, g)), __fadd_rn(xb.y, __fmul_rn(a.y, g)),
                                     __fadd_rn(xb.z, __fmul_rn(a.z, g)), __fadd_rn(xb.w, __fmul_rn(a.w, g)));
                }
                const float4 r = ((const float4 *) (pp.res + s*(int64_t) n_embd + t*pp.sres_t))[i];
                v[k] = make_float4(__fmaf_rn(xb.x, pv, r.x), __fmaf_rn(xb.y, pv, r.y), __fmaf_rn(xb.z, pv, r.z), __fmaf_rn(xb.w, pv, r.w));
                xc[i] = v[k];
            } else {
                v[k] = xc[i];
            }
            tmp += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 512>(tmp, s_sum);
    const float scale = rsqrtf(tmp / n_embd + eps);
    if (tid == 0) {
        rs[t*HCP_HC + s] = scale;
    }
    const float4 * wn = (const float4 *) (w_norm + s*(int64_t) n_embd);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k*512;
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            const float4 m = wn[i];
            r = make_float4(scale*v[k].x, scale*v[k].y, scale*v[k].z, scale*v[k].w);
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
        }
        // quantize_mmq_q8_1, D4 layout: 32 values = 8 threads
        float amax = fmaxf(fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fabsf(r.z)), fabsf(r.w));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) { amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, o, 32)); }
        if (i < n4) {
            const float d_inv = 127.0f / amax;
            char4 q;
            q.x = roundf(r.x*d_inv);
            q.y = roundf(r.y*d_inv);
            q.z = roundf(r.z*d_inv);
            q.w = roundf(r.w*d_inv);
            const int i0 = s*n_embd + 4*i;
            block_q8_1_mmq & b = y[(int64_t) (i0/QK8_1_MMQ)*nt + t];
            ((char4 *) b.qs)[(i0 % QK8_1_MMQ)/4] = q;
            if (i0 % 32 == 0) {
                b.d4[(i0 % QK8_1_MMQ)/32] = 1.0f / d_inv;
            }
        }
    }
}

// dn [R + n_inj, nt] -> sc = dn*dscale (the inject rows), silu(the R down rows*dscale) quantized, padded with zeros to 512 values
static __global__ void hcp_lo(
        const float * dn, float * sc, block_q8_1_mmq * __restrict__ y, const int R, const int n_inj, const int64_t s_dn, const int64_t s_sc,
        const int nt, const float dscale) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (4*tid < R + n_inj) {
        r = ((const float4 *) (dn + t*s_dn))[tid];
        r.x *= dscale; r.y *= dscale; r.z *= dscale; r.w *= dscale;
        if (4*tid >= R) {
            ((float4 *) (sc + t*s_sc))[tid] = r;
            r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            r = make_float4(ggml_cuda_op_silu_single(r.x), ggml_cuda_op_silu_single(r.y), ggml_cuda_op_silu_single(r.z), ggml_cuda_op_silu_single(r.w));
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fabsf(r.z)), fabsf(r.w));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) { amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, o, 32)); }
    const float d_inv = 127.0f / amax;
    char4 q = { 0, 0, 0, 0 };
    float d = 0.0f;
    if (amax > 0.0f) {
        q.x = roundf(r.x*d_inv);
        q.y = roundf(r.y*d_inv);
        q.z = roundf(r.z*d_inv);
        q.w = roundf(r.w*d_inv);
        d = 1.0f / d_inv;
    }
    block_q8_1_mmq & b = y[(int64_t) (4*tid/QK8_1_MMQ)*nt + t];
    ((char4 *) b.qs)[tid % 32] = q;
    if (tid % 8 == 0) {
        b.d4[(tid % 32)/8] = d;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// a fused MMQ tile holds the rows of two weights in turns of 8; here two streams' rows of the same outputs, one tile for streams 0/1, one for 2/3
template <int J>
static __global__ void hcp_up_mix(
        const char * __restrict__ w_up, const int * __restrict__ y, const float * __restrict__ x, const float * __restrict__ rs,
        const float * __restrict__ w_norm, float * __restrict__ mixed,
        const int R, const int n_embd, const int nt, const int64_t sx_t, const int64_t smx_t, const float scale) {
#ifdef TURING_MMA_AVAILABLE
    constexpr ggml_type type = GGML_TYPE_Q8_0;
    constexpr ggml_prec prec = GGML_PREC_Q8;
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, false, prec) / 32;
    constexpr int I      = ggml_cuda_mmq_get_I(type, J, false, prec);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, false, prec, true>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, J, false, prec>();
    constexpr int sz     = sizeof(block_q8_1_mmq)/sizeof(int);
    constexpr int I_dst  = I/2;

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*32);

    const int jt = blockIdx.x, it = blockIdx.y;
    const int stride = R/QK8_0;
    const int n_kb   = R/QK8_0;
    const int j_sup  = min(J, nt - jt*J);
    float sum[2][J*I/(nwarps*32)] = {};

    for (int kb0 = 0; kb0 < n_kb; kb0 += 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (kb0 + 4*h >= n_kb) {
                break;   // only padding (zeros) left
            }
            const int * by0 = y + (int64_t) nt*((kb0*QK8_0)/QK8_1_MMQ + h)*sz + (int64_t) jt*J*sz;
#pragma unroll
            for (int l0 = 0; l0 < J*MMQ_TILE_Y_K; l0 += nwarps*32) {
                const int l = l0 + threadIdx.y*32 + threadIdx.x;
                tile_y[l] = by0[l];
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const char * w0 = w_up + (int64_t) (2*p + 0)*n_embd*stride*sizeof(block_q8_0);
                const char * w1 = w_up + (int64_t) (2*p + 1)*n_embd*stride*sizeof(block_q8_0);
                load_tiles(w0, w1, tile_x, it*I_dst*stride + kb0, I - 1, stride);
                __syncthreads();
                vec_dot(tile_x, tile_y, sum[p], h*MMQ_TILE_NE_K);
                __syncthreads();
            }
        }
    }

    // ggml_cuda_mmq_write_back_mma's element order
    typedef ggml_cuda_mma::tile<16, 8, int> tile_C;
    constexpr int ntx = ggml_cuda_mmq_get_rows_per_warp(type, J, false, prec)/tile_C::I;
    const int i0 = (threadIdx.y / ntx)*(ntx*tile_C::I);
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int e = it*I_dst + (i0 + n*tile_C::I)/2 + tile_C::get_i(l);
            float wn[HCP_HC];
#pragma unroll
            for (int s = 0; s < HCP_HC; ++s) { wn[s] = w_norm[s*n_embd + e]; }
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
                const int j = j0 + (threadIdx.y % ntx)*tile_C::J + tile_C::get_j(l);
                if (j >= j_sup) {
                    continue;
                }
                const int64_t t = jt*J + j;
                const int q = (j0/tile_C::J + n)*tile_C::ne + l;
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < HCP_HC; ++s) {
                    const float gate = sum[s/2][q + (s % 2)*(tile_C::ne/2)];
                    // rms_norm * weight, then dsv4_hc_pre_f32
                    const float xv = __fmul_rn(__fmul_rn(rs[t*HCP_HC + s], x[s*(int64_t) n_embd + e + t*sx_t]), wn[s]);
                    const float wv = 1.0f / (1.0f + expf(-gate));
                    acc += xv * wv;
                }
                mixed[t*smx_t + e] = scale * acc;
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
#endif // !HIP

// ---------------------------------------------------------------------------------------------------------------------
// GDN layers, prompt batches. Same operations and sum orders as the separate kernels (one warp per head of 128 channels, 4 channels per lane, as rms_norm_f32)

static __device__ __forceinline__ float hcp_sq4(const float4 v) { return v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w; }

// concat (state, x) -> transpose -> ssm_conv (4 taps) -> silu; q and k heads: rms_norm -> scale. Column j of the concat: st[j] below 3, else x[j - 3]
static constexpr int GCP_NTB = 16;
static __global__ void __launch_bounds__(256) gcp_prep(const gcp_args a) {
    const int head = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x % 32;
    if (head*128 >= a.C) {
        return;
    }
    const int t0 = blockIdx.y*GCP_NTB, c = head*128 + 4*lane;
    const bool is_q = head < a.q_heads, is_k = !is_q && head < a.q_heads + a.k_heads;
    float4 w[4];   // w[channel]: its 4 taps
#pragma unroll
    for (int k = 0; k < 4; ++k) { w[k] = *(const float4 *) (a.w + (int64_t) (c + k)*a.ws); }
    const auto col = [&](int j) { return *(const float4 *) ((j < 3 ? a.st + (int64_t) j*a.C : a.x + (int64_t) (j - 3)*a.sx) + c); };
    const int n = min(GCP_NTB, a.nt - t0);
    float4 p0 = col(t0), p1 = col(t0 + 1), p2 = col(t0 + 2);
    float4 v[GCP_NTB];
#pragma unroll
    for (int i = 0; i < GCP_NTB; ++i) {
        v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n) {
            const float4 p3 = col(t0 + i + 3);
            const auto tap = [](float x0, float x1, float x2, float x3, const float4 & q) {
                return ggml_cuda_op_silu_single(__fmaf_rn(x3, q.w, __fmaf_rn(x2, q.z, __fmaf_rn(x1, q.y, __fmul_rn(x0, q.x)))) + 0.0f);
            };
            v[i] = make_float4(tap(p0.x, p1.x, p2.x, p3.x, w[0]), tap(p0.y, p1.y, p2.y, p3.y, w[1]),
                               tap(p0.z, p1.z, p2.z, p3.z, w[2]), tap(p0.w, p1.w, p2.w, p3.w, w[3]));
            p0 = p1; p1 = p2; p2 = p3;
            if (a.y_all || !(is_q || is_k)) {
                *(float4 *) (a.y + (int64_t) (t0 + i)*a.sy + c) = v[i];
            }
        }
    }
    if (!is_q && !is_k) {
        return;
    }
    const float eps = is_q ? a.eps_q : a.eps_k, so = is_q ? a.sc_q : a.sc_k;
    float * out = is_q ? a.qo + c : a.ko + (c - a.q_heads*128);
    const int64_t so_t = is_q ? a.sq : a.sk;
#pragma unroll
    for (int i = 0; i < GCP_NTB; ++i) {
        const float tmp = block_reduce<block_reduce_method::SUM, 32>(hcp_sq4(v[i]), (float *) nullptr);
        if (i < n) {
            const float s = rsqrtf(tmp / 128 + eps);
            *(float4 *) (out + (int64_t) (t0 + i)*so_t) = make_float4(__fmul_rn(s*v[i].x, so), __fmul_rn(s*v[i].y, so), __fmul_rn(s*v[i].z, so), __fmul_rn(s*v[i].w, so));
        }
    }
}

// the concat's columns that others read: the state in front and the last n_end (they become the next state: 3, more with pending tokens)
static __global__ void gcp_cat_ends(const float * st, const float * x, float * cat, const int64_t sst, const int64_t sx, const int64_t sc, const int C, const int nt, const int n_end) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        cat[j*sc + c] = st[j*sst + c];
    }
    for (int j = 0; j < n_end; ++j) {
        cat[(nt + 3 - n_end + j)*sc + c] = x[(nt - n_end + j)*sx + c];
    }
}

void ggml_cuda_gcp_cat(ggml_backend_cuda_context & ctx, const float * st, const float * x, float * cat, int64_t sst, int64_t sx, int64_t sc, int C, int nt, int n_end) {
    gcp_cat_ends<<<(C + 255)/256, 256, 0, ctx.stream()>>>(st, x, cat, sst, sx, sc, C, nt, n_end);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gcp_prep(ggml_backend_cuda_context & ctx, gcp_args a, const float * cat) {
    // an output may lie over the concat (dead by now): its state columns go to scratch first
    ggml_cuda_pool_alloc<float> st(ctx.pool(), (size_t) 3*a.C);
    CUDA_CHECK(cudaMemcpyAsync(st.get(), cat, (size_t) 3*a.C*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    a.st = st.get();
    gcp_prep<<<dim3((a.C/128 + 7)/8, (a.nt + GCP_NTB - 1)/GCP_NTB), 256, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

static __device__ __forceinline__ float gcp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }   // as op_sigmoid

// rms_norm(o)*w * sigmoid(z), quantized for the output matmul (D4 layout, one block_q8_1_mmq per head)
static __global__ void __launch_bounds__(256) gcp_gate(
        const float * __restrict__ o, const float * __restrict__ z, const float * __restrict__ w, block_q8_1_mmq * __restrict__ y,
        const int64_t so, const int64_t sz, const int heads, const int nt, const float eps) {
    const int head = blockIdx.y*8 + threadIdx.x/32, lane = threadIdx.x % 32, t = blockIdx.x;
    if (head >= heads) {
        return;
    }
    const float4 x = ((const float4 *) (o + t*so + head*128))[lane];
    const float4 g = ((const float4 *) (z + t*sz + head*128))[lane];
    const float4 m = ((const float4 *) w)[lane];
    const float s = rsqrtf(block_reduce<block_reduce_method::SUM, 32>(hcp_sq4(x), (float *) nullptr) / 128 + eps);
    const float rx = __fmul_rn(__fmul_rn(__fmul_rn(s, x.x), m.x), gcp_sigmoid(g.x));
    const float ry = __fmul_rn(__fmul_rn(__fmul_rn(s, x.y), m.y), gcp_sigmoid(g.y));
    const float rz = __fmul_rn(__fmul_rn(__fmul_rn(s, x.z), m.z), gcp_sigmoid(g.z));
    const float rw = __fmul_rn(__fmul_rn(__fmul_rn(s, x.w), m.w), gcp_sigmoid(g.w));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(rx), fabsf(ry)), fabsf(rz)), fabsf(rw));
#pragma unroll
    for (int k = 4; k > 0; k >>= 1) { amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, k, 32)); }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(rx*d_inv);
    q.y = roundf(ry*d_inv);
    q.z = roundf(rz*d_inv);
    q.w = roundf(rw*d_inv);
    block_q8_1_mmq & b = y[(int64_t) head*nt + t];
    ((char4 *) b.qs)[lane] = q;
    if (lane % 8 == 0) {
        b.d4[lane/8] = 1.0f / d_inv;
    }
}

void ggml_cuda_gcp_gate(ggml_backend_cuda_context & ctx, const float * o, const float * z, const float * w, const ggml_tensor * w_out, float * dst,
        int64_t so, int64_t sz, int64_t sd, int heads, int nt, float eps) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_ABORT("not built");
#else
    ggml_cuda_pool_alloc<char> yq(ctx.pool(), (size_t) nt*heads*sizeof(block_q8_1_mmq) + 128*sizeof(block_q8_1_mmq) + 4096);
    gcp_gate<<<dim3(nt, (heads + 7)/8), 256, 0, ctx.stream()>>>(o, z, w, (block_q8_1_mmq *) yq.get(), so, sz, heads, nt, eps);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_mul_mat_q_prequant(ctx, w_out, yq.get(), nt, dst, sd);
#endif
}

bool ggml_cuda_hc_prompt_ok(int64_t nt) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(nt);
    return false;
#else
    static const bool on = getenv("GGML_CUDA_HC_PROMPT") == nullptr || atoi(getenv("GGML_CUDA_HC_PROMPT")) != 0;
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return on && nt >= 64 && turing_mma_available(dev.cc) && dev.smpbo >= 48*1024;
#endif
}

void ggml_cuda_hc_prompt(ggml_backend_cuda_context & ctx, const hcp_args & a) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(a);
    GGML_ABORT("not built");
#else
    cudaStream_t st = ctx.stream();
    const int n_embd = a.n_embd, nt = a.nt, D = n_embd*HCP_HC;
    constexpr size_t pad = 128*sizeof(block_q8_1_mmq) + 4096;   // an MMQ tile reads up to J - 1 columns past the end
    ggml_cuda_pool_alloc<float> rs(ctx.pool(), (size_t) nt*HCP_HC);
    {
        ggml_cuda_pool_alloc<char> yq(ctx.pool(), (size_t) nt*(D/QK8_1_MMQ)*sizeof(block_q8_1_mmq) + pad);
        const dim3 grid(nt, HCP_HC);
        if (a.post.bo) {
            hcp_norm_quant<true> <<<grid, 512, 0, st>>>(a.post, a.x, a.w_norm, rs.get(), (block_q8_1_mmq *) yq.get(), n_embd, nt, a.sx_t, a.eps);
        } else {
            hcp_norm_quant<false><<<grid, 512, 0, st>>>(a.post, a.x, a.w_norm, rs.get(), (block_q8_1_mmq *) yq.get(), n_embd, nt, a.sx_t, a.eps);
        }
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_q_prequant(ctx, a.wd, yq.get(), nt, a.dn, a.R + a.n_inj);
    }
    const int R_pad = GGML_PAD(a.R, 512);
    ggml_cuda_pool_alloc<char> yl(ctx.pool(), (size_t) nt*(R_pad/QK8_1_MMQ)*sizeof(block_q8_1_mmq) + pad);
    hcp_lo<<<nt, R_pad/4, 0, st>>>(a.dn, a.sc, (block_q8_1_mmq *) yl.get(), a.R, a.n_inj, a.R + a.n_inj, a.s_sc, nt, a.dscale);
    CUDA_CHECK(cudaGetLastError());

    static const int jw = getenv("GGML_CUDA_HCP_J") ? atoi(getenv("GGML_CUDA_HCP_J")) : 64;   // 128: 1-2% slower prompts
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const auto launch = [&](auto jc) {
        constexpr int J = decltype(jc)::value;
        const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, J, false, cc, GGML_PREC_Q8);
        const size_t shb = mmq_get_nbytes_shared(cfg, cc);
        CUDA_SET_SHARED_MEMORY_LIMIT(hcp_up_mix<J>, shb);
        hcp_up_mix<J><<<dim3((nt + J - 1)/J, n_embd/(cfg.I/2)), dim3(32, cfg.nthreads/32), shb, st>>>(
            (const char *) a.wu->data, (const int *) yl.get(), a.x, rs.get(), a.w_norm, a.mixed, a.R, n_embd, nt, a.sx_t, a.smx_t, a.scale);
        CUDA_CHECK(cudaGetLastError());
    };
    if (jw == 64) { launch(std::integral_constant<int, 64>{}); } else { launch(std::integral_constant<int, 128>{}); }
#endif
}
