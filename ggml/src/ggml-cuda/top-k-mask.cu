#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// GGML_CUDA_IDX_ALL_FUSE (default on, =0 off): qwen4exp's QSA selection while the context has no more pools than the top-k keeps:
//   FILL(keep) -> MUL_MAT(query) -> RMS_NORM -> MUL -> ROPE -> [GET_ROWS] -> FILL(weights) -> LIGHTNING_INDEXER -> TOP_K(all) -> TOP_K_MASK
// Every pool is picked, and the mask op uses a score only as "above -inf". A score is a rectified sum (>= 0) plus the pool mask (0 or -inf), so
// the result depends on the pool mask alone: same mask, no scoring.
static __global__ void idx_all_mask(const half * pool_mask, const int64_t s_pm, const int32_t * blocks, const int32_t * extra, const int64_t s_ex, half * dst,
        const int64_t s_dst, const int n_kv, const int n_pool, const int n_blk, const int n_extra, const float keep) {
    ggml_cuda_pdl_lc();
    const int r = blockIdx.x;
    half * row = dst + r*s_dst;
    ggml_cuda_pdl_sync();
    const half ninf = ggml_cuda_cast<half>(-INFINITY);
    const half kv   = ggml_cuda_cast<half>(keep);
    for (int i = threadIdx.x; i < n_kv; i += blockDim.x) {
        row[i] = ninf;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_pool*n_blk; i += blockDim.x) {
        const int32_t c = blocks[i];
        if (c >= 0 && c < n_kv && ggml_cuda_cast<float>(pool_mask[r*s_pm + i/n_blk]) > -INFINITY) {
            row[c] = kv;
        }
    }
    for (int i = threadIdx.x; i < n_extra; i += blockDim.x) {
        const int32_t c = extra[r*s_ex + i];
        if (c >= 0 && c < n_kv) {
            row[c] = kv;
        }
    }
}

int ggml_cuda_idx_all_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on = getenv("GGML_CUDA_IDX_ALL_FUSE") == nullptr || atoi(getenv("GGML_CUDA_IDX_ALL_FUSE")) != 0;
    const ggml_tensor * keep = cgraph->nodes[i];
    if (!on || keep->op != GGML_OP_FILL || keep->type != GGML_TYPE_F16 || ggml_nrows(keep) != 1) {
        return 0;
    }
    static const ggml_op seq[] = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_GET_ROWS, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER,
                                   GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
    constexpr int n_seq = sizeof(seq)/sizeof(seq[0]);
    const ggml_tensor * n[n_seq];
    int j = i + 1;
    for (int k = 0; k < n_seq; ++k, ++j) {
        while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW ||
                                       cgraph->nodes[j]->op == GGML_OP_NONE)) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != seq[k] || (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        n[k] = cgraph->nodes[j];
    }
    const int last = j - 1;
    const ggml_tensor * li = n[6], * top = n[7], * sel = n[8];
    const ggml_tensor * pm = li->src[3], * blocks = sel->src[3], * extra = sel->src[4];
    auto base = [](const ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; };
    // the chain: each result feeds the next one
    if (base(n[1]->src[0]) != n[0] || n[2]->src[0] != n[1] || base(n[3]->src[0]) != n[2] || base(li->src[0]) != n[3] || base(li->src[1]) != n[4] ||
            base(li->src[2]) != n[5] || top->src[0] != li || sel->src[0] != keep || sel->src[1] != top || sel->src[2] != li) {
        return 0;
    }
    const int64_t n_pool = li->ne[0], nt = li->ne[1];
    if (top->ne[0] != n_pool || top->ne[1] != nt || li->ne[2] != 1 || li->ne[3] != 1 || sel->ne[1] != nt || sel->ne[2] != 1 || sel->ne[3] != 1 ||
            sel->type != GGML_TYPE_F16 || sel->nb[0] != sizeof(half) || sel->ne[0] != keep->ne[0]) {
        return 0;
    }
    if (!pm || pm->type != GGML_TYPE_F16 || pm->nb[0] != sizeof(half) || pm->ne[0] != n_pool || pm->ne[1] != nt || pm->ne[2] != 1 || pm->ne[3] != 1 ||
            !blocks || blocks->type != GGML_TYPE_I32 || !ggml_is_contiguous(blocks) || blocks->ne[1] != n_pool || blocks->ne[2] != 1 ||
            !extra || extra->type != GGML_TYPE_I32 || extra->nb[0] != sizeof(int32_t) || extra->ne[1] != nt || extra->ne[2] != 1 || extra->ne[3] != 1) {
        return 0;
    }
    if (ctx.read_after(cgraph, last, keep)) {
        return 0;
    }
    for (int k = 0; k < n_seq - 1; ++k) {
        if ((n[k]->flags & GGML_TENSOR_FLAG_OUTPUT) || ctx.read_after(cgraph, last, n[k])) {
            return 0;
        }
    }
    // the mask is written while the pools' visibility is read. Unfused, that is last read by the scores, so without the dep of
    // ggml_cuda_fusion_add_alloc_deps the allocator may put the last sparse layer's mask over it
    for (const ggml_tensor * t : { pm, blocks, extra }) {
        const char * a = (const char *) t->data, * b = (const char *) sel->data;
        if (a < b + ggml_nbytes(sel) && b < a + ggml_nbytes(t)) {
            return 0;
        }
    }
    ggml_cuda_kernel_launch_own(idx_all_mask, ggml_cuda_kernel_launch_params(dim3((unsigned) nt), dim3(CUDA_TOP_K_MASK_BLOCK_SIZE), (size_t) 0, ctx.stream()),
            (const half *) pm->data, (int64_t) (pm->nb[1]/sizeof(half)), (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (int64_t) (extra->nb[1]/sizeof(int32_t)), (half *) sel->data, (int64_t) (sel->nb[1]/sizeof(half)), (int) sel->ne[0], (int) n_pool,
            (int) blocks->ne[0], (int) extra->ne[0], ggml_get_op_params_f32(keep, 0));
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

// GGML_CUDA_IDX_SEL_FUSE (default on, =0 off): TOP_K(score) -> TOP_K_MASK(keep, top_k, score, blocks, extra), few rows, one block per row.
// The mask needs the picked set only, so nothing is sorted: the k-th largest score is found by radix over its bits, and of the pools that tie with
// it the lowest indices are picked, as top_k_radix_cuda does. DeviceTopK picks ties in no fixed order (a ReLU leaves many scores at 0), which
// made generation differ from run to run. Scores are >= 0, or -inf for pools the token does not see; those are never kept.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) // written for 32-thread warps
constexpr int IDX_SEL_T = 1024;
constexpr int IDX_SEL_MAX = 8192;
static __device__ __forceinline__ uint32_t idx_sel_key(const float s) {
    return s > 0.0f ? __float_as_uint(s) : 0u;
}
static __global__ void __launch_bounds__(IDX_SEL_T) idx_sel_mask(const float * score, const int64_t s_sc, const int32_t * blocks, const int32_t * extra,
        const int64_t s_ex, half * dst, const int64_t s_dst, const int n_kv, const int n_pool, const int k, const int n_blk, const int n_extra, const float keep) {
    extern __shared__ float s_score[];                                         // [n_pool]
    __shared__ int hist[256];
    __shared__ int ties[(IDX_SEL_MAX/IDX_SEL_T)*(IDX_SEL_T/32)];                // tied pools per run of 32, in index order
    __shared__ int n_valid, n_pos;
    __shared__ uint32_t s_thr;
    __shared__ int s_rank;
    ggml_cuda_pdl_lc();
    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int NW = IDX_SEL_T/32;
    half * row = dst + r*s_dst;
    const half ninf = ggml_cuda_cast<half>(-INFINITY);
    const half kv   = ggml_cuda_cast<half>(keep);
    ggml_cuda_pdl_sync();

    if (tid < 256) {
        hist[tid] = 0;
    }
    if (tid == 0) {
        n_valid = 0;
        n_pos   = 0;
    }
    for (int i = tid; i < n_kv; i += IDX_SEL_T) {
        row[i] = ninf;
    }
    __syncthreads();

    int nv = 0, np = 0;
    for (int b = tid - lane; b < n_pool; b += IDX_SEL_T) {
        const int   i = b + lane;
        const float s = i < n_pool ? score[r*s_sc + i] : -INFINITY;
        if (i < n_pool) {
            s_score[i] = s;
        }
        nv += __popc(__ballot_sync(0xffffffffu, s > -INFINITY));
        np += __popc(__ballot_sync(0xffffffffu, s > 0.0f));
    }
    if (lane == 0) {
        atomicAdd(&n_valid, nv);
        atomicAdd(&n_pos, np);
    }
    __syncthreads();

    // the pools above thr are kept, and rank of those equal to it
    uint32_t thr  = 0;
    int      rank = k - n_pos;
    const bool all = n_valid <= k;
    if (!all && n_pos > k) {
        rank = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < n_pool; i += IDX_SEL_T) {
                const uint32_t key = idx_sel_key(s_score[i]);
                if (key != 0 && (shift == 24 || (key >> (shift + 8)) == thr)) {
                    atomicAdd(&hist[(key >> shift) & 255], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int bin = 255;
                while (bin > 0 && hist[bin] < rank) {
                    rank -= hist[bin--];
                }
                s_thr  = (thr << 8) | (uint32_t) bin;
                s_rank = rank;
            }
            __syncthreads();
            thr  = s_thr;
            rank = s_rank;
            if (tid < 256) {
                hist[tid] = 0;
            }
            __syncthreads();
        }
    }

    // ties in index order: the counts of the runs before this one
    if (!all) {
        int w = 0;
        for (int b = tid - lane; b < n_pool; b += IDX_SEL_T, ++w) {
            const int  i = b + lane;
            const bool t = i < n_pool && s_score[i] > -INFINITY && idx_sel_key(s_score[i]) == thr;
            const int  c = __popc(__ballot_sync(0xffffffffu, t));
            if (lane == 0) {
                ties[w*NW + warp] = c;
            }
        }
        __syncthreads();
        const int n_run = (n_pool + 31)/32;
        if (tid == 0) {
            int sum = 0;
            for (int j = 0; j < n_run; ++j) {
                const int c = ties[j];
                ties[j] = sum;
                sum += c;
            }
        }
        __syncthreads();
    }

    int w = 0;
    for (int b = tid - lane; b < n_pool; b += IDX_SEL_T, ++w) {
        const int   i = b + lane;
        const float s = i < n_pool ? s_score[i] : -INFINITY;
        bool pick = s > -INFINITY;
        if (!all) {
            const uint32_t key = idx_sel_key(s);
            const uint32_t t   = __ballot_sync(0xffffffffu, pick && key == thr);
            pick = pick && (key > thr || (key == thr && ties[w*NW + warp] + __popc(t & ((1u << lane) - 1)) < rank));
        }
        if (pick) {
            for (int e = 0; e < n_blk; ++e) {
                const int32_t c = blocks[(int64_t) i*n_blk + e];
                if (c >= 0 && c < n_kv) {
                    row[c] = kv;
                }
            }
        }
    }
    for (int i = tid; i < n_extra; i += IDX_SEL_T) {
        const int32_t c = extra[r*s_ex + i];
        if (c >= 0 && c < n_kv) {
            row[c] = kv;
        }
    }
}
#endif

int ggml_cuda_idx_sel_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
#else
    static const bool on = getenv("GGML_CUDA_IDX_SEL_FUSE") == nullptr || atoi(getenv("GGML_CUDA_IDX_SEL_FUSE")) != 0;
    const ggml_tensor * top = cgraph->nodes[i];
    if (!on || top->op != GGML_OP_TOP_K || (top->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_NONE)) {
        ++j;
    }
    const ggml_tensor * sel = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (!sel || sel->op != GGML_OP_TOP_K_MASK || (sel->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 0;
    }
    const ggml_tensor * keep = sel->src[0], * score = top->src[0], * blocks = sel->src[3], * extra = sel->src[4];
    // the scores of the lightning indexer only: >= 0 or -inf
    const int64_t n_pool = score->ne[0], nt = score->ne[1];
    if (sel->src[1] != top || sel->src[2] != score || score->op != GGML_OP_LIGHTNING_INDEXER || keep->op != GGML_OP_FILL || score->type != GGML_TYPE_F32 ||
            score->nb[0] != sizeof(float) || score->ne[2] != 1 || score->ne[3] != 1 || n_pool > IDX_SEL_MAX || nt > 16 || sel->type != GGML_TYPE_F16 ||
            sel->nb[0] != sizeof(half) || sel->ne[1] != nt || sel->ne[2] != 1 || sel->ne[3] != 1 || keep->ne[0] != sel->ne[0] ||
            !blocks || blocks->type != GGML_TYPE_I32 || !ggml_is_contiguous(blocks) || blocks->ne[1] != n_pool || blocks->ne[2] != 1 ||
            !extra || extra->type != GGML_TYPE_I32 || extra->nb[0] != sizeof(int32_t) || extra->ne[1] != nt || extra->ne[2] != 1 || extra->ne[3] != 1 ||
            ctx.read_after(cgraph, j, top)) {
        return 0;
    }
    ggml_cuda_kernel_launch_own(idx_sel_mask, ggml_cuda_kernel_launch_params(dim3((unsigned) nt), dim3(IDX_SEL_T), (size_t) n_pool*sizeof(float), ctx.stream()),
            (const float *) score->data, (int64_t) (score->nb[1]/sizeof(float)), (const int32_t *) blocks->data, (const int32_t *) extra->data,
            (int64_t) (extra->nb[1]/sizeof(int32_t)), (half *) sel->data, (int64_t) (sel->nb[1]/sizeof(half)), (int) sel->ne[0], (int) n_pool,
            (int) top->ne[0], (int) blocks->ne[0], (int) extra->ne[0], ggml_get_op_params_f32(keep, 0));
    CUDA_CHECK(cudaGetLastError());
    return j - i;
#endif
}
