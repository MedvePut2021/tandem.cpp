#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// llama-moe: one block per row reads a 248k-token logits row in ~38 us (RTX 5090). Long rows: the best of each stretch of ARGMAX_COLS columns, then
// the best of those. Equal values: the lowest column. As above, NaN and values <= -FLT_MAX never win (-1 when nothing does). GGML_CUDA_ARGMAX_WIDE=0: off
constexpr int ARGMAX_T    = 256;
constexpr int ARGMAX_COLS = 2048;
static __device__ __forceinline__ uint64_t argmax_key(const float v, const int32_t col) {
    if (!(v > -FLT_MAX)) {
        return 0;
    }
    const uint32_t b = __float_as_uint(v + 0.0f); // -0 -> +0
    return (uint64_t) (b & 0x80000000u ? ~b : b | 0x80000000u) << 32 | (0xffffffffu - (uint32_t) col);
}
static __device__ __forceinline__ uint64_t argmax_block_max(uint64_t k, uint64_t * s) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        const uint32_t hi = (uint32_t) ggml_cuda_shfl_xor((int) (uint32_t) (k >> 32), o, WARP_SIZE);
        const uint32_t lo = (uint32_t) ggml_cuda_shfl_xor((int) (uint32_t) k, o, WARP_SIZE);
        const uint64_t q  = (uint64_t) hi << 32 | lo;
        k = q > k ? q : k;
    }
    if (lane == 0) {
        s[warp] = k;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < ARGMAX_T/WARP_SIZE; ++w) {
            k = s[w] > k ? s[w] : k;
        }
    }
    return k; // thread 0
}
static __global__ void argmax_part(const float * x, uint64_t * part, const int64_t ncols, const int n_part) {
    __shared__ uint64_t s[ARGMAX_T/WARP_SIZE];
    const int     p   = blockIdx.x % n_part;
    const int64_t row = blockIdx.x / n_part;
    const int64_t end = min((int64_t) (p + 1)*ARGMAX_COLS, ncols);
    uint64_t k = 0;
    for (int64_t c = (int64_t) p*ARGMAX_COLS + threadIdx.x; c < end; c += ARGMAX_T) {
        const uint64_t q = argmax_key(x[row*ncols + c], (int32_t) c);
        k = q > k ? q : k;
    }
    k = argmax_block_max(k, s);
    if (threadIdx.x == 0) {
        part[blockIdx.x] = k;
    }
}
static __global__ void argmax_join(const uint64_t * part, int32_t * dst, const int n_part) {
    __shared__ uint64_t s[ARGMAX_T/WARP_SIZE];
    uint64_t k = 0;
    for (int p = threadIdx.x; p < n_part; p += ARGMAX_T) {
        const uint64_t q = part[(int64_t) blockIdx.x*n_part + p];
        k = q > k ? q : k;
    }
    k = argmax_block_max(k, s);
    if (threadIdx.x == 0) {
        dst[blockIdx.x] = k == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) k);
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    static const bool wide = getenv("GGML_CUDA_ARGMAX_WIDE") == nullptr || atoi(getenv("GGML_CUDA_ARGMAX_WIDE")) != 0;
    if (wide && ne00 >= 8*ARGMAX_COLS && ne00 < INT32_MAX && nrows <= 1024) {
        const int n_part = (int) ((ne00 + ARGMAX_COLS - 1)/ARGMAX_COLS);
        ggml_cuda_pool_alloc<uint64_t> part(ctx.pool(), (size_t) n_part*nrows);
        argmax_part<<<(unsigned) (n_part*nrows), ARGMAX_T, 0, stream>>>(src0_d, part.get(), ne00, n_part);
        argmax_join<<<(unsigned) nrows, ARGMAX_T, 0, stream>>>(part.get(), dst_d, n_part);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
