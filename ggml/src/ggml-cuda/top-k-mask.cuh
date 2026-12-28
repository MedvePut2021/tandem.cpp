#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// GGML_CUDA_IDX_ALL_FUSE: the QSA selection starting at node i when it keeps every pool (see top-k-mask.cu). Returns the nodes to skip after i, or 0
int ggml_cuda_idx_all_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// GGML_CUDA_IDX_SEL_FUSE: TOP_K at node i and the TOP_K_MASK that is its only reader as one kernel per row (see top-k-mask.cu). Returns the nodes to skip, or 0
int ggml_cuda_idx_sel_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
