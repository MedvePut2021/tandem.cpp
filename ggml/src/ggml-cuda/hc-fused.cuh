#pragma once
#include "common.cuh"

// GGML_CUDA_SIDE_WARM=<mix>,<ffn mix>,<rec> (MiB; -1 = built-in amounts from 32 MB of L2 up): while a hyper-connection mix (before the mixer / before the ffn) or the GDN's small
// kernels run, a second stream reads the next large matmul weights into the L2 cache. Reads only: results cannot change
void ggml_cuda_side_warm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool rec);
void ggml_cuda_side_warm_join(ggml_backend_cuda_context & ctx);

// GGML_CUDA_HC_MIX_FUSE: fuse the hyper-connection mix run starting at node i (see hc-fused.cu).
// Returns the number of nodes to skip after i, or 0 when the run does not match.
int ggml_cuda_hc_mix_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// GGML_CUDA_GDN_CONV_FUSE (default on, =0 off): the qwen4exp GDN decode run concat -> conv tail copies -> ssm_conv -> silu -> q/k L2 norms
// as one kernel (see hc-fused.cu). Returns the number of nodes to skip after i, or 0.
int ggml_cuda_gdn_conv_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_gdn_conv2_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_gdn_gates_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
// the GDN layer between its input matmul and the GDN op (replay graph, up to 8 tokens). -1: node i is left to a later node
int ggml_cuda_gdn_mid_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
// the same layer in a prompt batch (GGML_CUDA_HC_PROMPT, hc-prompt.cu). -1: node i alone is done
int ggml_cuda_gcp_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);
