#pragma once
#include "common.cuh"

// tandem.cpp: prompt batches against a dense Q8_0 matrix on Blackwell, see q8-dense.cu. True when dst was computed (launched) here
bool ggml_cuda_mul_mat_q8_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the contents or the address of a weight can have changed: planes made of it are not used any more
void ggml_cuda_q8_dense_weights_changed();
