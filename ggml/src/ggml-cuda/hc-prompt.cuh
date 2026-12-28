#pragma once
#include "common.cuh"

// the DSV4_HC_POST that made x: x[i, s, t] = (bo[i, t] + add[i, t]*sigmoid(gate[t]))*pv(s, t) + res[i, s, t]; bo == nullptr: none
struct hcp_post {
    const float * bo; const float * res; const float * pl; const float * add; const float * gate;
    int64_t sbo_t, sres_t, sp0, sp1, sadd_t, sg1;
    int sig; float p_in, p_out;
};
struct hcp_args {
    hcp_post post;
    float * x; const float * w_norm;             // [n_embd, 4, nt], [n_embd*4]
    const ggml_tensor * wd; const ggml_tensor * wu; // Q8_0 [n_embd*4, R + n_inj], [R, n_embd*4]
    float * dn; float * sc; float * mixed;       // [R + n_inj, nt] twice (sc: only the inject rows are written), [n_embd, nt]
    int n_embd, nt, R, n_inj;
    int64_t sx_t, s_sc, smx_t;
    float eps, dscale, scale;
};
bool ggml_cuda_hc_prompt_ok(int64_t nt);
void ggml_cuda_hc_prompt(ggml_backend_cuda_context & ctx, const hcp_args & a);

// GDN layers, prompt batches (see hc-prompt.cu): strides in floats
struct gcp_args {
    const float * st; const float * x; const float * w;   // 3 state columns [C] (packed), [C, nt], [4, C]
    float * y; float * qo; float * ko;                    // silu(conv) (y_all: also the q and k heads'), normed q and k
    int64_t sx, ws, sy, sq, sk;
    int C, nt, q_heads, k_heads, y_all;
    float eps_q, eps_k, sc_q, sc_k;
};
void ggml_cuda_gcp_cat(ggml_backend_cuda_context & ctx, const float * st, const float * x, float * cat, int64_t sst, int64_t sx, int64_t sc, int C, int nt, int n_end);
void ggml_cuda_gcp_prep(ggml_backend_cuda_context & ctx, gcp_args a, const float * cat);
void ggml_cuda_gcp_gate(ggml_backend_cuda_context & ctx, const float * o, const float * z, const float * w, const ggml_tensor * w_out, float * dst,
        int64_t so, int64_t sz, int64_t sd, int heads, int nt, float eps);
