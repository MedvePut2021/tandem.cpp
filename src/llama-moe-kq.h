#pragma once
// hybrid mode, K-quant experts (Q4_K, Q5_K, Q6_K): one weight row against several tokens' Q8_K activations. ggml's dot
// products take one activation, so every token of an expert unpacks the same weights again. Here a block is unpacked once and
// applied to all tokens, with vpdpwssd where the CPU has AVX-VNNI. Results are bit-identical to ggml's AVX2 vec_dot
// (tests: bench/kq_test.cpp). The caller times these against ggml at start and keeps the faster (iq_calibrate).

#include "llama-moe-iq.h"

#include <type_traits>

namespace llama_moe_kq {

#ifdef LLAMA_MOE_IQ_X86

#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
#define LLAMA_MOE_KQ_NS avx2
#define LLAMA_MOE_KQ_ACC(acc, p16, sc) _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc))
#include "llama-moe-kq.inc"
#undef LLAMA_MOE_KQ_NS
#undef LLAMA_MOE_KQ_ACC
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,fma,f16c,avxvnni"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c,avxvnni")
#endif
#define LLAMA_MOE_KQ_NS vnni
#define LLAMA_MOE_KQ_ACC(acc, p16, sc) _mm256_dpwssd_avx_epi32(acc, p16, sc)
#include "llama-moe-kq.inc"
#undef LLAMA_MOE_KQ_NS
#undef LLAMA_MOE_KQ_ACC
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#endif // LLAMA_MOE_IQ_X86

// variant 0: AVX2, 1: AVX-VNNI (the AVX2 one where the CPU has none). nullptr: type not covered, no AVX2/FMA/F16C, or
// turned off: LLAMA_MOE_CPU_KQ=0 (Qwen4 Q4_K_XL at 8 GB with drafts, 2026-12-25: +4% on an i5-12400F, even on an i5-14600KF)
inline llama_moe_iq::dot_mt_t select(ggml_type type, int variant = 0) {
#ifdef LLAMA_MOE_IQ_X86
    if (const char * e = getenv("LLAMA_MOE_CPU_KQ"); e != nullptr && atoi(e) == 0) {
        return nullptr;
    }
    LLAMA_MOE_CPU_INIT();
    if (!(LLAMA_MOE_CPU_HAS("avx2") && LLAMA_MOE_CPU_HAS("fma") && LLAMA_MOE_CPU_HAS("f16c"))) {
        return nullptr;
    }
    const bool v = variant == 1 && LLAMA_MOE_CPU_HAS("avxvnni");
    switch (type) {
        case GGML_TYPE_Q4_K: return v ? vnni::dot_mt<vnni::f_q4_K> : avx2::dot_mt<avx2::f_q4_K>;
        case GGML_TYPE_Q5_K: return v ? vnni::dot_mt<vnni::f_q5_K> : avx2::dot_mt<avx2::f_q5_K>;
        case GGML_TYPE_Q6_K: return v ? vnni::dot_mt<vnni::f_q6_K> : avx2::dot_mt<avx2::f_q6_K>;
        default: break;
    }
#else
    (void) type; (void) variant;
#endif
    return nullptr;
}

} // namespace llama_moe_kq
