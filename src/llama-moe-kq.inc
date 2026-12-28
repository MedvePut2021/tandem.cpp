// K-quant bodies of llama-moe-kq.h, included once per instruction set. Defines nothing by itself: the includer sets
// LLAMA_MOE_KQ_NS (namespace) and LLAMA_MOE_KQ_ACC(acc, p16, sc) (acc + the pair sums of p16*sc, int32 lanes)

namespace LLAMA_MOE_KQ_NS {

// 32 weights as unsigned bytes and the scale of each int16 lane of the maddubs result
struct chunk {
    __m256i q, sc;
};

static inline float hsum8(__m256 x) { // ggml's hsum_float_8
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// Q4_K / Q5_K: the 6-bit scales (first 8 words) and mins (last 8 words) of a block
static inline __m256i mins_and_scales(const uint8_t * p) {
    uint32_t u[4];
    memcpy(u, p, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    const uint32_t a = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = a;
    u[0] &= 0x3f3f3f3f;
    return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) u));
}

// scale k of the eight int16 scales in both halves of sc, in every lane
static inline __m256i scale_word(__m256i sc, int k) {
    return _mm256_shuffle_epi8(sc, _mm256_set1_epi16((short) (((2*k + 1) << 8) | (2*k))));
}

struct f_q4_K {
    using block = block_q4_K;
    static constexpr int kind = 4;
    static inline void decode(const block & x, __m256i sc, int j, chunk * c) { // 64 values: chunks 2j, 2j + 1
        const __m256i m4 = _mm256_set1_epi8(0xF);
        const __m256i b  = _mm256_loadu_si256((const __m256i *) (x.qs + 32*j));
        c[0] = { _mm256_and_si256(b, m4), scale_word(sc, 2*j) };
        c[1] = { _mm256_and_si256(_mm256_srli_epi16(b, 4), m4), scale_word(sc, 2*j + 1) };
    }
};

struct f_q5_K {
    using block = block_q5_K;
    static constexpr int kind = 5;
    static inline __m256i high(__m256i h, int bit) { // bit <bit> of every byte, as the value 16
        const __m256i m = _mm256_and_si256(h, _mm256_set1_epi8((char) (1 << bit)));
        return _mm256_slli_epi16(_mm256_srl_epi16(m, _mm_cvtsi32_si128(bit)), 4);
    }
    static inline void decode(const block & x, __m256i sc, int j, chunk * c) {
        const __m256i m4 = _mm256_set1_epi8(0xF);
        const __m256i b  = _mm256_loadu_si256((const __m256i *) (x.qs + 32*j));
        const __m256i h  = _mm256_loadu_si256((const __m256i *) x.qh);
        c[0] = { _mm256_or_si256(_mm256_and_si256(b, m4), high(h, 2*j)), scale_word(sc, 2*j) };
        c[1] = { _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), high(h, 2*j + 1)), scale_word(sc, 2*j + 1) };
    }
};

// one weight row against NT activations; every block is decoded once. The integer sums are ggml's lane for lane (two partial
// sums, added at the end of a block), the float steps are ggml's in the same order
template <class F, int NT>
static inline void dot45(int64_t n, const typename F::block * x, const block_q8_K * const * y, float * out) {
    __m256 acc[NT];
    __m128 accm[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t]  = _mm256_setzero_ps();
        accm[t] = _mm_setzero_ps();
    }
    for (int64_t i = 0; i < n/QK_K; ++i) {
        const __m256i ms = mins_and_scales(x[i].scales);
        const __m128i s1 = _mm256_castsi256_si128(ms);
        const __m128i mi = _mm256_extracti128_si256(ms, 1);
        const __m256i sc = _mm256_broadcastsi128_si256(s1);
        __m256i s[NT][2];
        for (int t = 0; t < NT; ++t) {
            s[t][0] = s[t][1] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/64; ++j) {
            chunk c[2];
            F::decode(x[i], sc, j, c);
            for (int t = 0; t < NT; ++t) {
                const int8_t * a = y[t][i].qs + 64*j;
                s[t][0] = LLAMA_MOE_KQ_ACC(s[t][0], _mm256_maddubs_epi16(c[0].q, _mm256_loadu_si256((const __m256i *) a)), c[0].sc);
                s[t][1] = LLAMA_MOE_KQ_ACC(s[t][1], _mm256_maddubs_epi16(c[1].q, _mm256_loadu_si256((const __m256i *) (a + 32))), c[1].sc);
            }
        }
        ggml_half hd[2];
        memcpy(hd, &x[i], sizeof(hd));   // d, dmin (a named or an anonymous struct, depending on the language)
        const float dx = _cvtsh_ss(hd[0]), mx = _cvtsh_ss(hd[1]);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K & yi = y[t][i];
            const __m256i bs = _mm256_loadu_si256((const __m256i *) yi.bsums);
            const __m128i p  = _mm_madd_epi16(mi, _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1)));
            const float dmin = -yi.d*mx;
            if (F::kind == 4) {
                accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(p), accm[t]);
            } else {
                __m128i h = _mm_add_epi32(p, _mm_unpackhi_epi64(p, p));
                h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 1));
                accm[t] = _mm_fmadd_ss(_mm_set_ss(dmin), _mm_cvtepi32_ps(h), accm[t]);
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yi.d*dx), _mm256_cvtepi32_ps(_mm256_add_epi32(s[t][0], s[t][1])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = accm[t];
        if (F::kind == 4) {
            m = _mm_add_ps(m, _mm_movehl_ps(m, m));
            m = _mm_add_ss(m, _mm_movehdup_ps(m));
        }
        out[t] = hsum8(acc[t]) + _mm_cvtss_f32(m);
    }
}

struct f_q6_K {
    using block = block_q6_K;
};

template <int NT>
static inline void dot6(int64_t n, const block_q6_K * x, const block_q8_K * const * y, float * out) {
    const __m256i m15 = _mm256_set1_epi8(15), m48 = _mm256_set1_epi8(48);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
    }
    for (int64_t i = 0; i < n/QK_K; ++i) {
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) x[i].scales));
        const __m256i lo = _mm256_permute2x128_si256(sc16, sc16, 0x00), hi = _mm256_permute2x128_si256(sc16, sc16, 0x11);
        __m256i s[NT][2];
        for (int t = 0; t < NT; ++t) {
            s[t][0] = s[t][1] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i b0 = _mm256_loadu_si256((const __m256i *) (x[i].ql + 64*j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i *) (x[i].ql + 64*j + 32));
            const __m256i bh = _mm256_loadu_si256((const __m256i *) (x[i].qh + 32*j));
            const __m256i q[4] = {
                _mm256_or_si256(_mm256_and_si256(b0, m15), _mm256_and_si256(_mm256_slli_epi16(bh, 4), m48)),
                _mm256_or_si256(_mm256_and_si256(b1, m15), _mm256_and_si256(_mm256_slli_epi16(bh, 2), m48)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b0, 4), m15), _mm256_and_si256(bh, m48)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), _mm256_and_si256(_mm256_srli_epi16(bh, 2), m48)),
            };
            for (int k = 0; k < 4; ++k) {
                // values 32k..32k+15 use scale 2k, the next 16 scale 2k + 1 of this half's eight
                const short w0 = (short) (((4*k + 1) << 8) | (4*k)), w1 = (short) (((4*k + 3) << 8) | (4*k + 2));
                const __m256i sc = _mm256_shuffle_epi8(j ? hi : lo, _mm256_setr_m128i(_mm_set1_epi16(w0), _mm_set1_epi16(w1)));
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 128*j + 32*k));
                    s[t][k & 1] = LLAMA_MOE_KQ_ACC(s[t][k & 1], _mm256_maddubs_epi16(q[k], a), sc);
                }
            }
        }
        const float dx = _cvtsh_ss(x[i].d);
        for (int t = 0; t < NT; ++t) {
            const __m256i sub = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y[t][i].bsums), sc16), 5);
            const __m256i sum = _mm256_sub_epi32(_mm256_add_epi32(s[t][0], s[t][1]), sub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d*dx), _mm256_cvtepi32_ps(sum), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        out[t] = hsum8(acc[t]);
    }
}

template <class F, int NT>
static inline void dot_nt(int64_t n, const void * row, const block_q8_K * const * y, float * out) {
    if constexpr (std::is_same<F, f_q6_K>::value) {
        dot6<NT>(n, (const block_q6_K *) row, y, out);
    } else {
        dot45<F, NT>(n, (const typename F::block *) row, y, out);
    }
}

template <class F>
static void dot_mt(int64_t n, const void * row, const void * const * y, int nt, float * out) {
    const auto * yq = (const block_q8_K * const *) y;
    switch (nt) {
        case 8: dot_nt<F, 8>(n, row, yq, out); break;
        case 7: dot_nt<F, 7>(n, row, yq, out); break;
        case 6: dot_nt<F, 6>(n, row, yq, out); break;
        case 5: dot_nt<F, 5>(n, row, yq, out); break;
        case 4: dot_nt<F, 4>(n, row, yq, out); break;
        case 3: dot_nt<F, 3>(n, row, yq, out); break;
        case 2: dot_nt<F, 2>(n, row, yq, out); break;
        case 1: dot_nt<F, 1>(n, row, yq, out); break;
        default: break;
    }
}

} // namespace LLAMA_MOE_KQ_NS
