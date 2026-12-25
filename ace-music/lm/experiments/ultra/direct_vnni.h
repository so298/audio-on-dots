#pragma once
#include "quant.h"
namespace ace_native {
inline uint32_t vnni_load32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
// Stream the original GGUF block format directly; full 512-bit VNNI handles
// two adjacent 32-weight subgroups per instruction, without 256-bit joins.
template <int J>
inline __m512i q5_partial(const uint8_t *p, const Q8Block &x, __m512i h, uint32_t sc0, uint32_t sc1) {
    const __m512i mask = _mm512_set1_epi8(15), sixteen = _mm512_set1_epi8(16);
    __m512i lo = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(p + 48 + J * 32)));
    lo = _mm512_mask_srli_epi16(lo, 0xffff0000u, lo, 4);
    lo = _mm512_and_si512(lo, mask);
    auto bits = _mm512_mask_set1_epi8(_mm512_set1_epi8(1 << (2 * J)), 0xffffffff00000000ull, 2 << (2 * J));
    lo = _mm512_mask_add_epi8(lo, _mm512_test_epi8_mask(h, bits), lo, sixteen);
    auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_load_si512(x.q + J * 64));
    int a = (J < 2 ? sc0 : sc1) >> (8 * ((2 * J) % 4)) & 255,
        b = (J < 2 ? sc0 : sc1) >> (8 * ((2 * J + 1) % 4)) & 255;
    auto s = _mm512_mask_set1_epi32(_mm512_set1_epi32(a), 0xff00, b);
    return _mm512_mullo_epi32(dot, s);
}
inline float direct_q5(const uint8_t *p, const Q8Block *x, int nb) {
    __m512 av = _mm512_setzero_ps();
    float offs = 0, exact = 0;
    static const bool strict = getenv("LM_DIRECT_EXACT") != nullptr;
    for (int b = 0; b < nb; b++, p += 176) {
        uint32_t s0 = vnni_load32(p + 4), m0 = vnni_load32(p + 8), aux = vnni_load32(p + 12);
        uint32_t s1 = (aux & 0x0f0f0f0f) | (((s0 >> 6) & 0x03030303) << 4),
                 m1 = ((aux >> 4) & 0x0f0f0f0f) | (((m0 >> 6) & 0x03030303) << 4);
        s0 &= 0x3f3f3f3f;
        m0 &= 0x3f3f3f3f;
        uint64_t minbits = (uint64_t)m1 << 32 | m0;
        auto mi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)minbits));
        auto qs = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)x[b].sums), _mm256_set1_epi16(1));
        int corr = 0;
        __m256i z = _mm256_mullo_epi32(mi, qs);
        __m128i f = _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
        f = _mm_hadd_epi32(f, f);
        f = _mm_hadd_epi32(f, f);
        corr = _mm_cvtsi128_si32(f);
        auto h = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(p + 16)));
        auto a = q5_partial<0>(p, x[b], h, s0, s1), c = q5_partial<1>(p, x[b], h, s0, s1);
        auto d = q5_partial<2>(p, x[b], h, s0, s1), e = q5_partial<3>(p, x[b], h, s0, s1);
        auto sum = _mm512_add_epi32(_mm512_add_epi32(a, c), _mm512_add_epi32(d, e));
        float ds = f16(p), dm = f16(p + 2);
        if (strict) {
            float v = fmaf(-(float)corr, dm, (float)_mm512_reduce_add_epi32(sum) * ds);
            exact = fmaf(v, x[b].d, exact);
        } else {
            av = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(ds * x[b].d), av);
            offs -= dm * x[b].d * corr;
        }
    }
    return strict ? exact : _mm512_reduce_add_ps(av) + offs;
}
template <int J> inline __m512i q6_partial(const uint8_t *p, const Q8Block &x, const int8_t *sc) {
    constexpr int g = J / 2, r = J % 2;
    __m512i lo = _mm512_loadu_si512(p + g * 64);
    if constexpr (r == 1)
        lo = _mm512_srli_epi16(lo, 4);
    lo = _mm512_and_si512(lo, _mm512_set1_epi8(15));
    __m512i h = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(p + 128 + g * 32)));
    if constexpr (r == 1)
        h = _mm512_srli_epi16(h, 4);
    h = _mm512_mask_srli_epi16(h, 0xffff0000u, h, 2);
    h = _mm512_slli_epi16(_mm512_and_si512(h, _mm512_set1_epi8(3)), 4);
    auto dot =
        _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_or_si512(lo, h), _mm512_load_si512(x.q + J * 64));
    int ix = J * 4;
    __m512i s = _mm512_set_epi32(sc[ix + 3], sc[ix + 3], sc[ix + 3], sc[ix + 3], sc[ix + 2], sc[ix + 2],
                                 sc[ix + 2], sc[ix + 2], sc[ix + 1], sc[ix + 1], sc[ix + 1], sc[ix + 1], sc[ix],
                                 sc[ix], sc[ix], sc[ix]);
    return _mm512_mullo_epi32(dot, s);
}
inline float direct_q6(const uint8_t *p, const Q8Block *x, int nb) {
    __m512 av = _mm512_setzero_ps();
    float offs = 0, exact = 0;
    static const bool strict = getenv("LM_DIRECT_EXACT") != nullptr;
    for (int b = 0; b < nb; b++, p += 210) {
        auto *s = (const int8_t *)(p + 192);
        auto a = q6_partial<0>(p, x[b], s), c = q6_partial<1>(p, x[b], s), d = q6_partial<2>(p, x[b], s),
             e = q6_partial<3>(p, x[b], s);
        auto sum = _mm512_add_epi32(_mm512_add_epi32(a, c), _mm512_add_epi32(d, e));
        auto scale = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)s));
        auto qs = _mm256_loadu_si256((const __m256i *)x[b].sums);
        __m256i z = _mm256_madd_epi16(scale, qs);
        __m128i f = _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
        f = _mm_hadd_epi32(f, f);
        f = _mm_hadd_epi32(f, f);
        int corr = _mm_cvtsi128_si32(f) * 32;
        float ds = f16(p + 208);
        if (strict) {
            float v = (float)(_mm512_reduce_add_epi32(sum) - corr) * ds;
            exact = fmaf(v, x[b].d, exact);
        } else {
            av = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(ds * x[b].d), av);
            offs -= ds * x[b].d * corr;
        }
    }
    return strict ? exact : _mm512_reduce_add_ps(av) + offs;
}
} // namespace ace_native
