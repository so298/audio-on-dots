#pragma once
#include <cstddef>
#include "bank.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <limits>
namespace ace_native {
inline float f16(const void *p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return _cvtsh_ss(u);
}
inline float bf16(const void *p) {
    uint16_t u;
    memcpy(&u, p, 2);
    uint32_t v = (uint32_t)u << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}
inline void scale_min(int j, const uint8_t *q, int &sc, int &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
inline void dequant_row(const W &w, size_t row, float *dst) {
    if (row >= w.rows)
        throw std::runtime_error("row outside tensor");
    const uint8_t *p = w.ptr + row * w.rowbytes;
    const int n = w.n;
    if (w.typ == 0) {
        memcpy(dst, p, n * 4);
        return;
    }
    if (w.typ == 1 || w.typ == 30) {
        for (int i = 0; i < n; i++)
            dst[i] = w.typ == 1 ? f16(p + 2 * i) : bf16(p + 2 * i);
        return;
    }
    int bs = w.typ == 12 ? 144 : w.typ == 13 ? 176 : 210;
    for (int bi = 0; bi < n / 256; bi++, p += bs, dst += 256) {
        if (w.typ == 12 || w.typ == 13) {
            float d = f16(p), dm = f16(p + 2);
            const uint8_t *sm = p + 4, *hi = p + 16, *lo = hi + (w.typ == 13 ? 32 : 0);
            for (int j = 0; j < 8; j++) {
                int sc, m;
                scale_min(j, sm, sc, m);
                float ds = d * sc, dms = dm * m;
                for (int i = 0; i < 32; i++) {
                    int v = (lo[(j / 2) * 32 + i] >> (4 * (j % 2))) & 15;
                    if (w.typ == 13)
                        v += ((hi[i] >> j) & 1) * 16;
                    dst[j * 32 + i] = ds * v - dms;
                }
            }
        } else {
            float d = f16(p + 208);
            const uint8_t *lo = p, *hi = p + 128;
            const int8_t *sc = (const int8_t *)(p + 192);
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 32; i++) {
                    int gr = j / 4, r = j % 4;
                    int q = (lo[gr * 64 + (r % 2) * 32 + i] >> (4 * (r / 2))) & 15;
                    q |= ((hi[gr * 32 + i] >> (2 * r)) & 3) << 4;
                    dst[j * 32 + i] = d * sc[j * 2 + i / 16] * (q - 32);
                }
        }
    }
}
inline std::vector<float> dense(const W &w) {
    std::vector<float> v(w.rows * w.n);
    for (size_t i = 0; i < w.rows; i++)
        dequant_row(w, i, v.data() + i * w.n);
    return v;
}
struct Q8Block {
    float d;
    // These 48 bytes fit in the original pre-q alignment padding.
    // Only populated when optimized correction kernels are requested.
    uint64_t corr5_lo,corr5_hi;
    uint32_t corr6_lo[4],corr6_hi[4];
    int32_t corr_sum_all;
    alignas(64) int8_t q[256];
    int16_t sums[16];
};
static_assert(sizeof(Q8Block)==384 && offsetof(Q8Block,q)==64 && offsetof(Q8Block,sums)==320,
              "Q8 block geometry preserved");
inline void prep_corr_sums(Q8Block&a,bool five,bool six,bool signedlo=false){
    __m256i raw=_mm256_loadu_si256((const __m256i*)a.sums);
    if(five){
        __m256i s=_mm256_madd_epi16(raw,_mm256_set1_epi16(1));
        __m256i lo,hi;
        if(signedlo){
            lo=_mm256_srai_epi32(_mm256_slli_epi32(s,24),24);
            hi=_mm256_srai_epi32(_mm256_sub_epi32(s,lo),8);
        }else{
            lo=_mm256_sub_epi32(_mm256_and_si256(s,_mm256_set1_epi32(255)),_mm256_set1_epi32(128));
            hi=_mm256_srai_epi32(s,8);
        }
        a.corr5_lo=(uint64_t)_mm_cvtsi128_si64(_mm256_cvtsepi32_epi8(lo));
        a.corr5_hi=(uint64_t)_mm_cvtsi128_si64(_mm256_cvtsepi32_epi8(hi));
    }
    if(six){
        __m512i s=_mm512_cvtepi16_epi32(raw);
        if(signedlo){
            __m512i lo=_mm512_srai_epi32(_mm512_slli_epi32(s,24),24);
            __m512i hi=_mm512_srai_epi32(_mm512_sub_epi32(s,lo),8);
            _mm_storeu_si128((__m128i*)a.corr6_lo,_mm512_cvtsepi32_epi8(lo));
            _mm_storeu_si128((__m128i*)a.corr6_hi,_mm512_cvtsepi32_epi8(hi));
            a.corr_sum_all=_mm512_reduce_add_epi32(s);
        }else{
            __m512i lo=_mm512_and_si512(s,_mm512_set1_epi32(255));
            __m512i hi=_mm512_add_epi32(_mm512_srai_epi32(s,8),_mm512_set1_epi32(128));
            _mm_storeu_si128((__m128i*)a.corr6_lo,_mm512_cvtusepi32_epi8(lo));
            _mm_storeu_si128((__m128i*)a.corr6_hi,_mm512_cvtusepi32_epi8(hi));
        }
    }
}
// Exact optional activation quantization improvements. The global flags
// change only outside parallel regions; paired replay can toggle them
// between independent cache forwards with the same packed weights.
inline bool quant_vec_max=getenv("LM_Q8_VEC_MAX")!=nullptr;
inline bool quant_sad_sum=getenv("LM_Q8_SAD_SUM")!=nullptr;
inline void q8_absmax_vector(const float*x,float&m,float&am){
    const __m512i abs_mask=_mm512_set1_epi32(0x7fffffff);
    __m512 acc[4];for(auto&v:acc)v=_mm512_setzero_ps();
    // Ordered compare/move ignores NaNs just as scalar fabs(x)>am, and
    // applies the same FP compare semantics for subnormals. 4 dependency
    // chains overlap load+comparison latency.
    for(int i=0;i<16;i+=4)for(int j=0;j<4;j++){
        auto z=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x+(i+j)*16)),abs_mask));
        acc[j]=_mm512_mask_mov_ps(acc[j],_mm512_cmp_ps_mask(z,acc[j],_CMP_GT_OQ),z);
    }
    am=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(acc[0],acc[1]),_mm512_max_ps(acc[2],acc[3])));
    if(am!=0.f)for(int i=0;i<16;i++){
        auto z=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x+i*16)),abs_mask));
        unsigned hits=_mm512_cmp_ps_mask(z,_mm512_set1_ps(am),_CMP_EQ_OQ);
        if(hits){m=x[i*16+__builtin_ctz(hits)];break;} // first absolute-max tie, same sign
    }
}
inline int16_t q8_sum_sad(__m512i q,__m128i bytes){
    // If saturation is possible (e.g. NaN/Inf conversion), retain original
    // int32 horizontal reduction before packing; finite ordinary data
    // stays in [-128,127]. The q upper bound 127 is enforced by caller.
    if(_mm512_cmp_epi32_mask(q,_mm512_set1_epi32(-128),_MM_CMPINT_GE)!=0xffff)
        return (int16_t)_mm512_reduce_add_epi32(q);
    auto a=_mm_sad_epu8(_mm_xor_si128(bytes,_mm_set1_epi8((char)128)),_mm_setzero_si128());
    return (int16_t)((int)_mm_cvtsi128_si64(a)+(int)_mm_extract_epi64(a,1)-2048);
}
inline void quant8(const float *x, Q8Block *y, int n) {
    static const bool prep5=getenv("LM_STREAM_PREP_SUMS")!=nullptr&&getenv("LM_STREAM_CORR5")!=nullptr;
    static const bool prep6=getenv("LM_STREAM_CORR6")!=nullptr;
    static const bool signedlo=getenv("LM_STREAM_SIGNED_LO")!=nullptr;
    for (int b = 0; b < n / 256; b++, x += 256) {
        auto &a = y[b];
        float m = 0, am = 0;
        if(quant_vec_max)q8_absmax_vector(x,m,am);
        else for (int j = 0; j < 256; j++)
            if (fabsf(x[j]) > am) {
                m = x[j];
                am = fabsf(m);
            }
        if (am == 0) {
            a.d = 0;
            memset(a.q, 0, 256);
            memset(a.sums, 0, 32);
            if(prep5||prep6)prep_corr_sums(a,prep5,prep6,signedlo);
            continue;
        }
        float inv = -127.f / m;
        a.d = 1.f / inv;
        __m512 v = _mm512_set1_ps(inv);
        for (int i = 0; i < 16; i++) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i * 16), v));
            q = _mm512_min_epi32(q, _mm512_set1_epi32(127));
            __m128i bytes=_mm512_cvtsepi32_epi8(q);
            a.sums[i] = quant_sad_sum?q8_sum_sad(q,bytes):(int16_t)_mm512_reduce_add_epi32(q);
            _mm_storeu_si128((__m128i *)(a.q + i * 16), bytes);
        }
        if(prep5||prep6)prep_corr_sums(a,prep5,prep6,signedlo);
    }
}
inline __m512i join(__m256i lo, __m256i hi) { return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1); }
inline float dot_k(const uint8_t *p, const Q8Block *a, int n, int typ) {
    __m512 acc = _mm512_setzero_ps();
    float offs = 0;
    const __m256i mask = _mm256_set1_epi8(15);
    for (int b = 0; b < n / 256; b++) {
        auto &x = a[b];
        __m512i sum = _mm512_setzero_si512();
        if (typ == 12 || typ == 13) {
            float d = f16(p) * x.d, dm = f16(p + 2) * x.d;
            const uint8_t *sc = p + 4;
            const uint8_t *l = p + (typ == 13 ? 48 : 16);
            __m256i h = typ == 13 ? _mm256_loadu_si256((const __m256i *)(p + 16)) : _mm256_setzero_si256();
            int corr = 0;
            for (int j = 0; j < 4; j++) {
                int s0, m0, s1, m1;
                scale_min(j * 2, sc, s0, m0);
                scale_min(j * 2 + 1, sc, s1, m1);
                corr += m0 * (x.sums[j * 4] + x.sums[j * 4 + 1]) + m1 * (x.sums[j * 4 + 2] + x.sums[j * 4 + 3]);
                __m256i l0 = _mm256_loadu_si256((const __m256i *)(l + j * 32)),
                        l1 = _mm256_and_si256(_mm256_srli_epi16(l0, 4), mask);
                l0 = _mm256_and_si256(l0, mask);
                if (typ == 13) {
                    __m256i h0 = _mm256_and_si256(h, _mm256_set1_epi8((int8_t)(1 << (2 * j))));
                    __m256i h1 = _mm256_and_si256(h, _mm256_set1_epi8((int8_t)(2 << (2 * j))));
                    l0 = _mm256_or_si256(l0, _mm256_andnot_si256(_mm256_cmpeq_epi8(h0, _mm256_setzero_si256()),
                                                                 _mm256_set1_epi8(16)));
                    l1 = _mm256_or_si256(l1, _mm256_andnot_si256(_mm256_cmpeq_epi8(h1, _mm256_setzero_si256()),
                                                                 _mm256_set1_epi8(16)));
                }
                __m512i x8 = _mm512_load_si512((const void *)(x.q + j * 64));
                __m512i qv = _mm512_dpbusd_epi32(_mm512_setzero_si512(), join(l0, l1), x8);
                __m512i scales = join(_mm256_set1_epi32(s0), _mm256_set1_epi32(s1));
                sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(qv, scales));
            }
            acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sum), acc);
            offs -= dm * corr;
            p += typ == 13 ? 176 : 144;
        } else {
            float d = f16(p + 208) * x.d;
            const int8_t *s = (const int8_t *)(p + 192);
            int corr = 0;
            for (int g = 0; g < 2; g++) {
                __m256i h = _mm256_loadu_si256((const __m256i *)(p + 128 + g * 32));
                for (int j = 0; j < 4; j += 2) {
                    __m256i l0 = _mm256_loadu_si256((const __m256i *)(p + g * 64)),
                            l1 = _mm256_loadu_si256((const __m256i *)(p + g * 64 + 32));
                    if (j) {
                        l0 = _mm256_srli_epi16(l0, 4);
                        l1 = _mm256_srli_epi16(l1, 4);
                    }
                    l0 = _mm256_and_si256(l0, mask);
                    l1 = _mm256_and_si256(l1, mask);
                    __m256i m3 = _mm256_set1_epi8(3);
                    l0 = _mm256_or_si256(l0,
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2 * j), m3), 4));
                    l1 = _mm256_or_si256(
                        l1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2 * (j + 1)), m3), 4));
                    int ix = g * 8 + j * 2;
                    __m512i s1 = _mm512_set_epi32(s[ix + 3], s[ix + 3], s[ix + 3], s[ix + 3], s[ix + 2], s[ix + 2],
                                                  s[ix + 2], s[ix + 2], s[ix + 1], s[ix + 1], s[ix + 1], s[ix + 1],
                                                  s[ix], s[ix], s[ix], s[ix]);
                    __m512i xv = _mm512_load_si512((const void *)(x.q + ix * 16));
                    __m512i v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), join(l0, l1), xv);
                    sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(v, s1));
                    for (int q = 0; q < 4; q++)
                        corr += (int)s[ix + q] * x.sums[ix + q];
                }
            }
            acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sum), acc);
            offs -= 32 * d * corr;
            p += 210;
        }
    }
    return _mm512_reduce_add_ps(acc) + offs;
}
inline float dot_f(const float *a, const float *b, int n) {
    __m512 s = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16)
        s = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s);
    float v = _mm512_reduce_add_ps(s);
    for (; i < n; i++)
        v += a[i] * b[i];
    return v;
}
inline float dot_raw(const uint8_t *p, const float *x, const Q8Block *q, int n, int typ) {
    if (typ >= 12 && typ <= 14)
        return dot_k(p, q, n, typ);
    if (typ == 0)
        return dot_f((const float *)p, x, n);
    float s = 0;
    for (int i = 0; i < n; i++)
        s += (typ == 1 ? f16(p + i * 2) : bf16(p + i * 2)) * x[i];
    return s;
}
} // namespace ace_native
