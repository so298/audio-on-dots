#pragma once
#include "quant.h"
#include "write_first.h"
#include <omp.h>
#include <array>
namespace ace_native {

// Lossless per-lane compression: every 8 unsigned low+high-bit weights from
// neighboring channels occupy exactly 5 (Q5_K) or 6 (Q6_K) bytes. On decode,
// VBMI byte-permute expands these byte strings into eight independent qwords,
// and VPMULTISHIFTQB gathers the 5-/6-bit values into their VNNI lane bytes.
// No change to the original scale, minimum, sign, or activation quantization.
template <int BITS> struct alignas(64) TightBlock {
    uint8_t q[64][BITS * 8]; // 64 vector groups; each has 64 quantized values
    uint8_t sc[BITS == 5 ? 8 : 16][16], mn[BITS == 5 ? 8 : 1][16];
    float d[16], dm[16];
};
static inline uint32_t load32(const void *p) {
    uint32_t x;
    memcpy(&x, p, 4);
    return x;
}
template <int BITS> static inline unsigned quant_word(const uint8_t *p, int j, int i) {
    if (!p)
        return 0;
    if constexpr (BITS == 5) {
        // Four values in native 8-bit lanes, then extract the 20 useful bits.
        uint32_t l = (load32(p + 48 + (j / 2) * 32 + i * 4) >> (4 * (j % 2))) & 0x0f0f0f0f;
        uint32_t h = (load32(p + 16 + i * 4) >> j) & 0x01010101;
        return _pext_u32(l | (h << 4), 0x1f1f1f1f);
    } else {
        uint32_t l = (load32(p + (j / 4) * 64 + (j % 2) * 32 + i * 4) >> (4 * ((j % 4) / 2))) & 0x0f0f0f0f;
        uint32_t h = (load32(p + 128 + (j / 4) * 32 + i * 4) >> (2 * (j % 4))) & 0x03030303;
        return _pext_u32(l | (h << 4), 0x3f3f3f3f);
    }
}
template <int BITS> static inline constexpr std::array<uint8_t, 64> byte_indices() {
    std::array<uint8_t, 64> z{};
    for (int i = 0; i < 64; i++)
        z[i] = (i / 8) * BITS + i % 8;
    return z;
}
template <int BITS> static inline constexpr std::array<uint8_t, 64> bit_shifts() {
    std::array<uint8_t, 64> z{};
    for (int i = 0; i < 64; i++)
        z[i] = (i % 8) * BITS;
    return z;
}
template <int BITS> static inline __m512i unpack_tight(const uint8_t *p) {
    alignas(64) static constexpr auto perms = byte_indices<BITS>();
    alignas(64) static constexpr auto shifts = bit_shifts<BITS>();
    // Last 16–24 bytes can overlap later vector/metadata bytes within TightBlock;
    // VPERMB/MULTISHIFT never read those bits as useful quantized values.
    __m512i bytes = _mm512_loadu_si512(p);
    __m512i qwords = _mm512_permutexvar_epi8(_mm512_load_si512(perms.data()), bytes);
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512(shifts.data()), qwords),
                            _mm512_set1_epi8((1 << BITS) - 1));
}
class PackedBits {
  public:
    int typ, nb, nt;
    std::vector<TightBlock<5>, WriteFirst<TightBlock<5>>> p5;
    std::vector<TightBlock<6>, WriteFirst<TightBlock<6>>> p6;
    template <int BITS> void pack_block(const W &w, TightBlock<BITS> &o, int row0, int rows, int t, int b) {
        constexpr int WB = BITS == 5 ? 176 : 210;
        for (int r = 0; r < 16; r += 2) {
            int ix = t * 16 + r;
            const uint8_t *a = ix < rows ? w.ptr + (size_t)(row0 + ix) * w.rowbytes + b * WB : nullptr;
            const uint8_t *c = ix + 1 < rows ? a + w.rowbytes : nullptr;
            const uint8_t *src[2] = {a, c};
            for (int lane = 0; lane < 2; lane++) {
                auto *p = src[lane];
                int h = r + lane;
                o.d[h] = p ? f16(p + (BITS == 5 ? 0 : 208)) : 0;
                o.dm[h] = (BITS == 5 && p) ? f16(p + 2) : 0;
                if constexpr (BITS == 5) {
                    for (int j = 0; j < 8; j++) {
                        int sc = 0, m = 0;
                        if (p)
                            scale_min(j, p + 4, sc, m);
                        o.sc[j][h] = sc;
                        o.mn[j][h] = m;
                    }
                } else {
                    for (int j = 0; j < 16; j++)
                        o.sc[j][h] = p ? p[192 + j] : 0;
                    o.mn[0][h] = 0;
                }
            }
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 8; i++) {
                    uint64_t q = quant_word<BITS>(a, j, i) | (uint64_t(quant_word<BITS>(c, j, i)) << (BITS * 4));
                    memcpy(o.q[j * 8 + i] + (r / 2) * BITS, &q, BITS);
                }
        }
    }
    PackedBits(const W &w, int off, int rows) : typ(w.typ), nb(w.n / 256), nt((rows + 15) / 16) {
        if (typ == 13)
            p5.resize((size_t)nt * nb);
        else
            p6.resize((size_t)nt * nb);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; t++)
            for (int b = 0; b < nb; b++) {
                if (typ == 13)
                    pack_block(w, p5[(size_t)t * nb + b], off, rows, t, b);
                else
                    pack_block(w, p6[(size_t)t * nb + b], off, rows, t, b);
            }
    }
    inline static __m512i broadcast4(const int8_t *p) { return _mm512_set1_epi32(load32(p)); }
    template <int BITS, int B> void mul(int tile, const Q8Block *x, float *out, int stride, int valid) const {
        constexpr int GS = BITS == 5 ? 32 : 16, NG = 256 / GS, NC = GS / 4;
        __m512 acc[B];
        for (auto &v : acc)
            v = _mm512_setzero_ps();
        __m512i z = _mm512_setzero_si512();
        for (int b = 0; b < nb; b++) {
            const TightBlock<BITS> *wp;
            if constexpr (BITS == 5)
                wp = &p5[(size_t)tile * nb + b];
            else
                wp = &p6[(size_t)tile * nb + b];
            const auto &w = *wp;
            __m512i sum[B], corr[B];
            for (int k = 0; k < B; k++)
                sum[k] = corr[k] = z;
            for (int j = 0; j < NG; j++) {
                __m512i a[B], c[B];
                for (int k = 0; k < B; k++)
                    a[k] = c[k] = z;
#pragma GCC unroll 4
                for (int i = 0; i < NC; i += 2) {
                    __m512i q0 = unpack_tight<BITS>(w.q[j * NC + i]), q1 = unpack_tight<BITS>(w.q[j * NC + i + 1]);
                    for (int k = 0; k < B; k++) {
                        const auto *v = x[k * nb + b].q + j * GS + 4 * i;
                        a[k] = _mm512_dpbusd_epi32(a[k], q0, broadcast4(v));
                        c[k] = _mm512_dpbusd_epi32(c[k], q1, broadcast4(v + 4));
                    }
                }
                __m512i scale;
                if constexpr (BITS == 5)
                    scale = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                else
                    scale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                if constexpr (BITS == 5) {
                    __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.mn[j]));
                    for (int k = 0; k < B; k++) {
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(_mm512_add_epi32(a[k], c[k]), scale));
                        int qs = x[k * nb + b].sums[j * 2] + x[k * nb + b].sums[j * 2 + 1];
                        corr[k] = _mm512_add_epi32(corr[k], _mm512_mullo_epi32(mn, _mm512_set1_epi32(qs)));
                    }
                } else
                    for (int k = 0; k < B; k++) {
                        __m512i dot = _mm512_sub_epi32(_mm512_add_epi32(a[k], c[k]),
                                                       _mm512_set1_epi32(32 * x[k * nb + b].sums[j]));
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(dot, scale));
                    }
            }
            __m512 d = _mm512_loadu_ps(w.d), dm = _mm512_loadu_ps(w.dm);
            for (int k = 0; k < B; k++) {
                __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]), d);
                if constexpr (BITS == 5)
                    v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[k]), dm, v);
                acc[k] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[k * nb + b].d), acc[k]);
            }
        }
        __mmask16 mask = valid >= 16 ? 0xffff : (1u << valid) - 1;
        for (int k = 0; k < B; k++)
            _mm512_mask_storeu_ps(out + (size_t)k * stride, mask, acc[k]);
    }
    template <int B> void dispatch(int tile, const Q8Block *a, float *y, int r, int v) const {
        if (typ == 13)
            mul<5, B>(tile, a, y, r, v);
        else
            mul<6, B>(tile, a, y, r, v);
    }
    void run_tile(int tile, const Q8Block *a, int T, int rows, float *y) const {
        int i = 0, v = std::min(rows - tile * 16, 16);
        static const int bt = []() {
            const char *e = getenv("LM_TILE");
            return e ? atoi(e) : 4;
        }();
        if (bt == 8)
            for (; i + 7 < T; i += 8)
                dispatch<8>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, v);
        else if (bt == 6)
            for (; i + 5 < T; i += 6)
                dispatch<6>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, v);
        for (; i + 3 < T; i += 4)
            dispatch<4>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, v);
        for (; i < T; i++)
            dispatch<1>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, v);
    }
};
} // namespace ace_native
