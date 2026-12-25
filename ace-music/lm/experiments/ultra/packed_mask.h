#pragma once
#include "quant.h"
#include "write_first.h"
#include <omp.h>
namespace ace_native {

// Exact compressed format optimized for VNNI decoder:
// low nibbles retain the original two-groups-per-byte structure. High bits
// are transposed to machine k-masks, so VNNI bytes need only a masked add.
template <int Bits> struct alignas(64) MaskBlock {
    uint8_t low[32][64];
    uint64_t high[64][Bits - 4];
    uint8_t sc[Bits == 5 ? 8 : 16][16], mn[Bits == 5 ? 8 : 1][16];
    float d[16], dm[16];
};
class PackedMask {
  public:
    int typ, nb, nt;
    bool full;
    std::vector<MaskBlock<5>, WriteFirst<MaskBlock<5>>> p5;
    std::vector<MaskBlock<6>, WriteFirst<MaskBlock<6>>> p6;
    // Experimental expanded variant for testing compute-vs-memory tradeoff.
    struct alignas(64) Unpacked {
        uint8_t q[64][64];
    };
    std::vector<Unpacked, WriteFirst<Unpacked>> expanded;
    template <int BITS>
    void pack_block(const W &w, MaskBlock<BITS> &o, Unpacked *e, int row0, int rows, int tile, int b) {
        constexpr int bs = BITS == 5 ? 176 : 210;
        memset(o.high, 0, sizeof(o.high));
        for (int r = 0; r < 16; r++) {
            const uint8_t *p =
                tile * 16 + r < rows ? w.ptr + (size_t)(row0 + tile * 16 + r) * w.rowbytes + b * bs : nullptr;
            o.d[r] = p ? f16(p + (BITS == 5 ? 0 : 208)) : 0.f;
            o.dm[r] = (BITS == 5 && p) ? f16(p + 2) : 0.f;
            if constexpr (BITS == 5)
                for (int j = 0; j < 8; j++) {
                    int s = 0, m = 0;
                    if (p)
                        scale_min(j, p + 4, s, m);
                    o.sc[j][r] = s;
                    o.mn[j][r] = m;
                }
            else {
                for (int j = 0; j < 16; j++)
                    o.sc[j][r] = p ? p[192 + j] : 0;
                o.mn[0][r] = 0;
            }
            for (int j = 0; j < 32; j++) {
                if (p)
                    memcpy(o.low[j] + r * 4, p + (BITS == 5 ? 48 : 0) + j * 4, 4);
                else
                    memset(o.low[j] + r * 4, 0, 4);
            }
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 8; i++) {
                    int shift = BITS == 5 ? j : 2 * (j % 4);
                    uint32_t h = 0;
                    if (p)
                        memcpy(&h, p + (BITS == 5 ? 16 : 128 + (j / 4) * 32) + i * 4, 4);
                    for (int k = 0; k < BITS - 4; k++) {
                        uint64_t nibble = _pext_u32(h >> (shift + k), 0x01010101);
                        o.high[j * 8 + i][k] |= nibble << (r * 4);
                    }
                    if (e) {
                        uint32_t l = 0;
                        if (p)
                            memcpy(&l, p + (BITS == 5 ? 48 + (j / 2) * 32 : (j / 4) * 64 + (j % 2) * 32) + i * 4,
                                   4);
                        int shiftl = BITS == 5 ? 4 * (j % 2) : 4 * ((j % 4) / 2);
                        l = (l >> shiftl) & 0x0f0f0f0f;
                        uint32_t hb = (h >> shift) & (BITS == 5 ? 0x01010101 : 0x03030303);
                        l |= hb << 4;
                        memcpy(e->q[j * 8 + i] + r * 4, &l, 4);
                    }
                }
        }
    }
    PackedMask(const W &w, int off, int rows)
        : typ(w.typ), nb(w.n / 256), nt((rows + 15) / 16), full(getenv("LM_U8") != nullptr) {
        if (typ == 13)
            p5.resize((size_t)nt * nb);
        else
            p6.resize((size_t)nt * nb);
        if (full)
            expanded.resize((size_t)nt * nb);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; t++)
            for (int b = 0; b < nb; b++) {
                size_t idx = (size_t)t * nb + b;
                auto *e = full ? &expanded[idx] : nullptr;
                if (typ == 13)
                    pack_block(w, p5[idx], e, off, rows, t, b);
                else
                    pack_block(w, p6[idx], e, off, rows, t, b);
            }
    }
    static inline __m512i broad(const int8_t *p) {
        int32_t v;
        memcpy(&v, p, 4);
        return _mm512_set1_epi32(v);
    }
    template <int BITS> static inline __m512i decode(const MaskBlock<BITS> &w, int j, int i, __m512i lo) {
        constexpr int shift = 4;
        if ((BITS == 5 && (j % 2)) || (BITS == 6 && j % 4 >= 2))
            lo = _mm512_srli_epi16(lo, shift);
        lo = _mm512_and_si512(lo, _mm512_set1_epi8(15));
        lo = _mm512_mask_add_epi8(lo, w.high[j * 8 + i][0], lo, _mm512_set1_epi8(16));
        if constexpr (BITS == 6)
            lo = _mm512_mask_add_epi8(lo, w.high[j * 8 + i][1], lo, _mm512_set1_epi8(32));
        return lo;
    }
    template <int BITS, int B, bool U8>
    void kernel(int tile, const Q8Block *x, float *out, int stride, int valid) const {
        __m512 acc[B];
        for (auto &v : acc)
            v = _mm512_setzero_ps();
        __m512i z = _mm512_setzero_si512();
        for (int b = 0; b < nb; b++) {
            size_t idx = (size_t)tile * nb + b;
            const MaskBlock<BITS> *wp;
            if constexpr (BITS == 5)
                wp = &p5[idx];
            else
                wp = &p6[idx];
            const auto &w = *wp;
            const Unpacked *e = U8 ? &expanded[idx] : nullptr;
            __m512i sum[B], corr[B];
            for (int k = 0; k < B; k++)
                sum[k] = corr[k] = z;
            if constexpr (BITS == 5) {
                // A single packed low byte vector supplies two 32-value groups.
                // Both independent dot pipelines consume it before it goes cold.
                for (int j = 0; j < 4; j++) {
                    __m512i v0[B], v1[B];
                    for (int k = 0; k < B; k++)
                        v0[k] = v1[k] = z;
#pragma GCC unroll 8
                    for (int i = 0; i < 8; i++) {
                        __m512i a, c;
                        if constexpr (U8) {
                            a = _mm512_load_si512(e->q[(2 * j) * 8 + i]);
                            c = _mm512_load_si512(e->q[(2 * j + 1) * 8 + i]);
                        } else {
                            __m512i lo = _mm512_load_si512(w.low[j * 8 + i]);
                            a = decode<5>(w, 2 * j, i, lo);
                            c = decode<5>(w, 2 * j + 1, i, lo);
                        }
                        for (int k = 0; k < B; k++) {
                            const auto *q = x[k * nb + b].q + 64 * j + i * 4;
                            v0[k] = _mm512_dpbusd_epi32(v0[k], a, broad(q));
                            v1[k] = _mm512_dpbusd_epi32(v1[k], c, broad(q + 32));
                        }
                    }
                    for (int r = 0; r < 2; r++) {
                        int g = 2 * j + r;
                        __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.sc[g]));
                        __m512i m = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.mn[g]));
                        for (int k = 0; k < B; k++) {
                            auto d = r ? v1[k] : v0[k];
                            sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(sc, d));
                            int qs = x[k * nb + b].sums[g * 2] + x[k * nb + b].sums[g * 2 + 1];
                            corr[k] = _mm512_add_epi32(corr[k], _mm512_mullo_epi32(m, _mm512_set1_epi32(qs)));
                        }
                    }
                }
            } else {
                for (int j = 0; j < 16; j++) {
                    int gr = j / 2;
                    __m512i dot[B];
                    for (auto &d : dot)
                        d = z;
#pragma GCC unroll 4
                    for (int i = 0; i < 4; i++) {
                        int h = (j % 2) * 4 + i;
                        __m512i d;
                        if constexpr (U8)
                            d = _mm512_load_si512(e->q[gr * 8 + h]);
                        else {
                            auto lo = _mm512_load_si512(w.low[(gr / 4 * 2 + gr % 2) * 8 + h]);
                            d = decode<6>(w, gr, h, lo);
                        }
                        for (int k = 0; k < B; k++)
                            dot[k] = _mm512_dpbusd_epi32(dot[k], d, broad(x[k * nb + b].q + j * 16 + i * 4));
                    }
                    __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                    for (int k = 0; k < B; k++) {
                        auto dotc = _mm512_sub_epi32(dot[k], _mm512_set1_epi32(32 * x[k * nb + b].sums[j]));
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(sc, dotc));
                    }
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
        __mmask16 m = valid >= 16 ? 0xffff : (1u << valid) - 1;
        for (int k = 0; k < B; k++)
            _mm512_mask_storeu_ps(out + (size_t)k * stride, m, acc[k]);
    }
    template <int B> void dispatch(int tile, const Q8Block *a, float *y, int r, int v) const {
        if (typ == 13) {
            if (full)
                kernel<5, B, true>(tile, a, y, r, v);
            else
                kernel<5, B, false>(tile, a, y, r, v);
        } else {
            if (full)
                kernel<6, B, true>(tile, a, y, r, v);
            else
                kernel<6, B, false>(tile, a, y, r, v);
        }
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
