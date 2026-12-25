#pragma once
#include "quant.h"
#include "write_first.h"
#include "packed_bits.h"
#include "packed_mask.h"
#include "worker_pool.h"
#include "direct_vnni.h"
#include <omp.h>
#include <array>
namespace ace_native {
// 16 output channels in a VNNI register. Quantized weight bits are retained;
// only a one-time 4-byte lane transpose + scale expansion is performed.
struct alignas(64) Block5x16 {
    uint8_t low[32][64], high[8][64], sc[8][16], mn[8][16];
    float d[16], dm[16];
};
struct alignas(64) Block6x16 {
    uint8_t low[32][64], high[16][64];
    int8_t sc[16][16];
    float d[16];
};
struct Packed {
    int typ, nb, nt;
    const uint8_t *raw;
    size_t rawstride;
    bool direct;
    std::unique_ptr<PackedBits> bits;
    std::unique_ptr<PackedMask> masks;
    std::vector<Block5x16, WriteFirst<Block5x16>> p5;
    std::vector<Block6x16, WriteFirst<Block6x16>> p6;
    Packed(const W &w, int offset, int rows) : typ(w.typ), nb(w.n / 256), nt((rows + 15) / 16) {
        raw = w.ptr + (size_t)offset * w.rowbytes;
        rawstride = w.rowbytes;
        direct = getenv("LM_DIRECT");
        if (getenv("LM_MASK") || getenv("LM_U8")) {
            masks = std::make_unique<PackedMask>(w, offset, rows);
            return;
        }
        if (getenv("LM_BITS")) {
            bits = std::make_unique<PackedBits>(w, offset, rows);
            return;
        }
        if (typ != 13 && typ != 14)
            throw std::runtime_error("packed only Q5/Q6");
        if (typ == 13)
            p5.resize((size_t)nt * nb);
        else
            p6.resize((size_t)nt * nb);
        if (rows % 16) {
            if (typ == 13)
                memset(p5.data() + (size_t)(nt - 1) * nb, 0, nb * sizeof(Block5x16));
            else
                memset(p6.data() + (size_t)(nt - 1) * nb, 0, nb * sizeof(Block6x16));
        }
#pragma omp parallel for schedule(static)
        for (int tile = 0; tile < nt; tile++) {
            for (int b = 0; b < nb; b++)
                for (int r = 0; r < 16; r++) {
                    int ix = tile * 16 + r;
                    if (ix >= rows)
                        continue;
                    const uint8_t *p = w.ptr + (size_t)(ix + offset) * w.rowbytes + (typ == 13 ? 176 : 210) * b;
                    if (typ == 13) {
                        auto &out = p5[(size_t)tile * nb + b];
                        out.d[r] = f16(p);
                        out.dm[r] = f16(p + 2);
                        for (int j = 0; j < 8; j++) {
                            int sc, m;
                            scale_min(j, p + 4, sc, m);
                            out.sc[j][r] = sc;
                            out.mn[j][r] = m;
                        }
                        for (int j = 0; j < 32; j++)
                            memcpy(out.low[j] + r * 4, p + 48 + j * 4, 4);
                        for (int j = 0; j < 8; j++)
                            memcpy(out.high[j] + r * 4, p + 16 + j * 4, 4);
                    } else {
                        auto &out = p6[(size_t)tile * nb + b];
                        out.d[r] = f16(p + 208);
                        for (int j = 0; j < 16; j++)
                            out.sc[j][r] = (int8_t)p[192 + j];
                        for (int j = 0; j < 32; j++)
                            memcpy(out.low[j] + r * 4, p + j * 4, 4);
                        for (int j = 0; j < 16; j++)
                            memcpy(out.high[j] + r * 4, p + 128 + j * 4, 4);
                    }
                }
        }
    }
    inline static __m512i broadcast4(const int8_t *p) {
        int32_t v;
        memcpy(&v, p, 4);
        return _mm512_set1_epi32(v);
    }
    template <int B> void mul_tile(int tile, const Q8Block *x, float *out, int stride, int valid) const {
        __m512 acc[B];
        for (auto &s : acc)
            s = _mm512_setzero_ps();
        __m512i zero = _mm512_setzero_si512(), masklo = _mm512_set1_epi8(15), m3 = _mm512_set1_epi8(3);
        for (int b = 0; b < nb; b++) {
            __m512i sum[B], corr[B];
            for (int k = 0; k < B; k++)
                sum[k] = corr[k] = zero;
            if (typ == 13) {
                const auto &w = p5[(size_t)tile * nb + b];
                for (int j = 0; j < 8; j++) {
                    __m512i dot[B];
                    for (auto &d : dot)
                        d = zero;
                    for (int i = 0; i < 8; i++) {
                        __m512i l = _mm512_load_si512(w.low[j / 2 * 8 + i]);
                        if (j & 1)
                            l = _mm512_srli_epi16(l, 4);
                        l = _mm512_and_si512(l, masklo);
                        __m512i hi = _mm512_load_si512(w.high[i]);
                        __mmask64 mb = _mm512_test_epi8_mask(hi, _mm512_set1_epi8((int8_t)(1 << j)));
                        l = _mm512_or_si512(l, _mm512_maskz_set1_epi8(mb, 16));
                        for (int k = 0; k < B; k++)
                            dot[k] = _mm512_dpbusd_epi32(dot[k], l, broadcast4(x[k * nb + b].q + j * 32 + i * 4));
                    }
                    __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                    __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.mn[j]));
                    for (int k = 0; k < B; k++) {
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(dot[k], sc));
                        int qsum = x[k * nb + b].sums[j * 2] + x[k * nb + b].sums[j * 2 + 1];
                        corr[k] = _mm512_add_epi32(corr[k], _mm512_mullo_epi32(mn, _mm512_set1_epi32(qsum)));
                    }
                }
                __m512 d = _mm512_loadu_ps(w.d), dm = _mm512_loadu_ps(w.dm);
                for (int k = 0; k < B; k++) {
                    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]), d);
                    v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[k]), dm, v);
                    acc[k] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[k * nb + b].d), acc[k]);
                }
            } else {
                const auto &w = p6[(size_t)tile * nb + b];
                for (int j = 0; j < 16; j++) {
                    int group = j / 2;
                    __m512i dot[B];
                    for (auto &d : dot)
                        d = zero;
                    for (int i = 0; i < 4; i++) {
                        int h = (j % 2) * 4 + i;
                        __m512i l = _mm512_load_si512(w.low[(group / 4 * 2 + group % 2) * 8 + h]);
                        if (group % 4 >= 2)
                            l = _mm512_srli_epi16(l, 4);
                        l = _mm512_and_si512(l, masklo);
                        __m512i hi = _mm512_load_si512(w.high[group / 4 * 8 + h]);
                        hi = _mm512_and_si512(_mm512_srli_epi16(hi, 2 * (group % 4)), m3);
                        l = _mm512_or_si512(l, _mm512_slli_epi16(hi, 4));
                        for (int k = 0; k < B; k++)
                            dot[k] = _mm512_dpbusd_epi32(dot[k], l, broadcast4(x[k * nb + b].q + j * 16 + i * 4));
                    }
                    __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                    for (int k = 0; k < B; k++) {
                        __m512i centered = _mm512_sub_epi32(dot[k], _mm512_set1_epi32(32 * x[k * nb + b].sums[j]));
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(centered, sc));
                    }
                }
                __m512 d = _mm512_loadu_ps(w.d);
                for (int k = 0; k < B; k++) {
                    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]), d);
                    acc[k] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[k * nb + b].d), acc[k]);
                }
            }
        }
        __mmask16 mask = valid >= 16 ? 0xffff : (1u << valid) - 1;
        for (int k = 0; k < B; k++)
            _mm512_mask_storeu_ps(out + (size_t)k * stride, mask, acc[k]);
    }
    void run_tile(int tile, const Q8Block *a, int T, int rows, float *y) const {
        if (direct && T == 1) {
            for (int r = tile * 16; r < std::min(rows, tile * 16 + 16); r++)
                y[r] = typ == 13 ? direct_q5(raw + (size_t)r * rawstride, a, nb)
                                 : direct_q6(raw + (size_t)r * rawstride, a, nb);
            return;
        }
        if (masks) {
            masks->run_tile(tile, a, T, rows, y);
            return;
        }
        if (bits) {
            bits->run_tile(tile, a, T, rows, y);
            return;
        }
        int i = 0, valid = std::min(rows - tile * 16, 16);
        static const int b = []() {
            const char *e = getenv("LM_TILE");
            return e ? atoi(e) : 4;
        }();
        if (b == 8) {
            for (; i + 7 < T; i += 8)
                mul_tile<8>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        } else if (b == 6) {
            for (; i + 5 < T; i += 6)
                mul_tile<6>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        }
        for (; i + 3 < T; i += 4)
            mul_tile<4>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        for (; i < T; i++)
            mul_tile<1>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
    }
#include "wide_rows.h"
    void matmul(const Q8Block *a, int T, int rows, float *y) const {
        parallel_tasks(tasks(T), T == 1, [&](size_t tile) { run_work((int)tile, a, T, rows, y); });
    }
};
} // namespace ace_native
