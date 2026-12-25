#pragma once
// Included inside Packed after Block5x16/Block6x16 definition and broadcast4.
// Multiple independent output-channel tiles share activation loads and pipeline
// independent VNNI accumulators. All per-group integer sums and per-block FP32
// accumulation retain the existing arithmetic/order.
template <int R, bool Q5> void wide_rows(int tile, const Q8Block *x, float *out, int rows) const {
    __m512 a[R];
    for (auto &z : a)
        z = _mm512_setzero_ps();
    static const bool pf = getenv("LM_PREFETCH") != nullptr;
    const __m512i zero = _mm512_setzero_si512(), m4 = _mm512_set1_epi8(15), m3 = _mm512_set1_epi8(3);
    for (int b = 0; b < nb; b++) {
        __m512i sum[R], corr[R];
        for (int r = 0; r < R; r++)
            sum[r] = corr[r] = zero;
        if constexpr (Q5) {
            const Block5x16 *w[R];
            for (int r = 0; r < R; r++) {
                w[r] = &p5[(size_t)(tile + r) * nb + b];
                if (pf && b + 1 < nb) {
                    auto *p = (const char *)(w[r] + 1);
                    for (int i = 0; i < 8; i++)
                        _mm_prefetch(p + 64 * i, _MM_HINT_T0);
                }
            }
            for (int j = 0; j < 8; j++) {
                __m512i d[R];
                for (auto &v : d)
                    v = zero;
                __m512i mask = _mm512_set1_epi8((int8_t)(1 << j));
#pragma GCC unroll 4
                for (int i = 0; i < 8; i++) {
                    __m512i v = broadcast4(x[b].q + j * 32 + i * 4);
#pragma GCC unroll 4
                    for (int r = 0; r < R; r++) {
                        __m512i low = _mm512_load_si512(w[r]->low[j / 2 * 8 + i]),
                                high = _mm512_load_si512(w[r]->high[i]);
                        if (j % 2)
                            low = _mm512_srli_epi16(low, 4);
                        low = _mm512_and_si512(low, m4);
                        __mmask64 hm = _mm512_test_epi8_mask(high, mask);
                        low = _mm512_mask_add_epi8(low, hm, low, _mm512_set1_epi8(16));
                        d[r] = _mm512_dpbusd_epi32(d[r], low, v);
                    }
                }
                __m512i qs = _mm512_set1_epi32(x[b].sums[j * 2] + x[b].sums[j * 2 + 1]);
#pragma GCC unroll 4
                for (int r = 0; r < R; r++) {
                    auto sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w[r]->sc[j]));
                    auto mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w[r]->mn[j]));
                    sum[r] = _mm512_add_epi32(sum[r], _mm512_mullo_epi32(d[r], sc));
                    corr[r] = _mm512_add_epi32(corr[r], _mm512_mullo_epi32(mn, qs));
                }
            }
#pragma GCC unroll 4
            for (int r = 0; r < R; r++) {
                __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[r]), _mm512_loadu_ps(w[r]->d));
                v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[r]), _mm512_loadu_ps(w[r]->dm), v);
                a[r] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[b].d), a[r]);
            }
        } else {
            const Block6x16 *w[R];
            for (int r = 0; r < R; r++)
                w[r] = &p6[(size_t)(tile + r) * nb + b];
            for (int j = 0; j < 16; j++) {
                int group = j / 2;
                __m512i dot[R];
                for (auto &v : dot)
                    v = zero;
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    int h = (j % 2) * 4 + i;
                    __m512i v = broadcast4(x[b].q + j * 16 + i * 4);
#pragma GCC unroll 4
                    for (int r = 0; r < R; r++) {
                        auto low = _mm512_load_si512(w[r]->low[(group / 4 * 2 + group % 2) * 8 + h]);
                        if (group % 4 >= 2)
                            low = _mm512_srli_epi16(low, 4);
                        low = _mm512_and_si512(low, m4);
                        auto hi = _mm512_load_si512(w[r]->high[group / 4 * 8 + h]);
                        hi = _mm512_and_si512(_mm512_srli_epi16(hi, 2 * (group % 4)), m3);
                        low = _mm512_or_si512(low, _mm512_slli_epi16(hi, 4));
                        dot[r] = _mm512_dpbusd_epi32(dot[r], low, v);
                    }
                }
                __m512i qs = _mm512_set1_epi32(32 * x[b].sums[j]);
#pragma GCC unroll 4
                for (int r = 0; r < R; r++) {
                    auto sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)w[r]->sc[j]));
                    sum[r] = _mm512_add_epi32(sum[r], _mm512_mullo_epi32(_mm512_sub_epi32(dot[r], qs), sc));
                }
            }
#pragma GCC unroll 4
            for (int r = 0; r < R; r++) {
                __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[r]), _mm512_loadu_ps(w[r]->d));
                a[r] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[b].d), a[r]);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        int left = rows - (tile + r) * 16;
        __mmask16 m = left >= 16 ? 0xffff : (1u << left) - 1;
        _mm512_mask_storeu_ps(out + (tile + r) * 16, m, a[r]);
    }
}
int work_width(int T) const {
    if (T != 1 || bits || masks || direct)
        return 1;
    static const int ww = []() {
        auto *p = getenv("LM_WIDE_ROWS");
        int n = p ? atoi(p) : 1;
        return n == 2 || n == 4 ? n : 1;
    }();
    return ww;
}
int tasks(int T) const {
    int width = work_width(T);
    return (nt + width - 1) / width;
}
void run_work(int task, const Q8Block *a, int T, int rows, float *y) const {
    int width = work_width(T), tile = task * width;
    int remain = std::min(nt - tile, width);
    if (remain == 4) {
        if (typ == 13)
            wide_rows<4, true>(tile, a, y, rows);
        else
            wide_rows<4, false>(tile, a, y, rows);
        return;
    }
    if (remain >= 2) {
        if (typ == 13)
            wide_rows<2, true>(tile, a, y, rows);
        else
            wide_rows<2, false>(tile, a, y, rows);
        tile += 2;
        remain -= 2;
    }
    if (remain == 1)
        run_tile(tile, a, T, rows, y);
}
