#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <omp.h>
// Compact a one-time-step phase-packed residual block in its original buffer.
// No cross-thread data races: each thread snapshots just the old-source row suffix
// which starts before another thread's output but ends after its write boundary.
static void compact_phase(float *main, const float *skip, int t, int f, int c, int sf, int old_f, bool parallel) {
    if (t < 1 || f < 1 || c < 1 || sf < 1 || old_f < 1)
        throw std::invalid_argument("phase layout");
    const int of = f * sf, shift = sf / 2;
    const size_t olds = (size_t)old_f * sf * c, news = (size_t)of * c;
    if (olds < (size_t)(shift + of) * c)
        throw std::invalid_argument("phase width");
    if (parallel) {
#pragma omp parallel
        {
            const int n = omp_get_num_threads(), id = omp_get_thread_num();
            const int a = (int)((int64_t)t * id / n), b = (int)((int64_t)t * (id + 1) / n);
            int saved = b;
            if (b < t && a < b) {
                const size_t edge = (size_t)b * news;
                while (saved > a && (size_t)(saved - 1) * olds + shift * c + news > edge)
                    --saved;
            }
            std::vector<float> snapshot((size_t)(b - saved) * news);
            for (int r = saved; r < b; r++)
                std::memcpy(snapshot.data() + (size_t)(r - saved) * news, main + (size_t)r * olds + shift * c,
                            news * 4);
#pragma omp barrier
            for (int r = a; r < b; r++) {
                const float *m = r >= saved ? snapshot.data() + (size_t)(r - saved) * news
                                            : main + (size_t)r * olds + shift * c;
                float *dst = main + (size_t)r * news;
                for (int j = 0; j < of; j++) {
                    const float *k = skip + ((size_t)r * f + j / sf) * c;
                    const float *x = m + (size_t)j * c;
                    float *y = dst + (size_t)j * c;
// All nonzero displacements are multiples of c, so different
// SIMD channel lanes of the same pixel don't overlap.
#pragma omp simd
                    for (int i = 0; i < c; i++)
                        y[i] = x[i] + k[i];
                }
            }
        }
    } else {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < t; r++) {
            float *m = main + (size_t)r * olds + shift * c;
            for (int j = 0; j < of; j++) {
                const float *k = skip + ((size_t)r * f + j / sf) * c;
                float *y = m + (size_t)j * c;
#pragma omp simd
                for (int i = 0; i < c; i++)
                    y[i] = y[i] + k[i];
            }
        }
        for (int r = 0; r < t; r++)
            std::memmove(main + (size_t)r * news, main + (size_t)r * olds + shift * c, news * 4);
    }
}
