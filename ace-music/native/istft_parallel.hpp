#pragma once
// Adapted frame-FFT arithmetic from vendor/istft.h (see bundled upstream MIT
// and ACE-Music Apache-2.0 notices). Parallel scheduling only, no new transform.
// Frames are independent. Overlap-add is partitioned by output sample range,
// not by contributing frames, so every sample retains ascending-frame summation.
#include <algorithm>
#include <vector>
#include <omp.h>
static void istft_parallel(const ISTFT &s, const float *spectrum, int begin, int end, float *out) {
    const int n = s.fft_size, half = n / 2, frames = s.frames, hop = s.hop;
    const float *real = spectrum;
    const float *imag = spectrum + (size_t)half * frames;
    std::vector<float> time((size_t)n * frames);
#pragma omp parallel
    {
        std::vector<float> zr(half), zi(half);
#pragma omp for schedule(static)
        for (int t = 0; t < frames; t++) {
            const float *re = real + (size_t)t * half;
            const float *im = imag + (size_t)t * half;
            // Z[k] = (X[k] + conj(X[half - k])) + i * (X[k] - conj(X[half - k])) * twist[k]
            // The imaginary part of bin 0 is ignored and the Nyquist bin X[half] is zero.
            zr[0] = re[0];
            zi[0] = re[0];
            for (int k = 1; k < half; k++) {
                const float ar = re[k] + re[half - k], ai = im[k] - im[half - k];
                const float dr = re[k] - re[half - k], di = im[k] + im[half - k];
                const int r = s.reversed[k];
                zr[r] = ar - (dr * s.twist_im[k] + di * s.twist_re[k]);
                zi[r] = ai + (dr * s.twist_re[k] - di * s.twist_im[k]);
            }
            // Inverse FFT without the 1 / half factor (radix 2, decimation in time)
            for (int h = 1; h < half; h *= 2) {
                const float *wr = s.stage_re.data() + h - 1;
                const float *wi = s.stage_im.data() + h - 1;
                for (int start = 0; start < half; start += 2 * h) {
                    float *ar = zr.data() + start, *ai = zi.data() + start;
                    float *br = ar + h, *bi = ai + h;
                    for (int j = 0; j < h; j++) {
                        const float tr = br[j] * wr[j] - bi[j] * wi[j];
                        const float ti = br[j] * wi[j] + bi[j] * wr[j];
                        br[j] = ar[j] - tr;
                        bi[j] = ai[j] - ti;
                        ar[j] += tr;
                        ai[j] += ti;
                    }
                }
            }

            float *dst = time.data() + (size_t)t * n;
#pragma omp simd
            for (int i = 0; i < half; i++) {
                dst[2 * i] = zr[i];
                dst[2 * i + 1] = zi[i];
            }
        }
        // Distinct blocks have no sharing of output samples. The same original
        // window multiplication and addition order is used within each block.
        constexpr int B = 8192;
#pragma omp for schedule(static)
        for (int block = begin; block < end; block += B) {
            const int r = std::min(block + B, end), lo = block + half, hi = r + half;
            float *dst = out + block - begin;
            std::fill(dst, dst + (r - block), 0.f);
            const int t0 = std::max(0, (std::max(0, lo - n + 1) + hop - 1) / hop),
                      t1 = std::min(frames - 1, (hi - 1) / hop);
            for (int t = t0; t <= t1; t++) {
                int a = std::max(lo, t * hop), b = std::min(hi, t * hop + n);
                const float *ft = time.data() + (size_t)t * n;
#pragma omp simd
                for (int i = a; i < b; i++)
                    dst[i - lo] += ft[i - t * hop] * s.window[i - t * hop];
            }
#pragma omp simd
            for (int i = block; i < r; i++)
                out[i - begin] *= s.inverse_envelope[i];
        }
    }
}
