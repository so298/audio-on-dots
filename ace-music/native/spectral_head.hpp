// ACE-Music Flash spectral output head. Experimental, strict float32 arithmetic.
// Include after Tensor. Only AVX-512 fast build.
#pragma once

// A span of adjacent output frequencies shares each pair of 16-channel weight
// vectors. Accumulate channels in SIMD lanes and reduce once per output.
template <int N, bool edge>
static inline void spectral_span(const Tensor &x, Tensor &y, int t, int f, const float *w, const float *bias) {
    __m512 a[N], b[N];
    for (int i = 0; i < N; i++) {
        a[i] = _mm512_setzero_ps();
        b[i] = _mm512_setzero_ps();
    }
    for (int kt = 0; kt < 7; kt++) {
        int it = t + kt - 3;
        if (it < 0 || it >= x.t)
            continue;
        for (int kf = 0; kf < 7; kf++) {
            const float *u = w + (kt * 7 + kf) * 128;
            for (int c = 0; c < 128; c += 16) {
                __m512 w0 = _mm512_loadu_ps(u + c), w1 = _mm512_loadu_ps(u + 49 * 128 + c);
#pragma GCC unroll 8
                for (int i = 0; i < N; i++) {
                    int f0 = f + i + kf - 3;
                    if (edge && (f0 < 0 || f0 >= x.f))
                        continue;
                    __m512 v = _mm512_loadu_ps(x.row(it, f0) + c);
                    a[i] = _mm512_fmadd_ps(v, w0, a[i]);
                    b[i] = _mm512_fmadd_ps(v, w1, b[i]);
                }
            }
        }
    }
    for (int i = 0; i < N; i++)
        if (f + i < x.f) {
            float *o = y.row(t, f + i);
            o[0] = _mm512_reduce_add_ps(a[i]) + bias[0];
            o[1] = _mm512_reduce_add_ps(b[i]) + bias[1];
        }
}
static Tensor spectral(const Tensor &x, const W &weights, const W &bias) {
    if (weights.dim != vector<int>({128, 7, 7, 2}) || x.c != 128 || bias.dim != vector<int>({2}))
        throw runtime_error("unexpected spectrum-head shape");
    const int K = 128 * 49;
    V w(2 * K);
    for (int i = 0; i < 2 * K; i++)
        w[i] = (float)(_Float16)weights.ptr[i];
    Tensor y(x.t, x.f, 2);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < x.t; t++)
        for (int f = 0; f < x.f; f += 8) {
            if (f >= 3 && f + 8 + 3 <= x.f)
                spectral_span<8, false>(x, y, t, f, w.data(), bias.ptr);
            else
                spectral_span<8, true>(x, y, t, f, w.data(), bias.ptr);
        }
    return y;
}
