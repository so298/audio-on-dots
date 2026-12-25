// ACE-Music Flash spectral output head. Experimental, strict float32 arithmetic.
// Include after Tensor. Only AVX-512 fast build.
#pragma once

// A span of adjacent output frequencies shares each pair of 16-channel weight
// vectors. Accumulate channels in SIMD lanes and reduce once per output.
static inline __m512 spectral_load(const Tensor &x, int t, int f, int c) {
    return _mm512_loadu_ps(x.row(t, f) + c);
}
// The final block's frequency stride is two. The output lane at f comes
// from packed phase pixel f+1, and its nearest skip pixel is floor(f/2).
struct PhaseHeadInput {
    const Tensor &main, &skip;
    const int t, f, c;
    PhaseHeadInput(const Tensor &m, const Tensor &k) : main(m), skip(k), t(k.t), f(k.f * 2), c(k.c) {
        if (c != 128 || main.c != 2 * c || main.t != t || main.f != skip.f + 1)
            throw runtime_error("unexpected fused head layout");
    }
};
static inline __m512 spectral_load(const PhaseHeadInput &x, int t, int f, int c) {
    const float *a = x.main.row(t, 0) + (size_t)(f + 1) * 128 + c;
    const float *b = x.skip.row(t, f / 2) + c;
    // Round the residual addition to F32 before the corresponding head FMA.
    return _mm512_add_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
}
struct PhaseHeadView {
    const Tensor &main;
    const int t, f, c;
    PhaseHeadView(const Tensor &m) : main(m), t(m.t), f((m.f - 1) * 2), c(m.c / 2) {
        if (c != 128 || f < 1)
            throw runtime_error("phase head view");
    }
};
static inline __m512 spectral_load(const PhaseHeadView &x, int t, int f, int c) {
    return _mm512_loadu_ps(x.main.row(t, 0) + (size_t)(f + 1) * 128 + c);
}
template <int N, bool edge, class Input>
static inline void spectral_span(const Input &x, Tensor &y, int t, int f, const float *w, const float *bias) {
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
                    __m512 v = spectral_load(x, it, f0, c);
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
template <class Input> static Tensor spectral(const Input &x, const W &weights, const W &bias) {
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
