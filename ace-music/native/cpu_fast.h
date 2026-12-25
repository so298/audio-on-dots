// Optional Linux/glibc x86-64 optimized leaf; baseline does not require this header.
#pragma once
#include <immintrin.h>
#include <memory>
#include <new>
#include <utility>
#include <cmath>
// GNU vector ABI, 16 lanes; libmvec selects its AVX-512 sinf implementation.
extern "C" __m512 _ZGVeN16v_sinf(__m512);
inline void snake16(float *dst, int len, const float *alpha, const float *beta, bool perChannel) {
    int c = 0;
    __m512 a0 = _mm512_set1_ps(*alpha), b0 = _mm512_set1_ps(*beta);
    for (; c + 15 < len; c += 16) {
        __m512 v = _mm512_loadu_ps(dst + c);
        __m512 a = perChannel ? _mm512_loadu_ps(alpha + c) : a0, b = perChannel ? _mm512_loadu_ps(beta + c) : b0;
        __m512 sv = _ZGVeN16v_sinf(_mm512_mul_ps(a, v));
        _mm512_storeu_ps(dst + c, _mm512_fmadd_ps(_mm512_mul_ps(sv, sv), b, v));
    }
    for (; c < len; c++) {
        int i = perChannel ? c : 0;
        float s = std::sin(dst[c] * alpha[i]);
        dst[c] += s * s * beta[i];
    }
}
#include "tensor_pool.hpp"
#include "tensor_arena.hpp"
// Every Tensor element is assigned before read. Omit redundant serial zero-fills of
// large activation buffers; oneDNN or an OpenMP loop first-touches the destination.
template <typename T> struct WriteFirst : std::allocator<T> {
    using value_type = T;
    WriteFirst() = default;
    T *allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        return static_cast<T *>(TensorArena::get().enabled() ? TensorArena::get().allocate(n * sizeof(T))
                                                             : TensorPool::get().allocate(n * sizeof(T)));
    }
    void deallocate(T *p, size_t n) noexcept {
        if (TensorArena::get().enabled())
            TensorArena::get().release(p, n * sizeof(T));
        else
            TensorPool::get().release(p, n * sizeof(T));
    }
    template <typename U> WriteFirst(const WriteFirst<U> &) {}
    template <class U> struct rebind {
        using other = WriteFirst<U>;
    };
    template <class U> void construct(U *p) { ::new ((void *)p) U; }
    template <class U, class... A> void construct(U *p, A &&...a) { ::new ((void *)p) U(std::forward<A>(a)...); }
};
