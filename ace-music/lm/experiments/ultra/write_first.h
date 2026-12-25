#pragma once
#include <memory>
#include <cstdlib>
#include <new>
#include <utility>
#include <sys/mman.h>
#include <cstdint>
#include <cstdio>
namespace ace_native {
// Opt-in no-fill for buffers for which every element is overwritten by worker
// computations. State, masked/padding lanes and accumulators still zeroed.
template <typename T> struct WriteFirst : std::allocator<T> {
    using value_type = T;
    WriteFirst() = default;
    template <typename U> WriteFirst(const WriteFirst<U> &) {}
    static bool huge(size_t n) {
        static bool enabled = getenv("LM_HUGE") != nullptr;
        return enabled && sizeof(T) >= 512 && n * sizeof(T) >= 2u * 1024 * 1024;
    }
    static size_t region(size_t n) {
        const size_t a = 2u * 1024 * 1024;
        return (n * sizeof(T) + a - 1) / a * a;
    }
    T *allocate(size_t n) {
        if (!huge(n))
            return std::allocator<T>::allocate(n);
        constexpr size_t a = 2u * 1024 * 1024;
        size_t len = region(n);
        void *raw = mmap(nullptr, len + a, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED)
            throw std::bad_alloc();
        uintptr_t base = (uintptr_t)raw, al = (base + a - 1) & ~(a - 1);
        size_t head = al - base, tail = a - head;
        if (head)
            munmap(raw, head);
        if (tail)
            munmap((void *)(al + len), tail);
        if (madvise((void *)al, len, MADV_HUGEPAGE) != 0 && getenv("LM_HUGE_VERBOSE"))
            perror("MADV_HUGEPAGE");
        return (T *)al;
    }
    void deallocate(T *p, size_t n) {
        if (huge(n))
            munmap(p, region(n));
        else
            std::allocator<T>::deallocate(p, n);
    }

    template <class U> struct rebind {
        using other = WriteFirst<U>;
    };
    template <class U> void construct(U *p) {
        static const bool noinit = getenv("LM_NOZERO") != nullptr;
        if (noinit)
            ::new ((void *)p) U;
        else
            ::new ((void *)p) U();
    }
    template <class U, class... A> void construct(U *p, A &&...a) { ::new ((void *)p) U(std::forward<A>(a)...); }
};
} // namespace ace_native
