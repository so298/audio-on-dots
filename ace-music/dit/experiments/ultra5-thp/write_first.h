#pragma once
#include <memory>
#include <cstdlib>
#include <new>
#include <utility>
namespace ace_native {
// Opt-in no-fill for buffers for which every element is overwritten by worker
// computations. State, masked/padding lanes and accumulators still zeroed.
template <typename T> struct WriteFirst : std::allocator<T> {
    using value_type = T;
    WriteFirst() = default;
    template <typename U> WriteFirst(const WriteFirst<U> &) {}
    template <class U> struct rebind {
        using other = WriteFirst<U>;
    };
    template <class U> void construct(U *p) {
        static const bool noinit = getenv("DIT_NOZERO") != nullptr;
        if (noinit)
            ::new ((void *)p) U;
        else
            ::new ((void *)p) U();
    }
    template <class U, class... A> void construct(U *p, A &&...a) { ::new ((void *)p) U(std::forward<A>(a)...); }
};
} // namespace ace_native
