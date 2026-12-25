#pragma once
#include <sys/mman.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <mutex>
#include <vector>
#include <limits>
#include <fstream>
#include <string>
// Process-local anonymous arena for write-before-read activation tensors.
// Unlike size-class caching, all adjacent free ranges can coalesce, so the same
// physical pages serve differently shaped tensors over the graph's lifetime.
// Virtual cap is not a hard RSS cap: fallback to normal allocation on exhaustion.
class TensorArena {
    struct Span {
        size_t a, n;
    };
    static constexpr size_t page = 4096, minimum = 1u << 20, huge = 2u << 20;
    void *base_ = nullptr;
    size_t cap = 0, live = 0, peak = 0, high = 0, used = 0, reused = 0, hits = 0, miss = 0, lost = 0;
    std::vector<Span> free_;
    std::mutex mutex_;

  public:
    TensorArena() {
        const char *q = std::getenv("NATIVE_ARENA_MIB");
        if (!q)
            return;
        cap = (size_t)std::clamp(std::atoll(q), 0LL, 8192LL) * minimum;
        if (!cap)
            return;
        cap = (cap + huge - 1) / huge * huge;
        void *p = mmap(nullptr, cap + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            cap = 0;
            return;
        }
        uintptr_t a = (uintptr_t)p, b = (a + huge - 1) / huge * huge;
        if (b > a)
            munmap((void *)a, b - a);
        if (a + cap + huge > b + cap)
            munmap((void *)(b + cap), a + cap + huge - (b + cap));
        base_ = (void *)b;
        try {
            free_.reserve(4096);
            free_.push_back({0, cap});
        } catch (...) {
            munmap(base_, cap);
            base_ = nullptr;
            cap = 0;
            return;
        }
        const char *h = std::getenv("NATIVE_ARENA_HUGE");
        if (h && std::atoi(h) == 1) {
            int rc = madvise(base_, cap, MADV_HUGEPAGE);
            std::fprintf(stderr, "arena huge advice status=%d\n", rc);
        }
    }
    ~TensorArena() {
        if (base_)
            munmap(base_, cap);
    }
    static TensorArena &get() {
        static TensorArena a;
        return a;
    }
    bool enabled() const { return cap != 0; }
    void *allocate(size_t bytes) {
        if (!cap || bytes < minimum)
            return ::operator new(bytes);
        if (bytes > std::numeric_limits<size_t>::max() - page)
            throw std::bad_alloc();
        const size_t n = (bytes + page - 1) / page * page;
        std::lock_guard<std::mutex> lock(mutex_);
        // Best fit prevents small allocations from carving a large free block
        // unnecessarily. Break ties by lowest address.
        auto best = free_.end();
        for (auto i = free_.begin(); i != free_.end(); ++i)
            if (i->n >= n && (best == free_.end() || i->n < best->n))
                best = i;
        if (best == free_.end()) {
            ++miss;
            return ::operator new(bytes);
        }
        size_t a = best->a;
        if (best->n == n)
            free_.erase(best);
        else {
            best->a += n;
            best->n -= n;
        }
        if (a < high)
            reused += std::min(n, high - a);
        ++hits;
        used += n;
        live += n;
        peak = std::max(peak, live);
        high = std::max(high, a + n);
        return (char *)base_ + a;
    }
    void release(void *p, size_t bytes) noexcept {
        uintptr_t a = (uintptr_t)p, b = (uintptr_t)base_;
        if (!base_ || a < b || a >= b + cap) {
            ::operator delete(p);
            return;
        }
        const size_t off = a - b, n = (bytes + page - 1) / page * page;
        std::lock_guard<std::mutex> lock(mutex_);
        if (off % page || off + n > cap || live < n)
            std::terminate();
        live -= n;
        auto i =
            std::lower_bound(free_.begin(), free_.end(), off, [](const Span &s, size_t v) { return s.a < v; });
        if (i != free_.begin()) {
            auto prev = i - 1;
            if (prev->a + prev->n > off)
                std::terminate();
            if (prev->a + prev->n == off) {
                prev->n += n;
                if (i != free_.end()) {
                    if (prev->a + prev->n > i->a)
                        std::terminate();
                    if (prev->a + prev->n == i->a) {
                        prev->n += i->n;
                        free_.erase(i);
                    }
                }
                return;
            }
        }
        if (i != free_.end()) {
            if (off + n > i->a)
                std::terminate();
            if (off + n == i->a) {
                i->a = off;
                i->n += n;
                return;
            }
        }
        try {
            free_.insert(i, {off, n});
        } catch (...) {
            lost += n;
        }
    }
    void stats() const {
        if (cap)
            std::fprintf(stderr,
                         "tensor_arena capacity_mib=%.2f highwater_mib=%.2f peak_live_mib=%.2f "
                         "total_assigned_mib=%.2f reused_mib=%.2f allocations=%zu overflow=%zu lost_bytes=%zu\n",
                         double(cap) / minimum, double(high) / minimum, double(peak) / minimum,
                         double(used) / minimum, double(reused) / minimum, hits, miss, lost);
        if (cap) {
            std::ifstream f("/proc/self/smaps_rollup");
            std::string row;
            while (std::getline(f, row))
                if (row.rfind("AnonHugePages:", 0) == 0)
                    std::fprintf(stderr, "arena process %s\n", row.c_str());
        }
    }
};
