#pragma once
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <new>
#include <mutex>
#include <vector>
#include <cstddef>
#include <limits>
// Optional process-local caching allocator for large, write-before-read tensors.
// A global live+idle soft cap evicts cached storage before new allocations.
// Allocation is always permitted if the *live* graph alone exceeds that cap;
// this is not an OOM safety mechanism or a hard RSS limit.
class TensorPool {
    struct Slot {
        void *p;
        size_t cap;
    };
    static constexpr size_t minimum = 1u << 20, quantum = 1u << 20;
    std::vector<Slot> live, idle; // idle ordered by most recently freed
    std::mutex mutex_;
    static size_t env_mib(const char *key, size_t fallback) {
        if (const char *mode = std::getenv(key)) {
            auto x = std::atoll(mode);
            return size_t(std::clamp(x, 0LL, 8192LL)) * minimum;
        }
        return fallback * minimum;
    }
    const size_t idle_cap = env_mib("NATIVE_POOL_MIB", 0), soft_total = env_mib("NATIVE_POOL_TOTAL_MIB", 0);
    size_t live_bytes = 0, idle_bytes = 0, peak_live = 0, peak_idle = 0, peak_total = 0, hits = 0, miss = 0,
           reused = 0, allocated = 0;
    void evict_first() {
        Slot s = idle.front();
        idle.erase(idle.begin());
        idle_bytes -= s.cap;
        std::free(s.p);
    }
    void update() {
        peak_live = std::max(peak_live, live_bytes);
        peak_idle = std::max(peak_idle, idle_bytes);
        peak_total = std::max(peak_total, live_bytes + idle_bytes);
    }

  public:
    static TensorPool &get() {
        static TensorPool p;
        return p;
    }
    ~TensorPool() {
        for (auto &s : idle)
            std::free(s.p);
    }
    void *allocate(size_t n) {
        if (!idle_cap || n < minimum)
            return ::operator new(n);
        if (n > std::numeric_limits<size_t>::max() - quantum)
            throw std::bad_alloc();
        const size_t cap = (n + quantum - 1) / quantum * quantum;
        std::lock_guard<std::mutex> lock(mutex_);
        size_t best = idle.size();
        for (size_t i = 0; i < idle.size(); i++)
            if (idle[i].cap >= cap && idle[i].cap <= cap + cap / 4 + quantum &&
                (best == idle.size() || idle[i].cap < idle[best].cap))
                best = i;
        if (best != idle.size()) {
            Slot s = idle[best];
            idle.erase(idle.begin() + best);
            idle_bytes -= s.cap;
            try {
                live.push_back(s);
            } catch (...) {
                std::free(s.p);
                throw;
            }
            live_bytes += s.cap;
            ++hits;
            reused += n;
            update();
            return s.p;
        }
        while (soft_total && !idle.empty() && live_bytes + idle_bytes + cap > soft_total)
            evict_first();
        void *p = std::aligned_alloc(64, cap);
        if (!p)
            throw std::bad_alloc();
        try {
            live.push_back({p, cap});
        } catch (...) {
            std::free(p);
            throw;
        }
        live_bytes += cap;
        allocated += cap;
        ++miss;
        update();
        return p;
    }
    void release(void *p, size_t n) noexcept {
        if (!idle_cap || n < minimum) {
            ::operator delete(p);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto at = std::find_if(live.begin(), live.end(), [=](const Slot &s) { return s.p == p; });
        if (at == live.end())
            std::terminate();
        Slot s = *at;
        live.erase(at);
        live_bytes -= s.cap;
        if (s.cap > idle_cap || (soft_total && live_bytes + s.cap > soft_total)) {
            std::free(p);
            return;
        }
        while (!idle.empty() &&
               (idle_bytes + s.cap > idle_cap || (soft_total && live_bytes + idle_bytes + s.cap > soft_total)))
            evict_first();
        // Allocator deallocation must be noexcept. If bookkeeping allocation
        // fails, simply return this slot to the system rather than cache it.
        try {
            idle.push_back(s);
            idle_bytes += s.cap;
            update();
        } catch (...) {
            std::free(p);
        }
    }
    void stats() const {
        if (idle_cap)
            std::fprintf(stderr,
                         "tensor_pool hits=%zu misses=%zu reused_mib=%.2f allocated_mib=%.2f peak_live_mib=%.2f "
                         "peak_idle_mib=%.2f peak_total_mib=%.2f idle_cap_mib=%.2f soft_total_mib=%.2f\n",
                         hits, miss, double(reused) / minimum, double(allocated) / minimum,
                         double(peak_live) / minimum, double(peak_idle) / minimum, double(peak_total) / minimum,
                         double(idle_cap) / minimum, double(soft_total) / minimum);
    }
};
