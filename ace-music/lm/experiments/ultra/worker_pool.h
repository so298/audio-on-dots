#pragma once
#include <atomic>
#include <algorithm>
#include <thread>
#include <vector>
#include <memory>
#include <cstdlib>
#include <cstddef>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace ace_native {

// SPSC dispatch: one calling thread and fixed workers; each gets a deterministic
// contiguous task interval, preserving operation and reduction order per row.
// No dynamic scheduling or per-dispatch allocation. Sleeping workers use futex;
// active workers spin only briefly, then park.
class WorkerPool {
    using Fn = void (*)(void *, size_t, size_t);
    struct alignas(64) Status {
        std::atomic<int> done{0};
    };
    int nth;
    std::vector<std::thread> workers;
    std::unique_ptr<Status[]> states;
    std::atomic<int> generation{0}, sleepers{0}, stopping{0};
    Fn fn = nullptr;
    void *job = nullptr;
    size_t n = 0;
    cpu_set_t allowed{};
    std::vector<int> cpus;
    bool pin = getenv("LM_POOL_PIN") != nullptr;
    void wake() {
        if (sleepers.load(std::memory_order_relaxed))
            syscall(SYS_futex, (int *)&generation, FUTEX_WAKE_PRIVATE, nth, nullptr, nullptr, 0);
    }
    void pin_worker(int tid) {
        if (!pin || cpus.size() < (size_t)nth)
            return;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpus[tid], &mask);
        sched_setaffinity(0, sizeof(mask), &mask);
    }
    void execute(int tid, int epoch) {
        fn(job, n * tid / nth, n * (tid + 1) / nth);
        states[tid].done.store(epoch, std::memory_order_release);
    }
    void loop(int tid) {
        pin_worker(tid);
        int seen = 0;
        while (!stopping.load(std::memory_order_acquire)) {
            int v = generation.load(std::memory_order_acquire);
            if (v != seen) {
                if (stopping.load(std::memory_order_acquire))
                    break;
                execute(tid, v);
                seen = v;
                continue;
            }
            int i = 0;
            for (; i < 8000; i++) {
                _mm_pause();
                v = generation.load(std::memory_order_acquire);
                if (v != seen)
                    break;
            }
            if (v == seen) {
                sleepers.fetch_add(1, std::memory_order_seq_cst);
                if (generation.load(std::memory_order_seq_cst) == seen &&
                    !stopping.load(std::memory_order_acquire))
                    syscall(SYS_futex, (int *)&generation, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
                sleepers.fetch_sub(1, std::memory_order_seq_cst);
            }
        }
    }

  public:
    explicit WorkerPool(int nt) : nth(nt), states(new Status[nt]) {
        sched_getaffinity(0, sizeof(allowed), &allowed);
        for (int c = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &allowed))
                cpus.push_back(c);
        for (int i = 1; i < nth; i++)
            workers.emplace_back([&, i]() { loop(i); });
        // Do not pin caller: later OpenMP prefill must still see its original affinity.
    }
    ~WorkerPool() {
        stopping.store(1, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_seq_cst);
        wake();
        for (auto &w : workers)
            w.join();
    }
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;
    template <class F> void run(size_t count, F &f) {
        if (nth == 1 || count < nth) {
            for (size_t i = 0; i < count; i++)
                f(i);
            return;
        }
        fn = [](void *p, size_t a, size_t b) {
            auto &g = *static_cast<F *>(p);
            for (size_t i = a; i < b; i++)
                g(i);
        };
        job = &f;
        n = count;
        int ep = generation.fetch_add(1, std::memory_order_seq_cst) + 1;
        wake();
        // Calling thread participates, not an extra ninth compute worker.
        fn(job, 0, n / nth);
        for (int i = 1; i < nth; i++)
            while (states[i].done.load(std::memory_order_acquire) != ep)
                _mm_pause();
    }
};
template <class F> inline void parallel_tasks(size_t n, bool fast, F f) {
    static const bool use = getenv("LM_POOL") != nullptr;
    if (use && fast && !omp_in_parallel()) {
        // Exactly one shared pool across all template instantiations.
        extern WorkerPool &native_pool();
        native_pool().run(n, f);
        return;
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        f(i);
}
inline WorkerPool &native_pool() {
    static WorkerPool pool(std::max(1, omp_get_max_threads()));
    return pool;
}
} // namespace ace_native
