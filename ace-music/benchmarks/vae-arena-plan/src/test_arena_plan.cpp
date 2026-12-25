#include "tensor_arena.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
int main(int argc, char **argv) {
    constexpr size_t M = 1u << 20;
    assert(argc == 3);
    // No model/data. Test allocated offsets, page alignment, preservation of
    // concurrently live storage, and subsequent full free-range coalescing.
    const std::string mode = argv[1];
    setenv("NATIVE_ARENA_MIB", "16", 1);
    setenv("NATIVE_ARENA_PLAN_FILE", argv[2], 1);
    auto &a = TensorArena::get();
    auto *p = (unsigned char *)a.allocate(2 * M), *q = (unsigned char *)a.allocate(2 * M);
    uintptr_t pi = (uintptr_t)p, qi = (uintptr_t)q;
    assert(pi % 4096 == 0 && qi % 4096 == 0);
    assert(pi + 2 * M <= qi || qi + 2 * M <= pi);
    const bool valid_prefix = mode == "overlap" || mode == "size" || mode == "valid";
    if (valid_prefix)
        assert(pi == qi + 2 * M);
    else
        assert(qi == pi + 2 * M);
    for (size_t k = 0; k < 2 * M; k += 4096) {
        p[k] = 39;
        q[k] = 64;
    }
    a.release(q, 2 * M);
    auto *r = (unsigned char *)a.allocate(M);
    uintptr_t ri = (uintptr_t)r;
    assert(ri % 4096 == 0);
    assert(ri + M <= pi || pi + 2 * M <= ri);
    if (mode == "valid")
        assert(ri == qi + M);
    for (size_t k = 0; k < M; k += 4096)
        r[k] = 91;
    for (size_t k = 0; k < 2 * M; k += 4096)
        assert(p[k] == 39);
    a.release(r, M);
    a.release(p, 2 * M);
    void *whole = a.allocate(16 * M);
    assert((uintptr_t)whole == std::min(pi, qi));
    a.release(whole, 16 * M);
    a.stats();
    std::cout << "PASS " << mode
              << ": checked planned split/overlap/alignment/size/invalid fallback and full coalescing\n";
}
