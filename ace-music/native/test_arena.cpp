#include "tensor_arena.hpp"
#include <cassert>
#include <cstring>
int main() {
    auto &a = TensorArena::get();
    assert(a.enabled());
    void *p = a.allocate(4u << 20), *q = a.allocate(3u << 20), *r = a.allocate(5u << 20);
    memset(p, 1, 4u << 20);
    memset(q, 2, 3u << 20);
    memset(r, 3, 5u << 20);
    a.release(p, 4u << 20);
    a.release(q, 3u << 20);
    void *s = a.allocate(6u << 20);
    assert(s == p);
    memset(s, 7, 6u << 20);
    assert(((char *)r)[0] == 3);
    a.release(r, 5u << 20);
    a.release(s, 6u << 20);
    void *t = a.allocate(12u << 20);
    assert(t == p);
    a.release(t, 12u << 20);
    a.stats();
    puts("PASS coalescing, best-fit, live isolation");
}
