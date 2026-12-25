#include <immintrin.h>
#include <sys/mman.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstdint>
double time_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main() {
    size_t n = size_t(1536) * 1024 * 1024 / 64;
    auto *ptr = (__m512i *)mmap(nullptr, n * 64, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED)
        return 1;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        _mm512_store_si512(ptr + i, _mm512_set1_epi64(i));
    for (int iter = 0; iter < 5; iter++) {
        double t = time_s();
        uint64_t check = 0;
#pragma omp parallel reduction(+ : check)
        {
            int id = omp_get_thread_num(), nth = omp_get_num_threads();
            size_t a = n * id / nth, b = n * (id + 1) / nth;
            __m512i x[4] = {};
            size_t i = a;
            for (; i + 3 < b; i += 4) {
                for (int j = 0; j < 4; j++)
                    x[j] = _mm512_add_epi64(x[j], _mm512_load_si512(ptr + i + j));
            }
            for (; i < b; i++)
                x[0] = _mm512_add_epi64(x[0], _mm512_load_si512(ptr + i));
            check += (uint64_t)_mm512_reduce_add_epi64(
                _mm512_add_epi64(_mm512_add_epi64(x[0], x[1]), _mm512_add_epi64(x[2], x[3])));
        }
        double wall = time_s() - t;
        printf("threads=%d read=%zu bytes wall=%.6f bandwidth=%.3f GB/s checksum=%llu\n", omp_get_max_threads(),
               n * 64, wall, n * 64 / 1e9 / wall, (unsigned long long)check);
    }
    munmap(ptr, n * 64);
}
