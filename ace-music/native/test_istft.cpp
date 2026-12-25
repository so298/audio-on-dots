// Pure numerical unit test, not a music-generation path.
#include <cstdlib>
#include <algorithm>
#include <random>
#include <vector>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdint>
#include "vendor/istft.h"
#include "istft_parallel.hpp"
int main() {
    using Clock = std::chrono::steady_clock;
    std::mt19937 g(42);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (int t : {1, 12, 37, 200, 400, 1532}) {
        ISTFT inv{};
        istft_init(&inv, 4096, 480);
        istft_set_frames(&inv, t);
        std::vector<float> s((size_t)t * 4096);
        for (auto &v : s)
            v = d(g);
        const int lo = t < 2 ? 0 : 103, hi = t * 480 - (t < 2 ? 0 : 37);
        std::vector<float> x(hi - lo), y(hi - lo);
        auto z = Clock::now();
        istft_run(inv, s.data(), lo, hi, x.data());
        double a = std::chrono::duration<double>(Clock::now() - z).count();
        z = Clock::now();
        istft_parallel(inv, s.data(), lo, hi, y.data());
        double b = std::chrono::duration<double>(Clock::now() - z).count();
        size_t mismatches = 0;
        float maxerr = 0;
        for (size_t j = 0; j < x.size(); j++) {
            mismatches += std::memcmp(&x[j], &y[j], 4) != 0;
            maxerr = std::max(maxerr, std::abs(x[j] - y[j]));
        }
        printf("frames=%d samples=%zu mismatches=%zu maxerr=%.9g serial=%.6fs parallel=%.6fs\n", t, x.size(),
               mismatches, maxerr, a, b);
        if (mismatches)
            return 1;
    }
}
