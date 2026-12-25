#include "compact_phase.hpp"
#include <cstdio>
#include <random>
int main() {
    int count = 0;
    std::mt19937 g(7);
    std::uniform_real_distribution<float> d(-2, 2);
    for (int nth : {1, 2, 4, 8}) {
        omp_set_num_threads(nth);
        for (int t : {1, 3, 7, 19, 64, 127})
            for (int f : {1, 5, 8, 23, 128})
                for (int c : {1, 16, 128})
                    for (int sf : {1, 2, 4}) {
                        int oldf = f + (sf > 1), of = f * sf;
                        std::vector<float> m((size_t)t * oldf * sf * c), k((size_t)t * f * c),
                            want((size_t)t * of * c);
                        for (auto &v : m)
                            v = d(g);
                        for (auto &v : k)
                            v = d(g);
                        for (int r = 0; r < t; r++)
                            for (int j = 0; j < of; j++)
                                for (int i = 0; i < c; i++)
                                    want[((size_t)r * of + j) * c + i] =
                                        m[((size_t)r * oldf * sf + j + sf / 2) * c + i] +
                                        k[((size_t)r * f + j / sf) * c + i];
                        auto p = m;
                        compact_phase(m.data(), k.data(), t, f, c, sf, oldf, true);
                        compact_phase(p.data(), k.data(), t, f, c, sf, oldf, false);
                        if (std::memcmp(m.data(), want.data(), want.size() * sizeof(float)) ||
                            std::memcmp(p.data(), want.data(), want.size() * sizeof(float)))
                            return 1;
                        count++;
                    }
    }
    printf("PASS %d shape/thread cases; both compaction modes bitwise equal to disjoint reference\n", count);
}
