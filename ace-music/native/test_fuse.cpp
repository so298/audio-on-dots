#include <cassert>
#define main decoder_program_main
#include "native.cpp"
#undef main
#include <random>
int main(int argc, char **argv) {
    std::mt19937 g(21);
    std::uniform_real_distribution<float> d(-.3f, .3f);
    V w(2 * 7 * 7 * 128), b(2);
    for (auto &v : w)
        v = d(g);
    for (auto &v : b)
        v = d(g);
    W ww{w.data(), {128, 7, 7, 2}}, bb{b.data(), {2}};
    for (auto sh : vector<pair<int, int>>{{1, 1}, {4, 5}, {9, 17}, {27, 64}, {64, 256}}) {
        int t = sh.first, f = sh.second;
        Tensor main(t, f + 1, 256), skip(t, f, 128), explicit_(t, 2 * f, 128);
        for (auto &v : main.x)
            v = d(g);
        for (auto &v : skip.x)
            v = d(g);
        for (int i = 0; i < t; i++)
            for (int j = 0; j < 2 * f; j++)
                for (int c = 0; c < 128; c++)
                    explicit_.row(i, j)[c] = main.row(i, 0)[(size_t)(j + 1) * 128 + c] + skip.row(i, j / 2)[c];
        auto start = now();
        auto a = spectral(explicit_, ww, bb);
        double sa = now() - start;
        start = now();
        auto y = spectral(PhaseHeadInput(main, skip), ww, bb);
        double sb = now() - start;
        assert(a.x.size() == y.x.size());
        printf("shape=%dx%d base=%.6f fused=%.6f exact=%d\n", t, 2 * f, sa, sb,
               memcmp(a.data(), y.data(), y.x.size() * 4) == 0);
        if (memcmp(a.data(), y.data(), y.x.size() * 4))
            return 1;
        for (int i = 0; i < t; i++)
            for (int j = 0; j < 2 * f; j++)
                memcpy(main.row(i, 0) + (size_t)(j + 1) * 128, explicit_.row(i, j), 128 * 4);
        auto z = spectral(PhaseHeadView(main), ww, bb);
        if (memcmp(a.data(), z.data(), z.x.size() * 4))
            return 1;
    }
}
