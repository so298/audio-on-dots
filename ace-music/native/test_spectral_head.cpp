// No checkpoint or audio required. Compile with -std=c++17 -O3 -fopenmp -mavx512f -mfma.
#include <vector>
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <random>
using namespace std;
using V = vector<float>;
struct W {
    const float *ptr;
    vector<int> dim;
};
struct Tensor {
    int t, f, c;
    V x;
    Tensor(int t, int f, int c) : t(t), f(f), c(c), x((size_t)t * f * c) {}
    float *row(int i, int j) { return x.data() + ((size_t)i * f + j) * c; }
    const float *row(int i, int j) const { return x.data() + ((size_t)i * f + j) * c; }
};
#include "spectral_head.hpp"
int main() {
    mt19937 g(1311);
    uniform_real_distribution<float> d(-.15f, .15f);
    V w(2 * 7 * 7 * 128);
    for (auto &v : w)
        v = d(g);
    float bias[2] = {.125f, -.25f};
    for (auto rc : vector<pair<int, int>>{{1, 1}, {5, 7}, {3, 8}, {11, 17}, {16, 31}, {9, 64}}) {
        Tensor x(rc.first, rc.second, 128);
        for (auto &v : x.x)
            v = d(g);
        Tensor y = spectral(x, {w.data(), {128, 7, 7, 2}}, {bias, {2}});
        double worst = 0;
        for (int i = 0; i < x.t; i++)
            for (int j = 0; j < x.f; j++)
                for (int o = 0; o < 2; o++) {
                    double z = bias[o];
                    for (int kt = 0; kt < 7; kt++)
                        for (int kf = 0; kf < 7; kf++) {
                            int it = i + kt - 3, jf = j + kf - 3;
                            if (it < 0 || it >= x.t || jf < 0 || jf >= x.f)
                                continue;
                            for (int c = 0; c < 128; c++)
                                z += double(x.row(it, jf)[c]) *
                                     double((_Float16)w[((o * 7 + kt) * 7 + kf) * 128 + c]);
                        }
                    worst = max(worst, abs(y.row(i, j)[o] - z));
                }
        if (worst > 3e-5)
            throw runtime_error("mismatch");
        printf("shape=%dx%d max_abs_error_fp64_ref=%.9g PASS\n", x.t, x.f, worst);
    }
}
