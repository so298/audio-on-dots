// Deterministic elementwise test: full vector groups plus tail, scalar and per-channel factors.
#include "cpu_fast.h"
#include <cstdio>
#include <vector>
int main() {
    float ma = 0, mr = 0;
    int count = 0;
    for (int chan : {0, 1})
        for (int n : {1, 15, 16, 17, 63, 128, 521, 8192}) {
            std::vector<float> x(n), v(n), a(n), b(n);
            for (int i = 0; i < n; i++) {
                v[i] = x[i] = std::sin(i * 3.71f) * ((i % 32) * 0.25f + 1.0f);
                a[i] = 0.1f + (i % 45) * 0.61f;
                b[i] = 0.02f + (i % 39) * 0.26f;
            }
            snake16(v.data(), n, a.data(), b.data(), chan);
            for (int i = 0; i < n; i++) {
                int j = chan ? i : 0;
                float y = x[i], z = sinf(y * a[j]);
                y += z * z * b[j];
                float err = fabsf(y - v[i]);
                ma = std::max(ma, err);
                mr = std::max(mr, err / (1.f + fabsf(y)));
                count++;
            }
        }
    printf("points=%d max_abs=%.9g max_scaled=%.9g\n", count, ma, mr);
    return ma <= 4e-6f ? 0 : 1;
}
