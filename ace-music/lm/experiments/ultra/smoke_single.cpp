#include "packed.h"
#include <cstdio>
using namespace ace_native;
int main(int argc, char **argv) {
    Bank b(argv[1], argv[2]);
    for (int typ : {13, 14}) {
        auto itr = std::find_if(b.w.begin(), b.w.end(),
                                [&](auto &x) { return x.second.typ == typ && x.second.rows >= 64; });
        const W &w = itr->second;
        int n = w.n, rows = 53, T = 1;
        std::vector<float> x(n * T), y(rows * T);
        for (int j = 0; j < n * T; j++)
            x[j] = sinf(j * .31f);
        std::vector<Q8Block> q(n * T / 256);
        quant8(x.data(), q.data(), n * T);
        Packed p(w, 7, rows);
        p.matmul(q.data(), T, rows, y.data());
        float ma = 0;
        for (int i = 0; i < T; i++)
            for (int r = 0; r < rows; r++) {
                float ref = dot_k(w.ptr + (r + 7) * w.rowbytes, q.data() + i * n / 256, n, typ);
                ma = std::max(ma, fabsf(y[i * rows + r] - ref));
            }
        printf("%d %s max_abs=%.8g\n", typ, itr->first.c_str(), ma);
        if (ma > 2e-5)
            return 1;
    }
}
