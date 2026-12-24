#include "quant.h"
#include <cstdio>
using namespace ace_native;
int main(int argc, char **argv) {
    Bank b(argv[1], argv[2]);
    for (int typ : {13, 14, 30, 0}) {
        auto itr = std::find_if(b.w.begin(), b.w.end(),
                                [&](auto &x) { return x.second.typ == typ && x.second.n >= 256; });
        auto &w = itr->second;
        int n = w.n;
        std::vector<float> x(n), y(n), dq(n);
        for (int j = 0; j < n; j++)
            x[j] = sin(j * .91f);
        std::vector<Q8Block> q(n / 256);
        if (typ == 13 || typ == 14) {
            quant8(x.data(), q.data(), n);
            for (int i = 0; i < n; i++)
                dq[i] = q[i / 256].d * q[i / 256].q[i % 256];
        } else
            dq = x;
        float worst = 0;
        for (size_t r = 0; r < std::min(w.rows, (size_t)50); r++) {
            dequant_row(w, r, y.data());
            double ref = 0;
            for (int j = 0; j < n; j++)
                ref += double(y[j]) * dq[j];
            float v = dot_raw(w.ptr + r * w.rowbytes, x.data(), q.data(), n, typ);
            worst = std::max(worst, (float)fabs(ref - v));
        }
        printf("%d %s max_abs=%.8g\n", typ, itr->first.c_str(), worst);
        if (worst > 1e-3)
            return 2;
    }
}
