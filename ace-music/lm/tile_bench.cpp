#include "native_lm.h"
using namespace ace_native;
int main(int argc, char **argv) {
    Bank bank(argv[1], argv[2]);
    int T = argc > 3 ? atoi(argv[3]) : 32;
    int reps = argc > 4 ? atoi(argv[4]) : 3;
    for (auto name : {"model.language_model.layers.0.mlp.gate_proj.weight",
                      "model.language_model.layers.0.mlp.down_proj.weight"}) {
        const auto &w = bank[name];
        int r = w.rows;
        Mat x(w.n, T), y(r, T);
        for (size_t i = 0; i < x.v.size(); i++)
            x.v[i] = sinf(i * .3721f) * .5f;
        std::vector<Q8Block> q((size_t)T * w.n / 256);
        quant8(x.v.data(), q.data(), T * w.n);
        Packed p(w, 0, r);
        p.matmul(q.data(), T, r, y.v.data());
        double t = clock_s();
        for (int i = 0; i < reps; i++)
            p.matmul(q.data(), T, r, y.v.data());
        double dt = (clock_s() - t) / reps;
        double sum = 0;
        for (float v : y.v)
            sum += v;
        printf("%s T=%d tile=%s threads=%d time=%.6fs Gop/s=%.3f checksum=%.8g\n", name, T,
               getenv("LM_TILE") ? getenv("LM_TILE") : "4", omp_get_max_threads(), dt, 2. * w.n * r * T / 1e9 / dt,
               sum);
    }
}
