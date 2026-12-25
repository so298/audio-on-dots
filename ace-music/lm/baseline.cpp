// Validation-only upstream GGML evaluation harness.
#include "backend.h"
#include "lm.h"
#include <sys/resource.h>
#include <chrono>
#include <fstream>
using namespace std;
static double stamp() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "baseline MODEL.gguf IDS.i32 PREFILL ROW0 ROWS STEPS LOGITS.f32\n");
        return 2;
    }
    double start = stamp();
    backend_set_device("CPU");
    LM lm{};
    if (!lm_load(&lm, argv[1]))
        return 1;
    ifstream f(argv[2], ios::binary | ios::ate);
    size_t n = f.tellg() / 4;
    vector<int32_t> ids(n);
    f.seekg(0);
    f.read((char *)ids.data(), n * 4);
    int T = atoi(argv[3]), r0 = atoi(argv[4]), rows = atoi(argv[5]), steps = atoi(argv[6]);
    if (T < 1 || T + steps > (int)n)
        return 2;
    LMCache c{};
    if (!lm_cache_alloc(&lm, &c, 1, T + steps))
        return 1;
    vector<float> y(rows);
    ofstream out(argv[7], ios::binary);
    double t = stamp();
    ofstream timing(string(argv[7])+".csv"); timing << "step,forward_seconds\n";
    if (!lm_eval(&lm, &c, ids.data(), T, 1, 0, r0, rows, y.data()))
        return 1;
    out.write((char *)y.data(), y.size() * 4);
    double pre = stamp() - t;
    t = stamp();
    for (int i = 0; i < steps; i++) {
        double step_start=stamp();
        if (!lm_eval(&lm, &c, ids.data() + T + i, 1, 1, 0, r0, rows, y.data()))
            return 1;
        timing << i << "," << stamp()-step_start << "\n";
        out.write((char *)y.data(), y.size() * 4);
    }
    double dec = stamp() - t;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    fprintf(stderr,
            "threads=%d prefill=%d %.6fs decode_steps=%d %.6fs (%.3f tok/s) total=%.6fs peak_rss_kib=%ld\n",
            backend_cpu_n_threads(), T, pre, steps, dec, steps / dec, stamp() - start, ru.ru_maxrss);
    lm_cache_free(&c);
    lm_free(&lm);
    return out ? 0 : 1;
}
