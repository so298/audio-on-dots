#include "native_lm.h"
#include <sys/resource.h>
using namespace ace_native;
int main(int argc, char **argv) {
    try {
        const char *usage =
            "Native CPU forward evaluator for ACE Music V1 Flash\n"
            "ACE Music https://acemusic.ai\n"
            "Model weights are governed by the separate ACE Music v1 Flash Community License Agreement.\n"
            "Usage: native MODEL.gguf MODEL.idx IDS.i32 PREFILL ROW0 ROWS STEPS LOGITS.f32\n";
        if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "--version"))) {
            fputs(usage, stdout);
            return 0;
        }
        if (argc != 9) {
            fputs(usage, stderr);
            return 2;
        }
        auto begin = clock_s();
        Bank bank(argv[1], argv[2]);
        NativeLM lm(bank);
        std::ifstream f(argv[3], std::ios::binary | std::ios::ate);
        size_t n = f.tellg() / 4;
        std::vector<int32_t> ids(n);
        f.seekg(0);
        f.read((char *)ids.data(), n * 4);
        if (!f)
            throw std::runtime_error("ids read");
        int T = atoi(argv[4]), row0 = atoi(argv[5]), rows = atoi(argv[6]), steps = atoi(argv[7]);
        if (T < 1 || steps < 0 || T + steps > (int)n)
            throw std::runtime_error("input count");
        std::ofstream out(argv[8], std::ios::binary);
        Cache cache(lm.layout.size());
        std::vector<Cache *> cc{&cache};
        double s = clock_s();
        std::ofstream timing(std::string(argv[8]) + ".csv");
        timing << "step,forward_seconds\n";
        Mat a = lm.forward(ids.data(), T, cc, row0, rows);
        out.write((char *)a.v.data(), a.v.size() * 4);
        double pre = clock_s() - s;
        double deco = clock_s();
        for (int i = 0; i < steps; i++) {
            double step_start = clock_s();
            Mat a = lm.forward(ids.data() + T + i, 1, cc, row0, rows);
            timing << i << "," << clock_s() - step_start << "\n";
            out.write((char *)a.v.data(), a.v.size() * 4);
        }
        double decode = clock_s() - deco;
        // Read actual Linux huge-page accounting, not just an allocator request.
        std::ifstream sm("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(sm, line))
            if (line.rfind("AnonHugePages:", 0) == 0)
                fprintf(stderr, "%s\n", line.c_str());

        struct rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        fprintf(stderr,
                "threads=%d prefill=%d %.6fs decode_steps=%d %.6fs (%.3f tok/s) packed=%d grouped=%d pack=%.6fs "
                "matvec=%.6fs head=%.6fs gdn=%.6fs attention=%.6fs total=%.6fs peak_rss_kib=%ld\n",
                omp_get_max_threads(), T, pre, steps, decode, steps / decode, lm.use_packed, lm.grouped,
                lm.stats.pack, lm.stats.matvec, lm.stats.head, lm.stats.gdn, lm.stats.attn, clock_s() - begin,
                ru.ru_maxrss);
        return out ? 0 : 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
