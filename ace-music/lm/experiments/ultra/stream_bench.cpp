#include "native_lm.h"
#include <cstdio>
using namespace ace_native;
struct Item {
    W w;
    int rows, offset;
    Packed *p;
};
int main(int argc, char **argv) {
    if (getenv("LM_BITS") || getenv("LM_MASK") || getenv("LM_U8")) {
        fprintf(stderr, "stream scan diagnostic supports prior packed format only\n");
        return 2;
    }
    Bank bank(argv[1], argv[2]);
    NativeLM lm(bank);
    std::vector<Item> items;
    std::map<std::pair<const uint8_t *, int>, std::unique_ptr<Packed>> ws;
    long long raw = 0;
    auto add = [&](const W &w, int off = 0, int rows = -1) {
        if (w.typ != 13 && w.typ != 14)
            return;
        if (rows < 0)
            rows = w.rows - off;
        auto &p = ws[{w.ptr + (size_t)off * w.rowbytes, rows}];
        if (!p)
            p = std::make_unique<Packed>(w, off, rows);
        items.push_back({w, rows, off, p.get()});
        raw += (long long)rows * w.rowbytes;
    };
    for (int vi = 0; vi < 32; vi++) {
        if (vi == 8)
            add(lm.loop_proj);
        auto &l = lm.layers[lm.layout[vi]];
        if (l.att) {
            add(l.q);
            add(l.k);
            add(l.v);
            add(l.o);
        } else {
            add(l.qkv);
            add(l.z);
            add(l.gout);
        }
        add(l.gate);
        add(l.up);
        add(l.down);
    }
    add(lm.embed, 248044, 32801);
    std::vector<float> x(6144), y(32801);
    for (size_t i = 0; i < x.size(); i++)
        x[i] = sinf(i * .2156f);
    std::vector<Q8Block> q(x.size() / 256);
    quant8(x.data(), q.data(), x.size());
    for (int pass = 0; pass < 3; pass++) {
        double t = clock_s();
        float chk = 0;
        for (auto &i : items) {
            i.p->matmul(q.data(), 1, i.rows, y.data());
            chk += y[0] + y[i.rows - 1];
        }
        double sec = clock_s() - t;
        printf("kernel pass=%d weights=%lld sec=%.6f GB/s=%.3f checksum=%g\n", pass, raw, sec, raw / 1e9 / sec,
               chk);
    }
    for (int pass = 0; pass < 3; pass++) {
        double t = clock_s();
        uint64_t sum = 0, physical = 0;
        for (auto &i : items) {
            const uint8_t *p = nullptr;
            size_t len = 0;
            auto &v = *i.p;
            if (v.masks) {
                if (v.masks->full) {
                    p = (const uint8_t *)v.masks->expanded.data();
                    len = v.masks->expanded.size() * sizeof(PackedMask::Unpacked);
                } else if (v.typ == 13) {
                    p = (const uint8_t *)v.masks->p5.data();
                    len = v.masks->p5.size() * sizeof(MaskBlock<5>);
                } else {
                    p = (const uint8_t *)v.masks->p6.data();
                    len = v.masks->p6.size() * sizeof(MaskBlock<6>);
                }
            } else if (v.bits) {
                if (v.typ == 13) {
                    p = (const uint8_t *)v.bits->p5.data();
                    len = v.bits->p5.size() * sizeof(TightBlock<5>);
                } else {
                    p = (const uint8_t *)v.bits->p6.data();
                    len = v.bits->p6.size() * sizeof(TightBlock<6>);
                }
            } else {
                if (v.typ == 13) {
                    p = (const uint8_t *)v.p5.data();
                    len = v.p5.size() * sizeof(Block5x16);
                } else {
                    p = (const uint8_t *)v.p6.data();
                    len = v.p6.size() * sizeof(Block6x16);
                }
            }
            physical += len;
#pragma omp parallel reduction(+ : sum)
            {
                size_t n = len / 64;
                int id = omp_get_thread_num(), nth = omp_get_num_threads();
                size_t a = n * id / nth, b = n * (id + 1) / nth;
                __m512i z[4] = {};
                size_t j = a;
                for (; j + 3 < b; j += 4) {
                    for (int k = 0; k < 4; k++)
                        z[k] = _mm512_add_epi64(z[k], _mm512_load_si512(p + (j + k) * 64));
                }
                for (; j < b; j++)
                    z[0] = _mm512_add_epi64(z[0], _mm512_load_si512(p + j * 64));
                sum += (uint64_t)_mm512_reduce_add_epi64(
                    _mm512_add_epi64(_mm512_add_epi64(z[0], z[1]), _mm512_add_epi64(z[2], z[3])));
            }
        }
        double sec = clock_s() - t;
        printf("scan pass=%d packed_bytes=%llu sec=%.6f GB/s=%.3f checksum=%llu\n", pass,
               (unsigned long long)physical, sec, physical / 1e9 / sec, (unsigned long long)sum);
    }
}
