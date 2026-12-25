#include <cassert>
#define main decoder_program_main
#include "native.cpp"
#undef main
#include <random>
int main() {
    unsetenv("NATIVE_DROP_PACKED_WEIGHTS");
    setenv("PROFILE_PACK", "1", 1);
    engine e{engine::kind::cpu, 0};
    stream s{e};
    std::mt19937 g(729);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    int tested = 0, fallback = 0;
    for (auto v : vector<array<int, 6>>{{17, 19, 3, 3, 0, 32},
                                        {128, 256, 3, 3, 0, 64},
                                        {512, 256, 1, 1, 0, 32},
                                        {256, 256, 3, 4, 1, 128},
                                        {512, 256, 3, 8, 1, 128},
                                        {128, 128, 4, 4, 1, 32},
                                        {64, 256, 3, 3, 0, 64}}) {
        int ic = v[0], nc = v[1], kt = v[2], kf = v[3], tr = v[4], f = v[5], t = 12;
        V w((size_t)ic * nc * kt * kf), b(nc);
        for (auto &x : w)
            x = d(g);
        for (auto &x : b)
            x = d(g);
        W ww{w.data(), {ic, kf, kt, nc}};
        unsetenv("NATIVE_PACK_DIRECT");
        Conv A(e, s, ww, tr ? nullptr : b.data(), nullptr, t, f, tr, "unit-ref");
        setenv("NATIVE_PACK_DIRECT", "1", 1);
        Conv B(e, s, ww, tr ? nullptr : b.data(), nullptr, t, f, tr, "unit-candidate");
        if (!pack_offsets(A.pd.weights_desc())) {
            fallback++;
            continue;
        }
        assert(A.pd.weights_desc() == B.pd.weights_desc());
        size_t n = A.pd.weights_desc().get_size();
        if (memcmp(A.weight.get_data_handle(), B.weight.get_data_handle(), n)) {
            printf("FAIL weights shape=%dx%dx%dx%d\n", ic, nc, kt, kf);
            return 1;
        }
        Tensor x(t, f, ic);
        for (auto &v : x.x)
            v = d(g);
        auto a = A.run(x), b0 = B.run(x);
        if (memcmp(a.data(), b0.data(), a.x.size() * 4)) {
            printf("FAIL outputs\n");
            return 1;
        }
        printf("PASS shape=%dx%dx%dx%d transpose=%d packed=%zu bytes\n", ic, nc, kt, kf, tr, n);
        tested++;
    }
    // Cross-shape cache reuse only for an exactly equal weight descriptor.
    setenv("NATIVE_SHARE_PACKED", "1", 1);
    {
        int ic = 64, oc = 128;
        V w((size_t)ic * oc * 9), bias(oc);
        for (auto &v : w)
            v = d(g);
        W ww{w.data(), {ic, 3, 3, oc}};
        PackedWeightCache cache;
        Conv a(e, s, ww, bias.data(), nullptr, 12, 32, false, "same", false, &cache);
        Conv b(e, s, ww, bias.data(), nullptr, 19, 32, false, "same", false, &cache);
        bool same = a.pd.weights_desc() == b.pd.weights_desc();
        assert((a.weight.get_data_handle() == b.weight.get_data_handle()) == same);
        printf("share same_descriptor=%d hits=%zu saved=%zu\n", same, cache.hits, cache.saved);
    }
    printf("passed=%d unsupported_fallback=%d\n", tested, fallback);
    return tested ? 0 : 1;
}
