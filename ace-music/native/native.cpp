// Standalone ACE-Music-V1-Flash decoder. No GGML headers, symbols or graph scheduler.
// The GEMM/convolution primitives come from oneDNN, including its CPU ISA dispatch.
#include <oneapi/dnnl/dnnl.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "vendor/istft.h"
#include "istft_parallel.hpp"
#include "pack_direct.hpp"
#include "compact_phase.hpp"
#ifdef NATIVE_FAST
#include "cpu_fast.h"
#endif

using namespace dnnl;
using namespace std;
using V = vector<float>;
using DT = memory::data_type;
using Tag = memory::format_tag;
using MD = memory::desc;
using Clk = chrono::steady_clock;
static double now() { return chrono::duration<double>(Clk::now().time_since_epoch()).count(); }
struct W {
    const float *ptr;
    vector<int> dim;
};
struct Bank {
    char *p;
    size_t size;
    map<string, W> w;
    map<string, int> meta;
    Bank(string g, string idx) {
        int fd = open(g.c_str(), O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st))
            throw runtime_error("model open");
        size = st.st_size;
        p = (char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED)
            throw runtime_error("model mmap");
        ifstream f(idx);
        string row;
        while (getline(f, row)) {
            istringstream s(row);
            string key;
            s >> key;
            if (key == "#") {
                string name;
                int v;
                if (s >> name >> v)
                    meta[name] = v;
                continue;
            }
            size_t off;
            if (!(s >> off))
                throw runtime_error("index");
            W t{nullptr, {}};
            int d;
            size_t n = 1;
            while (s >> d) {
                if (d <= 0 || n > size / 4 / (size_t)d)
                    throw runtime_error("dim");
                n *= d;
                t.dim.push_back(d);
            }
            if (t.dim.empty() || off > size || n > (size - off) / 4 || off % 4)
                throw runtime_error("invalid tensor");
            t.ptr = (float *)(p + off);
            w.emplace(key, t);
        }
        if (w.empty())
            throw runtime_error("empty index");
    }
    ~Bank() { munmap(p, size); }
    const W &operator[](const string &name) const { return w.at(name); }
};
struct Tensor {
    int t, f, c;
    int f_begin, f_total; // Track full-model frequency coordinates across halo strips.
    void set_freq(int begin, int total) {
        if (begin < 0 || total < begin + f)
            throw runtime_error("frequency origin");
        f_begin = begin;
        f_total = total;
    }
    size_t offset = 0;
    float *data() { return x.data() + offset; }
    const float *data() const { return x.data() + offset; }
    void trim_time(int lo, int hi) {
        if (lo < 0 || lo >= hi || hi > t)
            throw runtime_error("trim_time bounds");
        offset += (size_t)lo * f * c;
        t = hi - lo;
    }
#ifdef NATIVE_FAST
    vector<float, WriteFirst<float>> x;
#else
    V x;
#endif
    Tensor(int t = 0, int f = 0, int c = 0) : t(t), f(f), c(c), f_begin(0), f_total(f), x((size_t)t * f * c) {}
    float *row(int t0, int f0) { return data() + ((size_t)t0 * f + f0) * c; }
    const float *row(int t0, int f0) const { return data() + ((size_t)t0 * f + f0) * c; }
    void release() { decltype(x){}.swap(x); }
};
#ifdef NATIVE_FAST
#include "spectral_head.hpp"
#endif
struct PackedWeightCache {
    map<string, vector<pair<MD, memory>>> entries;
    size_t hits = 0, saved = 0;
    bool enabled() {
        const char *q = getenv("NATIVE_SHARE_PACKED");
        return q && string(q) == "1" && !getenv("EVICT_W");
    }
    optional<memory> find(const string &key, const MD &md) {
        if (!enabled())
            return nullopt;
        auto it = entries.find(key);
        if (it == entries.end())
            return nullopt;
        for (auto &v : it->second)
            if (v.first == md) {
                ++hits;
                saved += md.get_size();
                return v.second;
            }
        return nullopt;
    }
    void put(const string &key, const MD &md, const memory &w) {
        if (enabled())
            entries[key].push_back({md, w});
    }
};
struct Conv {
    engine &e;
    stream &s;
    convolution_forward::primitive_desc pd;
    convolution_forward prim;
    memory weight, bias;
    int t, f, ic, oc, oh, ow, st, sf;
    bool hb;
    string name;
    // Stored file order = o,tap_t,tap_f,i. For a transposed op pack phases in slot_t,slot_f,o.
    Conv(engine &e, stream &s, const W &src, const float *b, const float *b2, int t, int f, bool trans, string n,
         bool mapped = false, PackedWeightCache *cache = nullptr)
        : e(e), s(s), t(t), f(f), hb(b), name(n) {
        ic = src.dim.at(0);
        int Kt = src.dim.size() == 4 ? src.dim[2] : 1, Kf = src.dim.size() == 4 ? src.dim[1] : 1;
        int nc = src.dim.back();
        st = trans && !(Kt % 2) ? Kt / 2 : 1;
        sf = trans && !(Kf % 2) ? Kf / 2 : 1;
        const int ht = Kt / st, wf = Kf / sf;
        oc = nc * sf * st;
        oh = t + 2 * (ht / 2) - ht + 1;
        ow = f + 2 * (wf / 2) - wf + 1;
        MD in({1, ic, t, f}, DT::f32, Tag::nhwc), out({1, oc, oh, ow}, DT::f32, Tag::nhwc);
        memory::dims wd{oc, ic, ht, wf}, pad{ht / 2, wf / 2};
        MD want(wd, DT::f32, Tag::any);
        primitive_attr attrs;
        attrs.set_fpmath_mode(
            fpmath_mode::strict); // optional reduced precision MUST be opt-in and validated separately
        if (const char *mode = getenv("NATIVE_MATH")) {
            if (string(mode) == "bf16")
                attrs.set_fpmath_mode(fpmath_mode::bf16);
            else if (string(mode) != "strict")
                throw runtime_error("NATIVE_MATH must be strict or bf16");
        }
        if (hb)
            pd = convolution_forward::primitive_desc(e, prop_kind::forward_inference,
                                                     algorithm::convolution_direct, in, want,
                                                     MD({oc}, DT::f32, Tag::x), out, {1, 1}, pad, pad, attrs);
        else
            pd =
                convolution_forward::primitive_desc(e, prop_kind::forward_inference, algorithm::convolution_direct,
                                                    in, want, out, {1, 1}, pad, pad, attrs);
        prim = convolution_forward(pd);
        optional<memory> hit = cache ? cache->find(name, pd.weights_desc()) : nullopt;
        if (hit) {
            weight = *hit;
            if (getenv("PROFILE_PACK"))
                fprintf(stderr, "packed share %s bytes=%zu\n", name.c_str(), pd.weights_desc().get_size());
        } else {
            weight = memory(pd.weights_desc(), e);
            const size_t packed_count = (size_t)oc * ic * ht * wf;
            const char *pref = getenv("NATIVE_PACK_DIRECT");
            auto ofs = (pref && string(pref) == "1") ? pack_offsets(pd.weights_desc()) : nullopt;
            if (ofs) {
                // oneDNN's opaque weight descriptors may contain padded channels.
                // F32 blocked descriptors are understood; initialize any padding.
                float *dst = (float *)weight.get_data_handle();
                if (pd.weights_desc().get_size() != packed_count * 4)
                    memset(dst, 0, pd.weights_desc().get_size());
                const auto &oo = (*ofs)[0];
                const auto &oi = (*ofs)[1];
                const auto &ot = (*ofs)[2];
                const auto &of = (*ofs)[3];
#pragma omp parallel for schedule(static)
                for (int iout = 0; iout < oc; iout++) {
                    const int o = iout % nc, phase = iout / nc, qt = phase / sf, qf = phase % sf;
                    for (int a = 0; a < ht; a++)
                        for (int j = 0; j < wf; j++) {
                            const int at = trans ? qt + st * (ht - 1 - a) : a,
                                      jf = trans ? qf + sf * (wf - 1 - j) : j;
                            const float *inp = src.ptr + (((size_t)o * Kt + at) * Kf + jf) * ic;
                            float *block = dst + oo[iout] + ot[a] + of[j];
#pragma omp simd
                            for (int i = 0; i < ic; i++)
                                block[oi[i]] = (float)(_Float16)inp[i];
                        }
                }
            } else {
                V ck(packed_count);
#pragma omp parallel for schedule(static)
                for (int iout = 0; iout < oc; iout++) {
                    int o = iout % nc, phase = iout / nc, qt = phase / sf, qf = phase % sf;
                    for (int a = 0; a < ht; a++)
                        for (int j = 0; j < wf; j++) {
                            int at = trans ? qt + st * (ht - 1 - a) : a, jf = trans ? qf + sf * (wf - 1 - j) : j;
                            const float *inp = src.ptr + (((size_t)o * Kt + at) * Kf + jf) * ic;
                            float *dst = ck.data() + (((size_t)iout * ht + a) * wf + j) * ic;
#pragma omp simd
                            for (int i = 0; i < ic; i++)
                                dst[i] = (float)(_Float16)inp[i];
                        }
                }
                memory raw(MD(wd, DT::f32, Tag::ohwi), e, ck.data());
                reorder(raw, weight).execute(s, raw, weight);
                s.wait();
            }
            if (getenv("PROFILE_PACK"))
                fprintf(stderr, "packed %s direct=%d bytes=%zu\n", name.c_str(), bool(ofs),
                        pd.weights_desc().get_size());
            // Drop full read-only mmap pages AFTER persistent weight packing. This
            // does not alter the backing file; future new-shape packs can fault it
            // in again. Anonymous activation memory is a separate quantity.
            if (const char *q = getenv("NATIVE_DROP_PACKED_WEIGHTS");
                mapped && q && string(q) == "1" && !getenv("EVICT_W")) {
                const size_t n = (size_t)ic * nc * Kt * Kf * 4;
                const long page_size = sysconf(_SC_PAGESIZE);
                const size_t page = page_size > 0 ? (size_t)page_size : 4096;
                uintptr_t a0 = (uintptr_t)src.ptr, lo = (a0 + page - 1) / page * page, hi = (a0 + n) / page * page;
                if (hi > lo && madvise((void *)lo, hi - lo, MADV_DONTNEED) != 0)
                    fprintf(stderr, "weight mmap advice failed: %s\n", name.c_str());
            }
            if (cache)
                cache->put(name, pd.weights_desc(), weight);
        }
        if (hb) {
            bias = memory(pd.bias_desc(), e);
            float *dst = (float *)bias.get_data_handle();
            for (int i = 0; i < oc; i++)
                dst[i] = b[i] + (b2 ? b2[i] : 0);
        }
    }
    Tensor run(const Tensor &in) {
        if (in.f != f || in.t != t || in.c != ic)
            throw runtime_error("conv input shape " + name);
        Tensor y(oh, ow, oc);
        memory src(pd.src_desc(), e, (void *)in.data()), dst(pd.dst_desc(), e, y.x.data());
        unordered_map<int, memory> args{{DNNL_ARG_SRC, src}, {DNNL_ARG_WEIGHTS, weight}, {DNNL_ARG_DST, dst}};
        if (hb)
            args.emplace(DNNL_ARG_BIAS, bias);
        prim.execute(s, args);
        s.wait();
        return y;
    }
};
struct Decoder {
    Bank &bank;
    engine e{engine::kind::cpu, 0};
    stream s{e};
    PackedWeightCache weight_cache;
    map<string, unique_ptr<Conv>> ops;
    double prep = 0, convt = 0, other = 0;
    bool detail = getenv("PROFILE_OPS");
    bool eagerFree = getenv("EVICT_W") != nullptr;
    // Limit late, spatially expanded activations without changing the latent windows.
    // NATIVE_TAIL_STRIP counts input rows, not audio samples or latent frames.
    static int strip_limit() {
        const char *mode = getenv("NATIVE_TAIL_STRIP");
        return mode ? stoi(mode) : 0;
    }
    static int strip_from() {
        const char *mode = getenv("NATIVE_TAIL_FROM");
        return mode ? stoi(mode) : 4;
    }
    void check_tail(int first) {
        if (first < 2 || first > 6)
            throw runtime_error("NATIVE_TAIL_FROM must be 2..6");
        const auto &head = bank["output_conv.weight"].dim;
        if (head.size() != 4 || head[2] != 7)
            throw runtime_error("tail-strip requires temporal 7-tap spectrum head");
        for (int i = first; i < 7; i++) {
            const string p = "decoder_stream." + to_string(i);
            if (bank[p + ".conv1.weight"].dim.size() != 4 || bank[p + ".conv1.weight"].dim[2] != 3 ||
                bank[p + ".transposed_conv.weight"].dim.size() != 4 ||
                bank[p + ".transposed_conv.weight"].dim[2] != 3 || bank[p + ".projection.weight"].dim.size() != 2)
                throw runtime_error("tail-strip requires time-stride-one Flash 3-tap residual blocks");
        }
    }
    struct Span {
        int start, len, l, r;
    };
    static vector<Span> spans(int n, int limit, int R) {
        if (n < 1 || limit < 0 || R < 0)
            throw runtime_error("invalid strip geometry");
        if (!limit || n <= limit)
            return {{0, n, 0, n}};
        if (limit <= 2 * R)
            throw runtime_error("strip cap must exceed twice its halo");
        const int count = (n - 2 * R + limit - 2 * R - 1) / (limit - 2 * R);
        int rows = (n - 2 * R + count - 1) / count + 2 * R;
        int align = 1;
        if (const char *q = getenv("NATIVE_STRIP_ALIGN"))
            align = stoi(q);
        if (align < 1 || align > 128)
            throw runtime_error("strip alignment must be 1..128");
        int rounded = (rows + align - 1) / align * align;
        if (rounded <= limit)
            rows = rounded;
        const int core = rows - 2 * R, last = n - rows;
        vector<Span> out;
        for (int start = 0, owned = 0; owned < n; start += core) {
            start = min(start, last);
            const int end = start == last ? n : start + rows - R;
            if (end <= owned || (start && owned - start < R))
                throw runtime_error("strip ownership");
            out.push_back({start, rows, owned, end});
            owned = end;
        }
        return out;
    }
    static int freq_limit() {
        const char *mode = getenv("NATIVE_FREQ_STRIP");
        return mode ? stoi(mode) : 0;
    }
    // Exact backward support of one input-frequency cell's final output span.
    // Every cell's output span starts at a multiple of the full frequency scale,
    // so this integer range translates identically for every potential strip.
    static int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    pair<int, int> frequency_halo(int first) {
        vector<pair<int, int>> phase;
        int factor = 1;
        for (int i = first; i < 7; i++) {
            const string p = "decoder_stream." + to_string(i);
            auto &k = bank[p + ".conv1.weight"].dim;
            auto &d = bank[p + ".transposed_conv.weight"].dim;
            if (k[1] != 3 || d[1] < 1 || bank["output_conv.weight"].dim[1] != 7)
                throw runtime_error("frequency stripe unsupported kernel");
            const int sf = (d[1] % 2) ? 1 : d[1] / 2, wf = d[1] / sf;
            phase.push_back({sf, wf});
            factor *= sf;
        }
        // Output head has three taps of halo per side. For the phase-packed
        // convolution each output sample uses floor((f+sf/2)/sf) as its group.
        // Reverse that mapping, expand phase filter support and conv1 radius.
        int lo = -3, hi = factor + 3;
        for (auto it = phase.rbegin(); it != phase.rend(); ++it) {
            const auto [sf, wf] = *it;
            int pad = wf / 2;
            lo = floor_div(lo + sf / 2, sf) - pad - 1;
            hi = floor_div(hi - 1 + sf / 2, sf) - pad + wf + 1;
        }
        return {max(-lo, hi - 1), factor};
    }
    static int final_mode() {
        const char *q = getenv("NATIVE_FINAL_FUSE");
        if (!q || string(q) == "0")
            return 0;
        if (string(q) != "1" && string(q) != "2")
            throw runtime_error("NATIVE_FINAL_FUSE must be 0, 1, or 2");
#ifdef NATIVE_FAST
        const char *head = getenv("NATIVE_HEAD");
        if (!head || string(head) != "direct")
            throw runtime_error("final fuse requires direct spectrum head");
        return stoi(q);
#else
        throw runtime_error("final fuse requires native-fast AVX512");
#endif
    }
    static bool final_fuse() { return final_mode() != 0; }
    // The final residual upsample does not need to be written to another
    // activation: add its two source terms as each spectral tap is loaded.
    Tensor last_spectrum(Tensor x) {
#ifdef NATIVE_FAST
        const string p = "decoder_stream.6";
        double start = now();
        auto skip = conv(p + ".projection", x, p + ".projection.bias", p + ".transposed_conv.bias");
        snake(x, p + ".act");
        auto mid = conv(p + ".conv1", x, p + ".conv1.bias");
        x.release();
        snake(mid, p + ".act");
        auto main = conv(p + ".transposed_conv", mid, "", "", true);
        mid.release();
        const auto &d = bank[p + ".transposed_conv.weight"].dim;
        if (d[1] != 4 || d[2] != 3)
            throw runtime_error("final fuse shape");
        const int mode = final_mode();
        const int t = skip.t, f = skip.f * 2, fo = skip.f_begin * 2, ft = skip.f_total * 2;
        if (mode == 2) {
// Residual addition in phase order, no row compaction. Only the
// custom head consumes this view, so oneDNN sees no exotic layout.
#pragma omp parallel for schedule(static)
            for (int t0 = 0; t0 < t; t0++)
                for (int f0 = 0; f0 < f; f0++) {
                    float *y = main.row(t0, 0) + (size_t)(f0 + 1) * 128;
                    const float *k = skip.row(t0, f0 / 2);
#pragma omp simd
                    for (int i = 0; i < 128; i++)
                        y[i] += k[i];
                }
            skip.release();
        }
        fprintf(stderr, "block %-20s -> %dx%dx128  %.3fs [phase-head mode=%d]\n", p.c_str(), t, f, now() - start,
                mode);
        start = now();
        Tensor y = mode == 1
                       ? spectral(PhaseHeadInput(main, skip), bank["output_conv.weight"], bank["output_conv.bias"])
                       : spectral(PhaseHeadView(main), bank["output_conv.weight"], bank["output_conv.bias"]);
        double dt = now() - start;
        convt += dt;
        if (detail)
            fprintf(stderr, "output_conv %d x %d -> %d %.6fs [phase_head_%d]\n", y.t, y.f, y.c, dt, mode);
        y.set_freq(fo, ft);
        return y;
#else
        throw runtime_error("unavailable final fuse");
#endif
    }
    // Same exact tail, now optionally split in frequency as well as in time. The
    // pointwise learned Snake parameters use global frequency coordinates.
    V tail(Tensor y, int first, int limit, int bins) {
        const int T = y.t, F = y.f, Rt = 2 * (7 - first) + 3, fl = freq_limit();
        check_tail(first);
        if (y.f_begin || y.f_total != F)
            throw runtime_error("tail requires full-frequency prefix");
        const auto [Rf, sc] = frequency_halo(first);
        if (F * sc != bins)
            throw runtime_error("frequency tail scaling");
        auto ts = spans(T, limit, Rt), fs = spans(F, fl, Rf);
        V spec((size_t)2 * T * bins);
        fprintf(stderr,
                "tail first=%d input_time=%d max_rows=%d halo=%d rows=%d stripes=%zu freq=%d max_cols=%d fh=%d "
                "cols=%d fstripes=%zu\n",
                first, T, limit, Rt, ts[0].len, ts.size(), F, fl, Rf, fs[0].len, fs.size());
        for (const auto &tv : ts)
            for (const auto &fv : fs) {
                Tensor slab;
                if (ts.size() == 1 && fs.size() == 1)
                    slab = std::move(y);
                else {
                    slab = Tensor(tv.len, fv.len, y.c);
                    slab.set_freq(fv.start, y.f_total);
                    const size_t n = (size_t)fv.len * y.c;
#pragma omp parallel for schedule(static)
                    for (int t = 0; t < tv.len; t++)
                        memcpy(slab.row(t, 0), y.row(tv.start + t, fv.start), n * 4);
                }
                for (int i = first; i < (final_fuse() ? 6 : 7); i++)
                    slab = block(std::move(slab), "decoder_stream." + to_string(i));
                auto out =
                    final_fuse() ? last_spectrum(std::move(slab)) : conv("output_conv", slab, "output_conv.bias");
                slab.release();
                if (out.t != tv.len || out.f != fv.len * sc || out.c != 2 || out.f_begin != fv.start * sc ||
                    out.f_total != bins)
                    throw runtime_error("tail spectrum shape");
#pragma omp parallel for schedule(static)
                for (int t = tv.l; t < tv.r; t++)
                    for (int f = fv.l * sc; f < fv.r * sc; f++) {
                        auto *pix = out.row(t - tv.start, f - fv.start * sc);
                        const size_t pos = (size_t)t * bins + f;
                        spec[pos] = pix[0];
                        spec[(size_t)T * bins + pos] = pix[1];
                    }
                fprintf(stderr, "tail span [%d,%d)x[%d,%d) -> committed [%d,%d)x[%d,%d)\n", tv.start,
                        tv.start + tv.len, fv.start, fv.start + fv.len, tv.l, tv.r, fv.l * sc, fv.r * sc);
            }
        return spec;
    }
    explicit Decoder(Bank &b) : bank(b) {}
    Tensor conv(const string &key, const Tensor &x, const string &bias = "", const string &extra = "",
                bool transp = false) {
#ifdef NATIVE_FAST
        // Explicit opt-in. Default and non-AVX512 builds retain the prior oneDNN path.
        if (key == "output_conv") {
            const char *mode = getenv("NATIVE_HEAD");
            if (mode && string(mode) == "direct") {
                double start = now();
                Tensor y = spectral(x, bank[key + ".weight"], bank[bias]);
                y.set_freq(x.f_begin, x.f_total);
                double tm = now() - start;
                convt += tm;
                if (detail)
                    fprintf(stderr, "%s %d x %d -> %d  %.6fs [direct_avx512]\n", key.c_str(), x.t, x.f, y.c, tm);
                return y;
            }
            if (mode && string(mode) != "onednn")
                throw runtime_error("NATIVE_HEAD must be direct or onednn");
        }
#endif
        auto id = key + "@" + to_string(x.t) + ":" + to_string(x.f);
        auto &op = ops[id];
        double q = now();
        if (!op) {
            op = make_unique<Conv>(e, s, bank[key + ".weight"], bias.empty() ? nullptr : bank[bias].ptr,
                                   extra.empty() ? nullptr : bank[extra].ptr, x.t, x.f, transp, key, true,
                                   &weight_cache);
            prep += now() - q;
        }
        double start = now();
        Tensor y = op->run(x);
        if (!transp && y.f == x.f)
            y.set_freq(x.f_begin, x.f_total);
        double tm = now() - start;
        convt += tm;
        if (detail)
            fprintf(stderr, "%s %d x %d -> %d  %.6fs [%s]\n", key.c_str(), x.t, x.f, y.c, tm,
                    op->pd.impl_info_str());
        if (eagerFree)
            op.reset();
        return y;
    }
    void snake(Tensor &x, const string &p, bool byChan = false) {
        W a = bank[p + ".alpha"], b = bank[p + ".inverse_beta"];
        if (a.dim[0] != (byChan ? x.c : x.f_total))
            throw runtime_error("snake dims " + p);
#pragma omp parallel for schedule(static)
        for (int row = 0; row < x.t * x.f; row++) {
            float *vals = x.data() + (size_t)row * x.c;
            int f = row % x.f + x.f_begin;
#ifdef NATIVE_FAST
            snake16(vals, x.c, a.ptr + (byChan ? 0 : f), b.ptr + (byChan ? 0 : f), byChan);
#else
            if (byChan) {
#pragma omp simd
                for (int i = 0; i < x.c; i++) {
                    float v = vals[i];
                    float ss = sinf(a.ptr[i] * v);
                    vals[i] = v + (ss * ss) * b.ptr[i];
                }
            } else {
                float aa = a.ptr[f], bb = b.ptr[f];
#pragma omp simd
                for (int i = 0; i < x.c; i++) {
                    float v = vals[i];
                    float ss = sinf(aa * v);
                    vals[i] = v + (ss * ss) * bb;
                }
            }
#endif
        }
    }
    void residency(const char *label) {
        if (!getenv("PROFILE_RESIDENCY"))
            return;
        ifstream f("/proc/self/status");
        string row;
        fprintf(stderr, "residency %s ", label);
        while (getline(f, row))
            if (row.rfind("VmRSS:", 0) == 0 || row.rfind("RssAnon:", 0) == 0 || row.rfind("RssFile:", 0) == 0)
                fprintf(stderr, "%s ", row.c_str());
        fprintf(stderr, "\n");
    }
    Tensor block(Tensor x, string p) {
        double stime = now();
        const int f_origin = x.f_begin, f_total = x.f_total;
        auto skip = conv(p + ".projection", x, p + ".projection.bias", p + ".transposed_conv.bias");
        snake(x, p + ".act");
        auto mid = conv(p + ".conv1", x, p + ".conv1.bias");
        x.release();
        snake(mid, p + ".act");
        auto &d = bank[p + ".transposed_conv.weight"].dim;
        const int st = (d[2] % 2) ? 1 : d[2] / 2, sf = (d[1] % 2) ? 1 : d[1] / 2;
        auto main = conv(p + ".transposed_conv", mid, "", "", true);
        mid.release();
        int c = skip.c;
        // The late phase-packed convolutions already contain output pixels in
        // frequency order. Reuse their allocation rather than allocating the
        // entire upsample+skip tensor a second time.
        const char *ip = getenv("NATIVE_INPLACE_PHASE");
        if (ip && string(ip) != "off" && string(ip) != "1" && string(ip) != "parallel")
            throw runtime_error("NATIVE_INPLACE_PHASE must be off, 1, or parallel");
        if (ip && (string(ip) == "1" || string(ip) == "parallel") && st == 1 && main.t == skip.t) {
            const int of = skip.f * sf, shift = sf / 2;
            const size_t oldstride = (size_t)main.f * main.c, newstride = (size_t)of * c;
            if (main.c != sf * c || oldstride < (size_t)(shift + of) * c)
                throw runtime_error("phase layout cannot be compacted");
            compact_phase(main.data(), skip.data(), skip.t, skip.f, c, sf, main.f, string(ip) == "parallel");
            skip.release();
            main.f = of;
            main.c = c;
            main.set_freq(f_origin * sf, f_total * sf);
            main.x.resize((size_t)main.t * newstride);
            fprintf(stderr, "block %-20s -> %dx%dx%d  %.3fs [inplace phase]\n", p.c_str(), main.t, main.f, main.c,
                    now() - stime);
            residency(p.c_str());
            return main;
        }
        Tensor out(skip.t * st, skip.f * sf, c);
        out.set_freq(f_origin * sf, f_total * sf);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < out.t; t++)
            for (int f = 0; f < out.f; f++) {
                // The phase convolution uses one extra group before the trailing boundary.
                int a = t + st / 2, b = f + sf / 2;
                const float *m = main.row(a / st, b / sf) + ((a % st) * sf + b % sf) * c;
                const float *k = skip.row(t / st, f / sf);
                float *y = out.row(t, f);
#pragma omp simd
                for (int i = 0; i < c; i++)
                    y[i] = m[i] + k[i];
            }
        fprintf(stderr, "block %-20s -> %dx%dx%d  %.3fs\n", p.c_str(), out.t, out.f, c, now() - stime);
        residency(p.c_str());
        return out;
    }
    V decode(Tensor x, int owned_l = 0, int owned_r = -1) {
        int T = x.t;
        if (owned_r < 0)
            owned_r = T;
        if (owned_l < 0 || owned_r <= owned_l || owned_r > T)
            throw runtime_error("decode ownership");
        string p = "bottleneck_block";
        auto skip = conv(p + ".shortcut", x, p + ".shortcut.bias");
        snake(x, p + ".act", true);
        auto mid = conv(p + ".conv1", x, p + ".conv1.bias");
        x.release();
        snake(mid, p + ".act2", true);
        auto h = conv(p + ".conv2", mid, p + ".conv2.bias");
        mid.release();
        int bins = bank["pre_split_block.act.alpha"].dim[0], ch = h.c / bins;
        Tensor z(T, bins, ch);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++)
            for (int f = 0; f < bins; f++)
                for (int c = 0; c < ch; c++) {
                    size_t ix = (size_t)t * h.c + c * bins + f;
                    z.row(t, f)[c] = h.x[ix] + skip.x[ix];
                }
        h.release();
        skip.release();
        auto both = block(std::move(z), "pre_split_block");
        int spl = bank.meta.at("acemusic-decoder.samples_per_latent"),
            fft = bank.meta.at("acemusic-decoder.fft_size");
        int hop = bank.meta.at("acemusic-decoder.hop_size");
        ISTFT inv{};
        istft_init(&inv, fft, hop);
        const bool trim = (owned_l != 0 || owned_r != T);
        if (trim && (fft != 4096 || hop != 480 || spl != 1920))
            throw runtime_error("trim supported only on Flash 4096/480/1920");
        if (trim) {
            // The halo proof below is specific to this post-stride graph, not arbitrary GGUFs.
            for (int i = 2; i < 7; i++) {
                const string prefix = "decoder_stream." + to_string(i);
                for (const string &op : {string(".conv1.weight"), string(".transposed_conv.weight")}) {
                    const auto &dims = bank[prefix + op].dim;
                    if (dims.size() != 4 || dims[2] != 3)
                        throw runtime_error("trim requires post-stride temporal 3-tap kernels");
                }
            }
        }
        V pcm((size_t)2 * (owned_r - owned_l) * spl);
        for (int side = 0; side < 2; side++) {
            int nc = both.c / 2;
            Tensor y(both.t, both.f, nc);
            for (int pos = 0; pos < both.t * both.f; pos++)
                memcpy(y.x.data() + (size_t)pos * nc, both.x.data() + (size_t)pos * both.c + side * nc, nc * 4);
            int grid_start = 0;
            const int strip = strip_limit(), first = strip_from(), fstrip = freq_limit();
            if (strip < 0 || fstrip < 0)
                throw runtime_error("strip dimensions must be >=0");
            const bool split_tail = strip || fstrip;
            const int split = split_tail ? first : (final_fuse() ? 6 : 7);
            if (split_tail) {
                if (fft != 4096 || hop != 480 || spl != 1920)
                    throw runtime_error("tail-strip supported only on Flash");
                check_tail(first);
            }
            for (int i = 0; i < split; i++) {
                y = block(std::move(y), "decoder_stream." + to_string(i));
                if (trim && (i == 1 || i == 4)) {
                    if (i == 1 && y.t != 4 * T)
                        throw runtime_error("unexpected time expansion");
                    int guard = 5 + 3 + 2 * (6 - i);
                    int lo = max(grid_start, 4 * owned_l - guard), hi = min(grid_start + y.t, 4 * owned_r + guard);
                    y.trim_time(lo - grid_start, hi - grid_start);
                    grid_start = lo;
                }
            }
            V spec;
            const int bins = fft / 2;
            int spec_frames;
            if (split_tail) {
                if (y.t + grid_start > 4 * T || (!trim && y.t != 4 * T))
                    throw runtime_error("tail time lattice");
                spec_frames = y.t;
                spec = tail(std::move(y), first, strip, bins);
            } else {
                auto out = final_fuse() ? last_spectrum(std::move(y)) : conv("output_conv", y, "output_conv.bias");
                y.release();
                spec_frames = out.t;
                if (out.f * 2 != fft || out.c != 2 || (!trim && out.t * hop != T * spl))
                    throw runtime_error("spectrum dimensions");
                spec.resize(out.x.size());
                size_t n = (size_t)out.t * out.f;
                for (size_t pos = 0; pos < n; pos++) {
                    spec[pos] = out.x[2 * pos];
                    spec[n + pos] = out.x[2 * pos + 1];
                }
            }
            if (inv.frames != spec_frames)
                istft_set_frames(&inv, spec_frames);
            int begin = owned_l * spl - grid_start * hop, end = owned_r * spl - grid_start * hop;
            if (begin < 0 || end > spec_frames * hop)
                throw runtime_error("cropped ISTFT ownership bounds");
            float *dest = pcm.data() + (size_t)side * (owned_r - owned_l) * spl;
            if (const char *mode = getenv("NATIVE_ISTFT_PAR"); mode && string(mode) == "1")
                istft_parallel(inv, spec.data(), begin, end, dest);
            else
                istft_run(inv, spec.data(), begin, end, dest);
        }
        return pcm;
    }
};
// Match upstream non-crossfaded ownership, including end alignment. All normal windows
// have the same shape, so both branches and subsequent windows reuse weight packing.
static V decode_owned(Decoder &dec, const Tensor &x, int chunk, int ov, int spl) {
    if (chunk < 1 || ov < 0 || ov >= chunk)
        throw runtime_error("require chunk > overlap >= 0");
    const char *tm = getenv("NATIVE_TRIM");
    if (tm && string(tm) != "owned" && string(tm) != "off")
        throw runtime_error("NATIVE_TRIM must be owned or off");
    const bool trim = tm && string(tm) == "owned";
    if (x.t <= chunk)
        return dec.decode(x);
    V pcm((size_t)2 * x.t * spl);
    int owned = 0, last = x.t - chunk;
    for (int start = 0; owned < x.t; start += chunk - ov) {
        start = min(start, last);
        int end = start + chunk, stable = (start == last) ? end : end - ov / 2;
        Tensor w(chunk, 1, x.c);
        memcpy(w.x.data(), x.x.data() + (size_t)start * x.c, w.x.size() * 4);
        V tmp = trim ? dec.decode(std::move(w), owned - start, stable - start) : dec.decode(std::move(w));
        for (int k = 0; k < 2; k++)
            memcpy(pcm.data() + ((size_t)k * x.t + owned) * spl,
                   tmp.data() + (trim ? (size_t)k * (stable - owned) : ((size_t)k * chunk + owned - start)) * spl,
                   (size_t)(stable - owned) * spl * 4);
        owned = stable;
    }
    return pcm;
}
int main(int argc, char **argv) {
    try {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
            fprintf(stderr, "ACE Music https://acemusic.ai — independent VAE decoder\n");
            fprintf(stderr,
                    "native MODEL.gguf MODEL.idx LATENT.f32 output.channels.f32 [frame_limit] [warm_reps]\n");
            return 0;
        }
        if (argc < 5 || argc > 7) {
            fprintf(stderr,
                    "native MODEL.gguf MODEL.idx LATENT.f32 output.channels.f32 [frame_limit] [warm_reps]\n");
            return 2;
        }
        double begin = now();
        Bank b(argv[1], argv[2]);
        int C = b.meta.at("acemusic-decoder.latent_channels");
        ifstream lat(argv[3], ios::binary | ios::ate);
        auto bytes = lat.tellg();
        if (bytes <= 0 || bytes % (4 * C))
            throw runtime_error("latent shape");
        int T = (int)(bytes / (4 * C));
        if (argc >= 6)
            T = min(T, stoi(argv[5]));
        if (T < 1)
            throw runtime_error("T");
        Tensor x(T, 1, C);
        lat.seekg(0);
        lat.read((char *)x.x.data(), x.x.size() * 4);
        if (!lat)
            throw runtime_error("latent truncated");
        Decoder dec(b);
        V pcm;
        int n = argc == 7 ? stoi(argv[6]) : 1;
        if (n <= 0)
            throw runtime_error("positive reps required");
        int chunk = getenv("NATIVE_CHUNK") ? stoi(getenv("NATIVE_CHUNK")) : T;
        int ov = getenv("NATIVE_OVERLAP") ? stoi(getenv("NATIVE_OVERLAP")) : 0;
        fprintf(stderr, "threads=%d chunk=%d overlap=%d math=%s\n", omp_get_max_threads(), chunk, ov,
                getenv("NATIVE_MATH") ? getenv("NATIVE_MATH") : "strict");
        for (int i = 0; i < n; i++) {
            double a = now(), pl = dec.prep, cv = dec.convt;
            pcm = decode_owned(dec, x, chunk, ov, b.meta.at("acemusic-decoder.samples_per_latent"));
            fprintf(stderr, "pass=%d frames=%d wall=%.6f prepare=%.6f conv=%.6f other=%.6f\n", i, T, now() - a,
                    dec.prep - pl, dec.convt - cv, (now() - a) - (dec.prep - pl) - (dec.convt - cv));
        }
        for (float v : pcm)
            if (!isfinite(v))
                throw runtime_error("nonfinite output");
        ofstream f(argv[4], ios::binary);
        f.write((char *)pcm.data(), pcm.size() * 4);
        if (!f)
            throw runtime_error("output write");
#ifdef NATIVE_FAST
        TensorPool::get().stats();
        TensorArena::get().stats();
#endif
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        fprintf(stderr, "total=%.6f maxrss_kib=%ld\n", now() - begin, ru.ru_maxrss);
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
