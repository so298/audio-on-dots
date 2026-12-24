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
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "vendor/istft.h"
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
#ifdef NATIVE_FAST
    vector<float, WriteFirst<float>> x;
#else
    V x;
#endif
    Tensor(int t = 0, int f = 0, int c = 0) : t(t), f(f), c(c), x((size_t)t * f * c) {}
    float *row(int t0, int f0) { return &x[((size_t)t0 * f + f0) * c]; }
    const float *row(int t0, int f0) const { return &x[((size_t)t0 * f + f0) * c]; }
    void release() { decltype(x){}.swap(x); }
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
    Conv(engine &e, stream &s, const W &src, const float *b, const float *b2, int t, int f, bool trans, string n)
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
        weight = memory(pd.weights_desc(), e);
        V ck((size_t)oc * ic * ht * wf);
#pragma omp parallel for schedule(static)
        for (int iout = 0; iout < oc; iout++) {
            int o = iout % nc, phase = iout / nc;
            int qt = phase / sf, qf = phase % sf;
            for (int a = 0; a < ht; a++)
                for (int j = 0; j < wf; j++) {
                    int at = trans ? qt + st * (ht - 1 - a) : a, jf = trans ? qf + sf * (wf - 1 - j) : j;
                    const float *inp = src.ptr + (((size_t)o * Kt + at) * Kf + jf) * ic;
                    float *dst = ck.data() + (((size_t)iout * ht + a) * wf + j) * ic;
#pragma omp simd
                    for (int i = 0; i < ic; i++)
                        dst[i] = (float)(_Float16)inp[i]; // match upstream F16 weight staging
                }
        }
        memory raw(MD(wd, DT::f32, Tag::ohwi), e, ck.data());
        reorder(raw, weight).execute(s, raw, weight);
        s.wait();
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
        memory src(pd.src_desc(), e, (void *)in.x.data()), dst(pd.dst_desc(), e, y.x.data());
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
    map<string, unique_ptr<Conv>> ops;
    double prep = 0, convt = 0, other = 0;
    bool detail = getenv("PROFILE_OPS");
    bool eagerFree = getenv("EVICT_W") != nullptr;
    explicit Decoder(Bank &b) : bank(b) {}
    Tensor conv(const string &key, const Tensor &x, const string &bias = "", const string &extra = "",
                bool transp = false) {
        auto id = key + "@" + to_string(x.t) + ":" + to_string(x.f);
        auto &op = ops[id];
        double q = now();
        if (!op) {
            op = make_unique<Conv>(e, s, bank[key + ".weight"], bias.empty() ? nullptr : bank[bias].ptr,
                                   extra.empty() ? nullptr : bank[extra].ptr, x.t, x.f, transp, key);
            prep += now() - q;
        }
        double start = now();
        Tensor y = op->run(x);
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
        if (a.dim[0] != (byChan ? x.c : x.f))
            throw runtime_error("snake dims " + p);
#pragma omp parallel for schedule(static)
        for (int row = 0; row < x.t * x.f; row++) {
            float *vals = x.x.data() + (size_t)row * x.c;
            int f = row % x.f;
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
    Tensor block(Tensor x, string p) {
        double stime = now();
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
        Tensor out(skip.t * st, skip.f * sf, c);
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
        return out;
    }
    V decode(Tensor x) {
        int T = x.t;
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
        V pcm((size_t)2 * T * spl);
        for (int side = 0; side < 2; side++) {
            int nc = both.c / 2;
            Tensor y(both.t, both.f, nc);
            for (int pos = 0; pos < both.t * both.f; pos++)
                memcpy(y.x.data() + (size_t)pos * nc, both.x.data() + (size_t)pos * both.c + side * nc, nc * 4);
            for (int i = 0; i < 7; i++)
                y = block(std::move(y), "decoder_stream." + to_string(i));
            auto out = conv("output_conv", y, "output_conv.bias");
            y.release();
            if (out.f * 2 != fft || out.c != 2 || out.t * hop != T * spl)
                throw runtime_error("spectrum dimensions");
            V spec(out.x.size());
            size_t n = (size_t)out.t * out.f;
            for (size_t pos = 0; pos < n; pos++) {
                spec[pos] = out.x[2 * pos];
                spec[n + pos] = out.x[2 * pos + 1];
            }
            istft_set_frames(&inv, out.t);
            istft_run(inv, spec.data(), 0, T * spl, pcm.data() + (size_t)side * T * spl);
        }
        return pcm;
    }
};
// Match upstream non-crossfaded ownership, including end alignment. All normal windows
// have the same shape, so both branches and subsequent windows reuse weight packing.
static V decode_owned(Decoder &dec, const Tensor &x, int chunk, int ov, int spl) {
    if (chunk < 1 || ov < 0 || ov >= chunk)
        throw runtime_error("require chunk > overlap >= 0");
    if (x.t <= chunk)
        return dec.decode(x);
    V pcm((size_t)2 * x.t * spl);
    int owned = 0, last = x.t - chunk;
    for (int start = 0; owned < x.t; start += chunk - ov) {
        start = min(start, last);
        int end = start + chunk, stable = (start == last) ? end : end - ov / 2;
        Tensor w(chunk, 1, x.c);
        memcpy(w.x.data(), x.x.data() + (size_t)start * x.c, w.x.size() * 4);
        V tmp = dec.decode(std::move(w));
        for (int k = 0; k < 2; k++)
            memcpy(pcm.data() + ((size_t)k * x.t + owned) * spl,
                   tmp.data() + ((size_t)k * chunk + owned - start) * spl, (size_t)(stable - owned) * spl * 4);
        owned = stable;
    }
    return pcm;
}
int main(int argc, char **argv) {
    try {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
            fprintf(stderr, "ACE Music https://acemusic.ai — independent VAE decoder\n");
            fprintf(stderr, "native MODEL.gguf MODEL.idx LATENT.f32 output.channels.f32 [frame_limit] [warm_reps]\n");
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
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        fprintf(stderr, "total=%.6f maxrss_kib=%ld\n", now() - begin, ru.ru_maxrss);
        return 0;
    } catch (const exception &e) {
        fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
}
