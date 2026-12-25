#pragma once
#include "packed.h"
#include <omp.h>
#include <chrono>
#include <array>
#include <random>
#include <cstdio>
#include <cmath>
#include <string>
#include <memory>
namespace ace_native {
using F32 = std::vector<float>;
inline double clock_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline float half_round(float x) { return _cvtsh_ss(_cvtss_sh(x, 0)); }
inline float bf_round(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
    memcpy(&v, &u, 4);
    return v;
}
// Convert each activation only once and feed the small BF16 projections
// directly to AVX-512 BF16 dot-product hardware. Values remain BF16-rounded
// for the projection just as in the original CPU backend.
template <class Vec> inline std::vector<uint16_t> bf_pack(const Vec &x) {
    std::vector<uint16_t> y(x.size());
    size_t i = 0;
    for (; i + 31 < x.size(); i += 32) {
        __m512 a = _mm512_loadu_ps(x.data() + i), b = _mm512_loadu_ps(x.data() + i + 16);
        _mm512_storeu_si512(y.data() + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
    }
    for (; i < x.size(); i++) {
        float f = bf_round(x[i]);
        uint32_t u;
        memcpy(&u, &f, 4);
        y[i] = u >> 16;
    }
    return y;
}
inline float dot_bf(const uint8_t *w, const uint16_t *x, int n) {
    __m512 a = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        a = _mm512_dpbf16_ps(a, (__m512bh)_mm512_loadu_si512(w + i * 2), (__m512bh)_mm512_loadu_si512(x + i));
    }
    float r = _mm512_reduce_add_ps(a);
    for (; i < n; i++)
        r += bf16(w + i * 2) * bf16(x + i);
    return r;
}
inline float sigmoid(float f) { return 1.f / (1.f + expf(-f)); }
inline float silu(float f) { return f * sigmoid(f); }
inline float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
inline void rms(float *x, int n, const float *w) {
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * x[i]);
    float s = 1.f / sqrtf((float)(sum / n) + 1e-6f);
    for (int i = 0; i < n; i++)
        x[i] = (x[i] * s) * w[i];
}
inline void l2(float *x, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * x[i]);
    float s = 1.f / fmaxf(sqrtf((float)sum), 1e-6f);
    for (int i = 0; i < n; i++)
        x[i] *= s;
}
inline F32 oneplus(const W &w) {
    auto x = dense(w);
    for (auto &v : x)
        v += 1;
    return x;
}
struct Stats {
    double matvec = 0, attn = 0, gdn = 0, other = 0, head = 0, pack = 0;
    int64_t weights = 0;
};
struct Mat {
    int n, t;
    std::vector<float, WriteFirst<float>> v;
    Mat(int n = 0, int t = 0) : n(n), t(t), v((size_t)n * t) {}
    float *at(int i) { return v.data() + (size_t)i * n; }
    const float *at(int i) const { return v.data() + (size_t)i * n; }
};
struct Slot {
    F32 tail, delta;
    // Cache is fp16-rounded float (the values are bit-identical, storage differs).
    F32 key, value;
    std::vector<uint16_t> hkey,hvalue;
};
// Q and K/V were already rounded to FP16 before the original F32 cache
// write. Compact mode only stores those exact half bits and converts to
// F32 at the existing FMA, preserving the per-element accumulation order.
inline float dot_cache_half(const float*a,const uint16_t*b,int n){
    __m512 s=_mm512_setzero_ps();int i=0;
    for(;i+15<n;i+=16)s=_mm512_fmadd_ps(_mm512_loadu_ps(a+i),_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b+i))),s);
    float v=_mm512_reduce_add_ps(s);
    for(;i<n;i++)v+=a[i]*_cvtsh_ss(b[i]);
    return v;
}
inline void value_cache_half(float*y,const uint16_t*p,int n,float w){
    __m512 a=_mm512_set1_ps(w);int i=0;
    for(;i+15<n;i+=16){
        const auto v=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p+i)));
        _mm512_storeu_ps(y+i,_mm512_fmadd_ps(a,v,_mm512_loadu_ps(y+i)));
    }
    for(;i<n;i++)y[i]+=w*_cvtsh_ss(p[i]);
}
struct Cache {
    int pos = 0;
    bool compact=false;
    std::vector<Slot> slots;
    explicit Cache(int n,bool half=(getenv("LM_COMPACT_KV")!=nullptr)) : compact(half),slots(n) {}
};
// One-token-boundary snapshots for causal GDN rollback. Attention KV can
// discard suffix rows directly; recurrent delta state and convolution tail
// must be restored to the actual accepted prefix. Only single-sequence
// speculative verification is implemented here.
struct VisitSnapshot {
    std::vector<float,WriteFirst<float>> delta,tail;
};
struct VerifySnapshots {
    std::vector<VisitSnapshot> visits;
    int before=0,count=0;
    void reset(size_t n,int pos,int t){visits.resize(n);before=pos;count=t;}
    void keep(Cache&cache,int tokens){
        if(tokens<1||tokens>count||cache.pos!=before+count)throw std::runtime_error("invalid rollback boundary");
        if(tokens==count)return;
        constexpr int C=6144,G=16,D=128,NKV=2,HD=256;
        for(size_t i=0;i<visits.size();i++){
            auto&s=cache.slots[i];const auto&w=visits[i];
            if(!s.delta.empty()){
                if(w.delta.size()!=(size_t)count*G*D*D||w.tail.size()!=(size_t)count*3*C)throw std::runtime_error("missing recurrent snapshots");
                memcpy(s.delta.data(),w.delta.data()+(size_t)(tokens-1)*G*D*D,G*D*D*4);
                memcpy(s.tail.data(),w.tail.data()+(size_t)(tokens-1)*3*C,3*C*4);
            }else{
                size_t n=(size_t)(before+tokens)*NKV*HD;
                if(cache.compact){s.hkey.resize(n);s.hvalue.resize(n);}
                else{s.key.resize(n);s.value.resize(n);}
            }
        }cache.pos=before+tokens;
    }
};
struct Layer {
    bool att;
    F32 n1, n2, qn, kn, conv, dt, decay, gn;
    W gate, up, down, q, k, v, o, qkv, z, a, b, gout;
};
class NativeLM {
  public:
    static constexpr int H = 2048, D = 256, NH = 8, NKV = 2, R = 64, G = 16, GD = 128, C = 6144, UP = 6144, L = 24;
    Bank &bank;
    W embed, loop_proj;
    F32 fs, fd, final_norm, initial;
    std::mt19937 rng{42};
    bool use_packed = getenv("LM_PACKED");
    bool grouped = getenv("LM_GROUPED");
    std::map<std::pair<const uint8_t *, int>, std::unique_ptr<Packed>> packed;
    std::vector<Layer> layers;
    std::vector<int> layout;
    Stats stats;
    bool profile = getenv("LM_PROFILE");
    explicit NativeLM(Bank &b) : bank(b) {
        // Check this implementation's explicitly supported checkpoint geometry. Other models are rejected.
        std::string cfg = bank.meta.at("acemusic-lm.config_json"), loop = bank.meta.at("acemusic-lm.loop_json");
        for (auto check : {"\"hidden_size\":2048", "\"num_attention_heads\":8", "\"num_key_value_heads\":2",
                           "\"head_dim\":256", "\"linear_key_head_dim\":128", "\"linear_num_value_heads\":16",
                           "\"num_hidden_layers\":24", "\"rope_theta\":10000000"})
            if (cfg.find(check) == std::string::npos)
                throw std::runtime_error("unexpected config: " + std::string(check));
        if (loop.find("\"layout\":[8,8,8]") == std::string::npos || loop.find("\"depth\":2") == std::string::npos)
            throw std::runtime_error("loop configuration unsupported");
        std::string p = "model.language_model.";
        embed = bank[p + "embed_tokens.weight"];
        loop_proj = bank["loop.projection.weight"];
        fs = dense(bank["loop.dt_bias"]);
        fd = dense(bank["loop.log_a"]);
        final_norm = oneplus(bank[p + "norm.weight"]);
        for (int i = 0; i < H; i++) {
            fs[i] = softplus(fs[i]);
            fd[i] = expf(-fs[i] * expf(fd[i]));
        }
        layers.resize(L);
        for (int i = 0; i < L; i++) {
            auto &l = layers[i];
            std::string a = p + "layers." + std::to_string(i) + ".";
            l.n1 = oneplus(bank[a + "input_layernorm.weight"]);
            l.n2 = oneplus(bank[a + "post_attention_layernorm.weight"]);
            l.gate = bank[a + "mlp.gate_proj.weight"];
            l.up = bank[a + "mlp.up_proj.weight"];
            l.down = bank[a + "mlp.down_proj.weight"];
            l.att = bank.w.count(a + "self_attn.q_proj.weight") != 0;
            if (l.att) {
                a += "self_attn.";
                l.q = bank[a + "q_proj.weight"];
                l.k = bank[a + "k_proj.weight"];
                l.v = bank[a + "v_proj.weight"];
                l.o = bank[a + "o_proj.weight"];
                l.qn = oneplus(bank[a + "q_norm.weight"]);
                l.kn = oneplus(bank[a + "k_norm.weight"]);
            } else {
                a += "linear_attn.";
                l.qkv = bank[a + "in_proj_qkv.weight"];
                l.z = bank[a + "in_proj_z.weight"];
                l.a = bank[a + "in_proj_a.weight"];
                l.b = bank[a + "in_proj_b.weight"];
                l.gout = bank[a + "out_proj.weight"];
                l.conv = dense(bank[a + "conv1d.weight"]);
                l.dt = dense(bank[a + "dt_bias"]);
                l.decay = dense(bank[a + "A_log"]);
                for (auto &v : l.decay)
                    v = -expf(v);
                l.gn = dense(bank[a + "norm.weight"]);
            }
        }
        for (int i = 0; i < 16; i++)
            layout.push_back(i);
        for (int i = 8; i < 24; i++)
            layout.push_back(i);
        if (embed.n != H || embed.rows != 280845)
            throw std::runtime_error("embedding size");
    }
    void initial_rows(int n) {
        while ((int)initial.size() < n * H) {
            int base = initial.size();
            initial.resize(base + H);
            float *p = initial.data() + base;
            for (int i = 0; i < H; i++)
                p[i] = (float)(rng() & 0xffffffu) * (1.f / 16777216.f);
            for (int i = 0; i < H; i += 16)
                for (int j = 0; j < 8; j++) {
                    float r = sqrtf(-2.f * logf(1.f - p[i + j]));
                    float theta = (float)(6.28318530717958647692 * (double)p[i + j + 8]);
                    p[i + j] = r * cosf(theta);
                    p[i + j + 8] = r * sinf(theta);
                }
            for (int i = 0; i < H; i++)
                p[i] /= sqrtf((float)H);
        }
    }
    Mat linear(const W &w, const Mat &x, int row0 = 0, int rows = -1) {
        double t0 = clock_s();
        if (rows < 0)
            rows = w.rows - row0;
        if (x.n != w.n || row0 < 0 || rows < 1 || row0 + rows > (int)w.rows)
            throw std::runtime_error("linear mismatch");
        Mat y(rows, x.t);
        int n = w.n, T = x.t, nb = n / 256;
        const float *xd = x.v.data();
        bool quant = (w.typ >= 12 && w.typ <= 14);
        std::vector<Q8Block> a(quant ? (size_t)T * nb : 0);
        F32 rr;
        std::vector<uint16_t> bf;
        if (quant) {
#pragma omp parallel for schedule(static) if (T > 4)
            for (int i = 0; i < T; i++)
                quant8(x.at(i), a.data() + (size_t)i * nb, n);
        } else if (w.typ == 30) {
            bf = bf_pack(x.v);
        } else if (w.typ == 1) {
            rr.assign(x.v.begin(), x.v.end());
            for (auto &v : rr)
                v = half_round(v);
            xd = rr.data();
        }
        if (use_packed && (w.typ == 13 || w.typ == 14)) {
            auto key = std::make_pair(w.ptr + (size_t)row0 * w.rowbytes, rows);
            auto &pk = packed[key];
            if (!pk) {
                double t = clock_s();
                pk = std::make_unique<Packed>(w, row0, rows);
                stats.pack += clock_s() - t;
            }
            pk->matmul(a.data(), T, rows, y.v.data());
            stats.matvec += clock_s() - t0;
            stats.weights += (int64_t)w.rowbytes * rows;
            return y;
        }
// Each thread owns complete, contiguous output-row intervals for every token.
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++) {
            const uint8_t *wp = w.ptr + (size_t)(r + row0) * w.rowbytes;
            for (int i = 0; i < T; i++)
                y.at(i)[r] = w.typ == 30 ? dot_bf(wp, bf.data() + (size_t)i * n, n)
                                         : dot_raw(wp, xd + (size_t)i * n,
                                                   quant ? a.data() + (size_t)i * nb : nullptr, n, w.typ);
        }
        stats.matvec += clock_s() - t0;
        stats.weights += (int64_t)w.rowbytes * rows;
        return y;
    }
    std::vector<Mat> group(const Mat &x, std::initializer_list<const W *> ws) {
        // One shared quantization of x; independent same-input projections
        // distributed over the combined set of output-channel tiles.
        if (!use_packed || !grouped) {
            std::vector<Mat> r;
            for (auto *w : ws)
                r.push_back(linear(*w, x));
            return r;
        }
        double t0 = clock_s();
        std::vector<Mat> y;
        std::vector<const W *> weights(ws);
        std::vector<Packed *> pk;
        std::vector<int> tilemap, bases;
        int T = x.t, n = x.n, nb = n / 256;
        std::vector<Q8Block> a((size_t)T * nb);
        std::vector<uint16_t> bf;
#pragma omp parallel for schedule(static) if (T > 4)
        for (int i = 0; i < T; i++)
            quant8(x.at(i), a.data() + (size_t)i * nb, n);
        for (auto *w : ws) {
            if (w->n != n)
                throw std::runtime_error("group input dims");
            y.emplace_back(w->rows, T);
            bases.push_back(tilemap.size());
            if (w->typ == 13 || w->typ == 14) {
                auto key = std::make_pair(w->ptr, (int)w->rows);
                auto &p = packed[key];
                if (!p) {
                    double t = clock_s();
                    p = std::make_unique<Packed>(*w, 0, w->rows);
                    stats.pack += clock_s() - t;
                }
                pk.push_back(p.get());
                for (int i = 0; i < p->nt; i++)
                    tilemap.push_back(pk.size() - 1);
            } else {
                pk.push_back(nullptr);
                for (size_t i = 0; i < (w->rows + 15) / 16; i++)
                    tilemap.push_back(pk.size() - 1);
                if (w->typ == 30 && bf.empty()) {
                    bf = bf_pack(x.v);
                }
            }
            stats.weights += (int64_t)w->rowbytes * w->rows;
        }
#pragma omp parallel for schedule(static)
        for (size_t task = 0; task < tilemap.size(); task++) {
            int ix = tilemap[task], tile = task - bases[ix];
            const W &w = *weights[ix];
            Mat &o = y[ix];
            if (pk[ix])
                pk[ix]->run_tile(tile, a.data(), T, o.n, o.v.data());
            else
                for (int r = tile * 16; r < std::min(tile * 16 + 16, o.n); r++)
                    for (int i = 0; i < T; i++) {
                        const uint8_t *wp = w.ptr + (size_t)r * w.rowbytes;
                        o.at(i)[r] = w.typ == 30 ? dot_bf(wp, bf.data() + (size_t)i * n, n)
                                                 : dot_raw(wp, x.at(i), nullptr, n, w.typ);
                    }
        }
        stats.matvec += clock_s() - t0;
        return y;
    }
    void norm(Mat &x, const F32 &w) {
        if (w.size() != (size_t)x.n)
            throw std::runtime_error("norm dims");
#pragma omp parallel for schedule(static) if (x.t > 4)
        for (int i = 0; i < x.t; i++)
            rms(x.at(i), x.n, w.data());
    }
    void residual(Mat &x, const Mat &y) {
        if (x.v.size() != y.v.size())
            throw std::runtime_error("residual size");
#pragma omp parallel for schedule(static) if (x.v.size() >= 16384)
        for (size_t i = 0; i < x.v.size(); i++)
            x.v[i] += y.v[i];
    }
    void rope(float *x, int pos) {
        float theta = pos;
        float scale = powf(10000000.f, -2.f / R);
        for (int j = 0; j < R / 2; j++) {
            float a = x[j], b = x[j + R / 2], s = sinf(theta), c = cosf(theta);
            x[j] = a * c - b * s;
            x[j + R / 2] = a * s + b * c;
            theta *= scale;
        }
    }
    Mat attention(const Layer &l, const Mat &x, std::vector<Cache *> &seq, int visit, int T) {
        auto pv = group(x, {&l.q, &l.k, &l.v});
        Mat qg = std::move(pv[0]), k = std::move(pv[1]), v = std::move(pv[2]);

        double ti = clock_s();
        int N = seq.size(), X = x.t;
        Mat out(NH * D, X);
        for (int s = 0; s < N; s++) {
            auto &c = *seq[s];
            auto &sl = c.slots[visit];
            size_t cap=(size_t)(c.pos+T)*NKV*D;
            if(c.compact){sl.hkey.resize(cap);sl.hvalue.resize(cap);}
            else{sl.key.resize(cap);sl.value.resize(cap);}
            for (int i = 0; i < T; i++) {
                float *kk = k.at(s * T + i);
                for (int h = 0; h < NKV; h++) {
                    rms(kk + h * D, D, l.kn.data());
                    rope(kk + h * D, c.pos + i);
                }
                size_t off = (size_t)(c.pos + i) * NKV * D;
                if(c.compact){
                    // Same RN-even half bits as scalar half_round; vectorize
                    // the existing conversion while writing compact storage.
                    for(int j=0;j<NKV*D;j+=16){
                        _mm256_storeu_si256((__m256i*)(sl.hkey.data()+off+j),_mm512_cvtps_ph(_mm512_loadu_ps(kk+j),0));
                        _mm256_storeu_si256((__m256i*)(sl.hvalue.data()+off+j),_mm512_cvtps_ph(_mm512_loadu_ps(v.at(s*T+i)+j),0));
                    }
                }else for(int j=0;j<NKV*D;j++){
                    sl.key[off+j]=half_round(kk[j]);sl.value[off+j]=half_round(v.at(s*T+i)[j]);
                }
            }
        }
#pragma omp parallel for schedule(static)
        for (int task = 0; task < X * NH; task++) {
            int col = task / NH, h = task % NH, s = col / T, at = seq[s]->pos + col % T, kv = h / (NH / NKV);
            auto &sl = seq[s]->slots[visit];
            float *q = qg.at(col) + h * 2 * D;
            rms(q, D, l.qn.data());
            rope(q, at);
            for (int j = 0; j < D; j++)
                q[j] = half_round(q[j]);
            F32 a(at + 1);
            float maxv = -INFINITY, sc = 1.f / sqrtf((float)D);
            for (int p = 0; p <= at; p++) {
                size_t off=((size_t)p*NKV+kv)*D;
                a[p]=(seq[s]->compact?dot_cache_half(q,sl.hkey.data()+off,D):dot_f(q,sl.key.data()+off,D))*sc;
                maxv = std::max(maxv, a[p]);
            }
            double denom = 0;
            for (auto &v : a) {
                v = expf(v - maxv);
                denom += v;
            }
            float *y = out.at(col) + h * D;
            std::fill(y, y + D, 0.f);
            for (int p = 0; p <= at; p++) {
                float w = half_round(a[p] / (float)denom);
                size_t off=((size_t)p*NKV+kv)*D;
                if(seq[s]->compact)value_cache_half(y,sl.hvalue.data()+off,D,w);
                else{
                    const float*vp=sl.value.data()+off;
#pragma omp simd
                    for(int j=0;j<D;j++)y[j]+=w*vp[j];
                }
            }
            for (int j = 0; j < D; j++)
                y[j] *= sigmoid(q[D + j]);
        }
        stats.attn += clock_s() - ti;
        return linear(l.o, out);
    }
    Mat gdn(const Layer &l, const Mat &x, std::vector<Cache *> &seq, int visit, int T, VisitSnapshot *snap=nullptr) {
        auto pv = group(x, {&l.qkv, &l.z, &l.a, &l.b});
        Mat qkv = std::move(pv[0]), z = std::move(pv[1]), aa = std::move(pv[2]), bb = std::move(pv[3]);
        int N = seq.size();
        Mat r(G * GD, x.t);
        if(snap){if(N!=1)throw std::runtime_error("snapshots require one sequence");snap->delta.resize((size_t)T*G*GD*GD);snap->tail.resize((size_t)T*3*C);}

        double t0 = clock_s();
        // Four-tap causal depthwise convolution: process each independent channel
        // over tokens, maintain last three raw projected samples.
        for (int s = 0; s < N; s++) {
            auto &slot = seq[s]->slots[visit];
            if (slot.delta.empty()) {
                slot.delta.resize(G * GD * GD);
                slot.tail.resize(3 * C);
            }
        }
#pragma omp parallel for schedule(static)
        for (int sc = 0; sc < N * C; sc++) {
            int s = sc / C, c = sc % C;
            auto &sl = seq[s]->slots[visit];
            float *t = sl.tail.data() + 3 * c;
            const float *w = l.conv.data() + 4 * c;
            float t0 = t[0], t1 = t[1], t2 = t[2];
            for (int j = 0; j < T; j++) {
                float *ptr = qkv.at(s * T + j) + c;
                float a = *ptr;
                *ptr = silu((t0 * w[0] + t1 * w[1]) + (t2 * w[2] + a * w[3]));
                t0 = t1;
                t1 = t2;
                t2 = a;
                if(snap){float*v=snap->tail.data()+((size_t)j*C+c)*3;v[0]=t0;v[1]=t1;v[2]=t2;}

            }
            t[0] = t0;
            t[1] = t1;
            t[2] = t2;
        }
// Recurrent rank-one delta update. Each output-component row of transposed
// state is contiguous. State resides in place, not copied to another graph buffer.
#pragma omp parallel for schedule(static)
        for (int task = 0; task < N * G; task++) {
            int s = task / G, h = task % G;
            float *state = seq[s]->slots[visit].delta.data() + (size_t)h * GD * GD;
            for (int j = 0; j < T; j++) {
                int col = s * T + j;
                float *q = qkv.at(col) + h * GD, *k = q + G * GD, *v = k + G * GD, *o = r.at(col) + h * GD;
                l2(q, GD);
                l2(k, GD);
                float dec = expf(softplus(aa.at(col)[h] + l.dt[h]) * l.decay[h]), beta = sigmoid(bb.at(col)[h]);
                __m512 decv = _mm512_set1_ps(dec);
                for (int oidx = 0; oidx < GD; oidx++) {
                    float *row = state + oidx * GD;
                    __m512 sum = _mm512_setzero_ps();
                    for (int i = 0; i < GD; i += 16) {
                        __m512 st = _mm512_mul_ps(_mm512_loadu_ps(row + i), decv);
                        _mm512_storeu_ps(row + i, st);
                        sum = _mm512_fmadd_ps(st, _mm512_loadu_ps(k + i), sum);
                    }
                    __m512 d = _mm512_set1_ps((v[oidx] - _mm512_reduce_add_ps(sum)) * beta);
                    sum = _mm512_setzero_ps();
                    for (int i = 0; i < GD; i += 16) {
                        __m512 st = _mm512_fmadd_ps(d, _mm512_loadu_ps(k + i), _mm512_loadu_ps(row + i));
                        _mm512_storeu_ps(row + i, st);
                        sum = _mm512_fmadd_ps(st, _mm512_loadu_ps(q + i), sum);
                    }
                    o[oidx] = _mm512_reduce_add_ps(sum) * (1.f / sqrtf((float)GD));
                }
                rms(o, GD, l.gn.data());
                for (int i = 0; i < GD; i++)
                    o[i] *= silu(z.at(col)[h * GD + i]);
                if(snap)memcpy(snap->delta.data()+((size_t)j*G+h)*GD*GD,state,GD*GD*4);

            }
        }
        stats.gdn += clock_s() - t0;
        return linear(l.gout, r);
    }
    Mat forward(const int32_t *ids, int T, std::vector<Cache *> seq, int row0, int rows, bool all_logits=false, Mat*tap_out=nullptr, VerifySnapshots*snap=nullptr) {
        if (T < 1 || seq.empty())
            throw std::runtime_error("empty eval");
        int N = seq.size(), X = T * N, maxpos = 0;
        if(snap){if(N!=1)throw std::runtime_error("one sequence verified");snap->reset(layout.size(),seq[0]->pos,T);}
        if(tap_out)*tap_out=Mat(5*H,X);

        for (auto *s : seq)
            maxpos = std::max(maxpos, s->pos + T);
        initial_rows(maxpos);
        Mat x(H, X), write;
        for (int i = 0; i < X; i++) {
            if (ids[i] < 0 || ids[i] >= (int)embed.rows)
                throw std::runtime_error("token out of range");
            dequant_row(embed, ids[i], x.at(i));
        }
        for (int vi = 0; vi < (int)layout.size(); vi++) {
            double t0 = clock_s();
            int ix = layout[vi];
            auto &l = layers[ix];
            if (ix == 8) {
                if (vi == 8) {
                    write = linear(loop_proj, x);
                    for (int col = 0; col < X; col++) {
                        for (int h = 0; h < H; h++)
                            write.at(col)[h] *= fs[h];
                        memcpy(x.at(col), initial.data() + (size_t)(seq[col / T]->pos + col % T) * H, H * 4);
                    }
                }
                for (int col = 0; col < X; col++) {
                    float *v = x.at(col), *w = write.at(col);
                    double along = 0, norm = 0;
                    for (int i = 0; i < H; i++) {
                        v[i] *= fd[i];
                        along += (double)(v[i] * w[i]);
                        norm += (double)(w[i] * w[i]);
                    }
                    float ratio = (float)along / ((float)norm + 1e-6f);
                    for (int i = 0; i < H; i++)
                        v[i] = (v[i] - w[i] * ratio) + w[i];
                }
            }
            Mat a = x;
            norm(a, l.n1);
            Mat b = l.att ? attention(l, a, seq, vi, T) : gdn(l, a, seq, vi, T, snap?&snap->visits[vi]:nullptr);
            residual(x, b);
            a = x;
            norm(a, l.n2);
            auto gu = group(a, {&l.gate, &l.up});
            Mat g = std::move(gu[0]), u = std::move(gu[1]);
#pragma omp parallel for schedule(static) if (g.v.size() >= 16384)
            for (size_t i = 0; i < g.v.size(); i++)
                g.v[i] = silu(g.v[i]) * u.v[i];
            b = linear(l.down, g);
            residual(x, b);
            if(tap_out){int idx=-1;if(vi==1)idx=0;else if(vi==6)idx=1;else if(vi==23)idx=2;else if(vi==26)idx=3;else if(vi==29)idx=4;
                if(idx>=0)for(int col=0;col<X;col++)memcpy(tap_out->at(col)+idx*H,x.at(col),H*4);}

            if (profile)
                fprintf(stderr, "layer %d visit %d T=%d N=%d %.6fs\n", ix, vi, T, N, clock_s() - t0);
        }
        if(all_logits){for(auto*c:seq)c->pos+=T;norm(x,final_norm);double a=clock_s();Mat z=linear(embed,x,row0,rows);stats.head+=clock_s()-a;return z;}
        Mat last(H, N);
        for (int s = 0; s < N; s++) {
            memcpy(last.at(s), x.at(s * T + T - 1), H * 4);
            seq[s]->pos += T;
        }
        norm(last, final_norm);
        double a = clock_s();
        Mat z = linear(embed, last, row0, rows);
        stats.head += clock_s() - a;
        return z;
    }
};
} // namespace ace_native
