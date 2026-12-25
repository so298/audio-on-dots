#pragma once
#include "quant.h"
#include "write_first.h"
#include "packed_stream.h"
#include <omp.h>
#include <ctime>
#include <chrono>
#include <limits>
#include <array>
namespace ace_native {
// Opt-in projection load balancing (OMP_SCHEDULE controls runtime kind).
// Set/unset before inference; paired tests toggle only outside parallel loops.
inline bool runtime_projection_schedule=getenv("LM_PROJECTION_SCHEDULE")!=nullptr;
// Optional diagnostic only: completion timestamps before the implicit team
// barrier, CPU time while doing projection tasks, and actual task counts.
struct ProjectionWaitStat {
    size_t regions=0,tasks=0,workers=0;
    double region_wall=0,work_cpu=0,idle_est=0,finish_spread=0,worker_task_span=0;
};
inline bool projection_wait_profile=false;
inline ProjectionWaitStat wait_stat;
inline double wp_wall(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline double wp_cpu(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
template<class Work> inline void projection_loop(size_t nt,Work&&work){
    if(!projection_wait_profile){
        if(runtime_projection_schedule){
#pragma omp parallel for schedule(runtime)
            for(size_t tile=0;tile<nt;tile++)work(tile);
        }else{
#pragma omp parallel for schedule(static)
            for(size_t tile=0;tile<nt;tile++)work(tile);
        }
        return;
    }
    struct alignas(64) Slot{double finish=0,cpu=0;size_t tasks=0;};
    std::vector<Slot> slots(omp_get_max_threads());
    int used=0;double begin=wp_wall();
#pragma omp parallel
    {
        int tid=omp_get_thread_num();auto&sl=slots[tid];
        if(tid==0)used=omp_get_num_threads();
        size_t count=0;double cpu0=wp_cpu();
        // nowait to capture actual finish of each individual task stream.
        if(runtime_projection_schedule){
#pragma omp for schedule(runtime) nowait
            for(size_t tile=0;tile<nt;tile++){work(tile);count++;}
        }else{
#pragma omp for schedule(static) nowait
            for(size_t tile=0;tile<nt;tile++){work(tile);count++;}
        }
        sl.finish=wp_wall();sl.cpu=wp_cpu()-cpu0;sl.tasks=count;
    }
    double end=wp_wall(),mx=0,mn=std::numeric_limits<double>::infinity(),cpu=0;size_t total=0,lo=nt,hi=0;
    for(int i=0;i<used;i++){
        auto&v=slots[i];mx=std::max(mx,v.finish);mn=std::min(mn,v.finish);cpu+=v.cpu;
        total+=v.tasks;lo=std::min(lo,v.tasks);hi=std::max(hi,v.tasks);
    }
    if(total!=nt||used<1)throw std::runtime_error("projection wait task count");
    double idle=0;for(int i=0;i<used;i++)idle+=mx-slots[i].finish;
    wait_stat.regions++;wait_stat.tasks+=nt;wait_stat.workers+=used;
    wait_stat.region_wall+=end-begin;wait_stat.work_cpu+=cpu;wait_stat.idle_est+=idle;
    wait_stat.finish_spread+=mx-mn;wait_stat.worker_task_span+=hi-lo;
}

// 16 output channels in a VNNI register. Quantized weight bits are retained;
// only a one-time 4-byte lane transpose + scale expansion is performed.
struct alignas(64) Block5x16 {
    uint8_t low[32][64], high[8][64], sc[8][16], mn[8][16];
    float d[16], dm[16];
};
struct alignas(64) Block6x16 {
    uint8_t low[32][64], high[16][64];
    int8_t sc[16][16];
    float d[16];
};
struct Packed {
    int typ, nb, nt;
    std::unique_ptr<StreamPacked> stream;
    std::vector<Block5x16, WriteFirst<Block5x16>> p5;
    std::vector<Block6x16, WriteFirst<Block6x16>> p6;
    Packed(const W &w, int offset, int rows) : typ(w.typ), nb(w.n / 256), nt((rows + 15) / 16) {
        if (typ != 13 && typ != 14)
            throw std::runtime_error("packed only Q5/Q6");
        if(getenv("LM_STREAM")){stream=std::make_unique<StreamPacked>(w,offset,rows);return;}
        if (typ == 13)
            p5.resize((size_t)nt * nb);
        else
            p6.resize((size_t)nt * nb);
        if (rows % 16) {
            if (typ == 13)
                memset(p5.data() + (size_t)(nt - 1) * nb, 0, nb * sizeof(Block5x16));
            else
                memset(p6.data() + (size_t)(nt - 1) * nb, 0, nb * sizeof(Block6x16));
        }
#pragma omp parallel for schedule(static)
        for (int tile = 0; tile < nt; tile++) {
            for (int b = 0; b < nb; b++)
                for (int r = 0; r < 16; r++) {
                    int ix = tile * 16 + r;
                    if (ix >= rows)
                        continue;
                    const uint8_t *p = w.ptr + (size_t)(ix + offset) * w.rowbytes + (typ == 13 ? 176 : 210) * b;
                    if (typ == 13) {
                        auto &out = p5[(size_t)tile * nb + b];
                        out.d[r] = f16(p);
                        out.dm[r] = f16(p + 2);
                        for (int j = 0; j < 8; j++) {
                            int sc, m;
                            scale_min(j, p + 4, sc, m);
                            out.sc[j][r] = sc;
                            out.mn[j][r] = m;
                        }
                        for (int j = 0; j < 32; j++)
                            memcpy(out.low[j] + r * 4, p + 48 + j * 4, 4);
                        for (int j = 0; j < 8; j++)
                            memcpy(out.high[j] + r * 4, p + 16 + j * 4, 4);
                    } else {
                        auto &out = p6[(size_t)tile * nb + b];
                        out.d[r] = f16(p + 208);
                        for (int j = 0; j < 16; j++)
                            out.sc[j][r] = (int8_t)p[192 + j];
                        for (int j = 0; j < 32; j++)
                            memcpy(out.low[j] + r * 4, p + j * 4, 4);
                        for (int j = 0; j < 16; j++)
                            memcpy(out.high[j] + r * 4, p + 128 + j * 4, 4);
                    }
                }
        }
    }
    inline static __m512i broadcast4(const int8_t *p) {
        int32_t v;
        memcpy(&v, p, 4);
        return _mm512_set1_epi32(v);
    }
    template <int B> void mul_tile(int tile, const Q8Block *x, float *out, int stride, int valid) const {
        __m512 acc[B];
        for (auto &s : acc)
            s = _mm512_setzero_ps();
        __m512i zero = _mm512_setzero_si512(), masklo = _mm512_set1_epi8(15), m3 = _mm512_set1_epi8(3);
        for (int b = 0; b < nb; b++) {
            __m512i sum[B], corr[B];
            for (int k = 0; k < B; k++)
                sum[k] = corr[k] = zero;
            if (typ == 13) {
                const auto &w = p5[(size_t)tile * nb + b];
                for (int j = 0; j < 8; j++) {
                    __m512i dot[B];
                    for (auto &d : dot)
                        d = zero;
                    for (int i = 0; i < 8; i++) {
                        __m512i l = _mm512_load_si512(w.low[j / 2 * 8 + i]);
                        if (j & 1)
                            l = _mm512_srli_epi16(l, 4);
                        l = _mm512_and_si512(l, masklo);
                        __m512i hi = _mm512_load_si512(w.high[i]);
                        __mmask64 mb = _mm512_test_epi8_mask(hi, _mm512_set1_epi8((int8_t)(1 << j)));
                        l = _mm512_or_si512(l, _mm512_maskz_set1_epi8(mb, 16));
                        for (int k = 0; k < B; k++)
                            dot[k] = _mm512_dpbusd_epi32(dot[k], l, broadcast4(x[k * nb + b].q + j * 32 + i * 4));
                    }
                    __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                    __m512i mn = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)w.mn[j]));
                    for (int k = 0; k < B; k++) {
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(dot[k], sc));
                        int qsum = x[k * nb + b].sums[j * 2] + x[k * nb + b].sums[j * 2 + 1];
                        corr[k] = _mm512_add_epi32(corr[k], _mm512_mullo_epi32(mn, _mm512_set1_epi32(qsum)));
                    }
                }
                __m512 d = _mm512_loadu_ps(w.d), dm = _mm512_loadu_ps(w.dm);
                for (int k = 0; k < B; k++) {
                    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]), d);
                    v = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[k]), dm, v);
                    acc[k] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[k * nb + b].d), acc[k]);
                }
            } else {
                const auto &w = p6[(size_t)tile * nb + b];
                for (int j = 0; j < 16; j++) {
                    int group = j / 2;
                    __m512i dot[B];
                    for (auto &d : dot)
                        d = zero;
                    for (int i = 0; i < 4; i++) {
                        int h = (j % 2) * 4 + i;
                        __m512i l = _mm512_load_si512(w.low[(group / 4 * 2 + group % 2) * 8 + h]);
                        if (group % 4 >= 2)
                            l = _mm512_srli_epi16(l, 4);
                        l = _mm512_and_si512(l, masklo);
                        __m512i hi = _mm512_load_si512(w.high[group / 4 * 8 + h]);
                        hi = _mm512_and_si512(_mm512_srli_epi16(hi, 2 * (group % 4)), m3);
                        l = _mm512_or_si512(l, _mm512_slli_epi16(hi, 4));
                        for (int k = 0; k < B; k++)
                            dot[k] = _mm512_dpbusd_epi32(dot[k], l, broadcast4(x[k * nb + b].q + j * 16 + i * 4));
                    }
                    __m512i sc = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)w.sc[j]));
                    for (int k = 0; k < B; k++) {
                        __m512i centered = _mm512_sub_epi32(dot[k], _mm512_set1_epi32(32 * x[k * nb + b].sums[j]));
                        sum[k] = _mm512_add_epi32(sum[k], _mm512_mullo_epi32(centered, sc));
                    }
                }
                __m512 d = _mm512_loadu_ps(w.d);
                for (int k = 0; k < B; k++) {
                    __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]), d);
                    acc[k] = _mm512_fmadd_ps(v, _mm512_set1_ps(x[k * nb + b].d), acc[k]);
                }
            }
        }
        __mmask16 mask = valid >= 16 ? 0xffff : (1u << valid) - 1;
        for (int k = 0; k < B; k++)
            _mm512_mask_storeu_ps(out + (size_t)k * stride, mask, acc[k]);
    }
    void run_tile(int tile, const Q8Block *a, int T, int rows, float *y) const {
        if(stream){stream->run_tile(tile,a,T,rows,y);return;}
        int i = 0, valid = std::min(rows - tile * 16, 16);
        static const int b = []() {
            const char *e = getenv("LM_TILE");
            return e ? atoi(e) : 4;
        }();
        if (b == 8) {
            for (; i + 7 < T; i += 8)
                mul_tile<8>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        } else if (b == 6) {
            for (; i + 5 < T; i += 6)
                mul_tile<6>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        }
        static const bool odd=getenv("LM_TILE_ODD")!=nullptr;
        if(odd&&T-i==5){mul_tile<5>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);i+=5;}
        for (; i + 3 < T; i += 4)
            mul_tile<4>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        // Adjacent columns in width-2/3 verification share each packed
        // weight vector. Per-column integer/FMA order is identical.
        if(odd&&T-i==3){mul_tile<3>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);i+=3;}
        static const bool tile2=getenv("LM_TILE2")!=nullptr;
        if(tile2)for (; i + 1 < T; i += 2)
            mul_tile<2>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
        for (; i < T; i++)
            mul_tile<1>(tile, a + (size_t)i * nb, y + (size_t)i * rows + tile * 16, rows, valid);
    }
    void matmul(const Q8Block *a, int T, int rows, float *y) const {
        projection_loop(nt,[&](size_t tile){run_tile((int)tile,a,T,rows,y);});
    }
};
} // namespace ace_native
