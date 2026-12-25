// SPDX-License-Identifier: MIT
// CPU fixed work scaling and guest steal accounting (not physical core topology).
#include <immintrin.h>
#include <omp.h>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <string>
#include <array>
#include <initializer_list>
static volatile double sink = 0;
constexpr size_t N = 1ULL << 27; // 512 MiB per array, 1.5 GiB total
constexpr long ITERS = 100000000;
static double fma(int workers) {
    double check=0, start=omp_get_wtime();
    #pragma omp parallel num_threads(workers) reduction(+:check)
    {
        const __m512 a=_mm512_set1_ps(0.99999994f), b=_mm512_set1_ps(0.00003f);
        __m512 r0=_mm512_set1_ps(1+omp_get_thread_num()),r1=_mm512_set1_ps(2),r2=_mm512_set1_ps(3),r3=_mm512_set1_ps(4),
            r4=_mm512_set1_ps(5),r5=_mm512_set1_ps(6),r6=_mm512_set1_ps(7),r7=_mm512_set1_ps(8);
        // Different initial accumulators, with eight independent chains.
        for(long i=0;i<ITERS;i++) {
            r0=_mm512_fmadd_ps(r0,a,b);r1=_mm512_fmadd_ps(r1,a,b);r2=_mm512_fmadd_ps(r2,a,b);r3=_mm512_fmadd_ps(r3,a,b);
            r4=_mm512_fmadd_ps(r4,a,b);r5=_mm512_fmadd_ps(r5,a,b);r6=_mm512_fmadd_ps(r6,a,b);r7=_mm512_fmadd_ps(r7,a,b);
        }
        check+=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(r0,r1),_mm512_add_ps(r2,r3)),_mm512_add_ps(_mm512_add_ps(r4,r5),_mm512_add_ps(r6,r7))));
    }
    double sec=omp_get_wtime()-start; sink=check;
    return workers*double(ITERS)*8*16*2/sec/1e9;
}

static std::array<long long,8> stats(){std::ifstream f("/proc/stat");std::string name;std::array<long long,8> q{};f>>name;for(auto &v:q)f>>v;return q;}
static double cpu_time(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec/1e9;}
int main(){
  omp_set_dynamic(0);
  puts("workers,trial,fma_gflops,wall_s,process_cpu_s,cpu_equivalent,guest_steal_pct,guest_busy_pct");
  int trial=0;
  for(int n:{1,2,4,6,8,9,8,6,4,2,1,8}){
    auto a=stats(); double t0=omp_get_wtime(),c0=cpu_time();double rate=fma(n);double wall=omp_get_wtime()-t0,cpu=cpu_time()-c0;
    auto b=stats();long long tot=0;for(int i=0;i<8;i++)tot+=b[i]-a[i];
    printf("%d,%d,%.3f,%.4f,%.4f,%.3f,%.3f,%.3f\n",n,++trial,rate,wall,cpu,cpu/wall,tot?100.*(b[7]-a[7])/tot:0,tot?100.*(tot-(b[3]-a[3])-(b[4]-a[4])-(b[7]-a[7]))/tot:0);fflush(stdout);
  }
}
