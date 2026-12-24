// SPDX-License-Identifier: MIT
// Synthetic, guest-observed compute and memory ceilings; not hardware counters.
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>

static volatile double sink = 0;
constexpr size_t N = 1ULL << 27; // 512 MiB per array, 1.5 GiB total
constexpr long ITERS = 30000000;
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
static double vnni(int workers) {
    uint64_t check=0;
    double start=omp_get_wtime();
    #pragma omp parallel num_threads(workers) reduction(+:check)
    {
        const __m512i a=_mm512_set1_epi8(1+omp_get_thread_num()),b=_mm512_set1_epi8(3);
        __m512i r0=_mm512_set1_epi32(1),r1=_mm512_set1_epi32(2),r2=_mm512_set1_epi32(3),r3=_mm512_set1_epi32(4),
            r4=_mm512_set1_epi32(5),r5=_mm512_set1_epi32(6),r6=_mm512_set1_epi32(7),r7=_mm512_set1_epi32(8);
        for(long i=0;i<ITERS;i++) {
            r0=_mm512_dpbusd_epi32(r0,a,b);r1=_mm512_dpbusd_epi32(r1,a,b);r2=_mm512_dpbusd_epi32(r2,a,b);r3=_mm512_dpbusd_epi32(r3,a,b);
            r4=_mm512_dpbusd_epi32(r4,a,b);r5=_mm512_dpbusd_epi32(r5,a,b);r6=_mm512_dpbusd_epi32(r6,a,b);r7=_mm512_dpbusd_epi32(r7,a,b);
        }
        // Non-saturating int32 adds wrap, intentional for this throughput test.
        check+=uint32_t(_mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(r0,r1),_mm512_add_epi32(r2,r3)),_mm512_add_epi32(_mm512_add_epi32(r4,r5),_mm512_add_epi32(r6,r7)))));
    }
    double sec=omp_get_wtime()-start;sink=double(check);
    return workers*double(ITERS)*8*64*2/sec/1e9;
}
static double read(const float* a,int workers) {
    double check=0, start=omp_get_wtime();
    #pragma omp parallel num_threads(workers) reduction(+:check)
    {
        size_t t=omp_get_thread_num(), w=omp_get_num_threads();
        size_t begin=(N/128*t/w)*128, end=(N/128*(t+1)/w)*128;
        __m512 r0=_mm512_setzero_ps(),r1=r0,r2=r0,r3=r0,r4=r0,r5=r0,r6=r0,r7=r0;
        for(size_t i=begin;i<end;i+=128) {
            r0=_mm512_add_ps(r0,_mm512_load_ps(a+i));r1=_mm512_add_ps(r1,_mm512_load_ps(a+i+16));
            r2=_mm512_add_ps(r2,_mm512_load_ps(a+i+32));r3=_mm512_add_ps(r3,_mm512_load_ps(a+i+48));
            r4=_mm512_add_ps(r4,_mm512_load_ps(a+i+64));r5=_mm512_add_ps(r5,_mm512_load_ps(a+i+80));
            r6=_mm512_add_ps(r6,_mm512_load_ps(a+i+96));r7=_mm512_add_ps(r7,_mm512_load_ps(a+i+112));
        }
        check+=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(r0,r1),_mm512_add_ps(r2,r3)),_mm512_add_ps(_mm512_add_ps(r4,r5),_mm512_add_ps(r6,r7))));
    }
    double sec=omp_get_wtime()-start;sink=check;
    return double(N)*4/sec/1e9;
}
static double triad(float* a,const float* b,const float* c,int workers) {
    double start=omp_get_wtime();
    #pragma omp parallel for simd num_threads(workers) aligned(a,b,c:64)
    for(size_t i=0;i<N;i++) a[i]=b[i]+1.2345f*c[i];
    double sec=omp_get_wtime()-start;sink=a[N/2];
    // Conventional STREAM logical byte count; excludes write allocate.
    return double(N)*12/sec/1e9;
}
int main() {
    omp_set_dynamic(0);
    float *a=(float*)aligned_alloc(64,N*4),*b=(float*)aligned_alloc(64,N*4),*c=(float*)aligned_alloc(64,N*4);
    if(!a||!b||!c)return 1;
    #pragma omp parallel for num_threads(8)
    for(size_t i=0;i<N;i++){a[i]=1; b[i]=2+(i%251)*.001f;c[i]=3+(i%241)*.001f;}
    puts("workers,trial,fp32_fma_gflops,vnni_int8_gops,read_gb_s,triad_logical_gb_s");
    for(int workers:{1,8}){
        fma(workers);vnni(workers);read(a,workers);triad(a,b,c,workers);
        for(int k=0;k<5;k++){
            double f=fma(workers),v=vnni(workers),r=read(a,workers),tr=triad(a,b,c,workers);
            printf("%d,%d,%.3f,%.3f,%.3f,%.3f\n",workers,k,f,v,r,tr);fflush(stdout);
        }
    }
    free(a);free(b);free(c);
}
