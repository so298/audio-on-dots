#include "../mat.hpp"
#include <random>
#include <iostream>
#include <chrono>
using namespace native_dit;
// Experiment: fold each subgroup's integer scale into signed 16-bit weights.
// Q6 centering can be folded too; Q5 affine min remains independent. This is
// mathematically exact integer arithmetic, but trades VNNI8 density for VNNI16.
struct alignas(64) WP16 {
    int16_t v[128][32];
    int16_t co[4][32];
    float ds[16],dm[16];
};
struct alignas(64) A16 {int16_t v[256];int16_t sums[8];float d;};
static std::vector<WP16> pack(const Mat&m){
    int K=m.n/256,G=(m.m+15)/16;std::vector<WP16> out((size_t)K*G);
#pragma omp parallel for
    for(int i=0;i<K*G;i++){
        const auto& a=m.q[i];auto& b=out[i];bool q6=m.w.typ==14;
        memcpy(b.ds,a.ds,64);memcpy(b.dm,a.dm,64);memcpy(b.co,a.co,sizeof(b.co));
        for(int z=0;z<256;z++)for(int j=0;j<16;j++){
            int w=a.v[z/4][4*j+z%4];if(q6)w-=32;
            b.v[z/2][2*j+z%2]=w*a.sc[z/16][j];
        }
    }return out;
}
static std::vector<A16> packa(const std::vector<Q8Block>&a){
    std::vector<A16> out(a.size());
#pragma omp parallel for
    for(size_t i=0;i<a.size();i++){
        auto&x=a[i];auto&y=out[i];
        for(int k=0;k<256;k+=32)_mm512_store_si512(y.v+k,_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(x.q+k))));
        memcpy(y.sums,x.sum32,16);y.d=x.d;
    }return out;
}
template<int M,bool Q6>
__attribute__((noinline)) static void kern(const WP16*p,const A16*x,float* out,bool add){
    __m512i qs[M];
#pragma GCC unroll 24
    for(int t=0;t<M;t++)qs[t]=_mm512_setzero_si512();
    for(int k=0;k<128;k++){
        auto wt=_mm512_load_si512(p->v[k]);
#pragma GCC unroll 24
        for(int t=0;t<M;t++)qs[t]=dot_s16_s16_mem(qs[t],wt,x[t].v+2*k);
    }
    auto ds=_mm512_load_ps(p->ds),dm=_mm512_load_ps(p->dm);
    for(int t=0;t<M;t++){
        __m512 pp=_mm512_mul_ps(_mm512_cvtepi32_ps(qs[t]),ds);
        if constexpr(!Q6){__m512i co=_mm512_setzero_si512();
            for(int g=0;g<4;g++)co=dot_s16_s16_mem(co,_mm512_load_si512(p->co[g]),x[t].sums+2*g);
            pp=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(co),dm,pp);}
        _mm512_store_ps(out+16*t,_mm512_fmadd_ps(pp,_mm512_set1_ps(x[t].d),add?_mm512_load_ps(out+16*t):_mm512_setzero_ps()));
    }
}
template<int M,bool Q6>
static V run(const std::vector<WP16>&p,const std::vector<A16>&a,int K,int O,int T,int TB){
  V y((size_t)T*O);int G=(O+15)/16,AT=(T+47)/48*48;TB=TB/M*M;int chunks=(T+TB-1)/TB;
#pragma omp parallel
  {
    std::vector<float> mem((TB+M+4)*16+16);
    float* tmp=(float*)(((uintptr_t)mem.data()+63)&~uintptr_t(63));
#pragma omp for schedule(static)
    for(int job=0;job<G*chunks;job++){
       int g=job/chunks,t0=(job%chunks)*TB,t1=std::min(T,t0+TB);
       for(int b=0;b<K;b++)for(int t=t0;t<t1;t+=M)kern<M,Q6>(&p[(size_t)g*K+b],&a[(size_t)b*AT+t],tmp+(t-t0)*16,b>0);
       __mmask16 mask=(1u<<std::min(16,O-g*16))-1u;
       for(int t=t0;t<t1;t++)_mm512_mask_storeu_ps(y.data()+(size_t)t*O+g*16,mask,_mm512_load_ps(tmp+(t-t0)*16));
    }
  }return y;
}
int main(int argc,char**argv){
 if(argc!=6)return 1;
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]),K=w.n/256,O=w.rows;Mat m(w);
 V x((size_t)T*w.n);std::mt19937 rng(31);std::normal_distribution<float>r;for(float&f:x)f=r(rng);
 auto aq=quant_rows(x,w.n,T);m.prepare();auto wp=pack(m);auto a=packa(aq);auto ref=project(m,x,T,&aq);
 for(int M:{8,12,16,24})for(int TB:{48,96,192}){
  auto f=[&](){if(w.typ==14){
   if(M==8)return run<8,true>(wp,a,K,O,T,TB);if(M==12)return run<12,true>(wp,a,K,O,T,TB);if(M==16)return run<16,true>(wp,a,K,O,T,TB);return run<24,true>(wp,a,K,O,T,TB);
  }else{
   if(M==8)return run<8,false>(wp,a,K,O,T,TB);if(M==12)return run<12,false>(wp,a,K,O,T,TB);if(M==16)return run<16,false>(wp,a,K,O,T,TB);return run<24,false>(wp,a,K,O,T,TB);
  }};
  auto y=f();size_t diff=0;for(size_t i=0;i<ref.size();i++)diff+=ref[i]!=y[i];double best=1e9;for(int r=0;r<3;r++){double st=omp_get_wtime();y=f();best=std::min(best,omp_get_wtime()-st);}
  std::cout<<"M "<<M<<" T "<<TB<<" sec "<<best<<" diff "<<diff<<std::endl;
 }
}
