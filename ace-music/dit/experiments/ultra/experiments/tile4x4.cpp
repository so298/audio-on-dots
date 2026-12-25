// Exact matrix microkernel experiment: each ZMM represents 4 tokens × 4
// output channels, Q8 and weight panels both hold four adjacent dwords.
#include "../mat.hpp"
#include <random>
#include <iostream>
using namespace native_dit;
struct alignas(64) X4 {
    uint32_t q[64][4],sum[8][4],sum32[4][4];
    float d[4];
};
struct alignas(64) W4 {
    uint32_t q[64][4];int32_t sc[16][4];uint32_t co[8][4];float d[4],dm[4];
};
static std::vector<X4> pack4a(const std::vector<Q8Block>&a,int K,int T){
    int AT=(T+47)/48*48,P=(T+15)/16*4; // padded to 16 tokens
    std::vector<X4> out((size_t)K*P);
#pragma omp parallel for
    for(int i=0;i<K*P;i++){
        int b=i/P,g=i%P;auto& y=out[i];
        for(int t=0;t<4;t++){
            const auto& x=a[(size_t)b*AT+4*g+t];y.d[t]=x.d;
            for(int k=0;k<64;k++)memcpy(&y.q[k][t],x.q+4*k,4);
            for(int k=0;k<8;k++)memcpy(&y.sum[k][t],x.sums+2*k,4);
            for(int k=0;k<4;k++)memcpy(&y.sum32[k][t],x.sum32+2*k,4);
        }
    }
    return out;
}
static std::vector<W4> pack4w(const Mat&m){
    int K=m.n/256,O=m.m,G=(O+15)/16*4;std::vector<W4> out((size_t)K*G);
#pragma omp parallel for
    for(int i=0;i<K*G;i++){
        int b=i%K,g=i/K;auto& y=out[i];
        for(int j=0;j<4;j++){
            int c=g*4+j;if(c>=O)continue;const auto& w=m.q[(size_t)(c/16)*K+b];int off=c%16;
            y.d[j]=w.ds[off];y.dm[j]=w.dm[off];
            for(int k=0;k<64;k++)memcpy(&y.q[k][j],w.v[k]+4*off,4);
            for(int k=0;k<16;k++)y.sc[k][j]=w.sc[k][off];
            for(int k=0;k<8;k++)memcpy(&y.co[k][j],w.co[k]+2*off,4);
        }
    }
    return out;
}
static inline __m512i ww4(const void*p){return _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)p));}
static inline __m512i xx4(const void*p){
    __m512i a=_mm512_castsi128_si512(_mm_load_si128((const __m128i*)p));
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3),a);
}
template<int M,int N,bool Q6>
__attribute__((noinline)) static void k4(const W4*w,const X4*x,int K,float* out,bool add){
    __m512i q[M][N];
#pragma GCC unroll 4
    for(int t=0;t<M;t++)for(int o=0;o<N;o++)q[t][o]=_mm512_setzero_si512();
    constexpr int SG=Q6?4:8,NG=64/SG;
    for(int g=0;g<NG;g++){
        __m512i s[M][N];
#pragma GCC unroll 4
        for(int t=0;t<M;t++)for(int o=0;o<N;o++)s[t][o]=_mm512_setzero_si512();
#pragma GCC unroll 8
        for(int k=0;k<SG;k++){
            __m512i wt[N],xt[M];
#pragma GCC unroll 4
            for(int o=0;o<N;o++)wt[o]=ww4(w[(size_t)o*K].q[g*SG+k]);
#pragma GCC unroll 4
            for(int t=0;t<M;t++)xt[t]=xx4(x[t].q[g*SG+k]);
#pragma GCC unroll 4
            for(int t=0;t<M;t++)
#pragma GCC unroll 4
                for(int o=0;o<N;o++)s[t][o]=_mm512_dpbusd_epi32(s[t][o],wt[o],xt[t]);
        }
#pragma GCC unroll 4
        for(int o=0;o<N;o++){
            auto sc=ww4(w[(size_t)o*K].sc[g*(Q6?1:2)]);
#pragma GCC unroll 4
            for(int t=0;t<M;t++)q[t][o]=_mm512_add_epi32(q[t][o],_mm512_mullo_epi32(s[t][o],sc));
        }
    }
    for(int t=0;t<M;t++)for(int o=0;o<N;o++){
        const auto& w0=w[(size_t)o*K];__m512i corr=_mm512_setzero_si512();
        for(int g=0;g<NG/2;g++)corr=_mm512_dpwssd_epi32(corr,ww4(w0.co[g]),xx4(Q6?x[t].sum[g]:x[t].sum32[g]));
        if constexpr(Q6)q[t][o]=_mm512_sub_epi32(q[t][o],_mm512_slli_epi32(corr,5));
        auto v=_mm512_mul_ps(_mm512_cvtepi32_ps(q[t][o]),_mm512_castsi512_ps(ww4(w0.d)));
        if constexpr(!Q6)v=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr),_mm512_castsi512_ps(ww4(w0.dm)),v);
        float* y=out+(t*N+o)*16;
        _mm512_store_ps(y,_mm512_fmadd_ps(v,_mm512_castsi512_ps(xx4(x[t].d)),add?_mm512_load_ps(y):_mm512_setzero_ps()));
    }
}
template<int M,int N,bool Q6>
static V run4(const std::vector<W4>&w,const std::vector<X4>&x,int K,int O,int T,int TB){
    int P=(T+15)/16*4,G=(O+4*N-1)/(4*N);TB=std::max(M,TB/4/M*M);int chunks=(P+TB-1)/TB;
    V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float> buf((size_t)(TB+M)*N*16+16);float*tmp=(float*)(((uintptr_t)buf.data()+63)&~uintptr_t(63));
#pragma omp for schedule(static)
        for(int job=0;job<G*chunks;job++){
            int g=job/chunks,t0=(job%chunks)*TB,t1=std::min(P,t0+TB);
            for(int b=0;b<K;b++)
                for(int t=t0;t<t1;t+=M)
                    k4<M,N,Q6>(&w[(size_t)g*N*K+b],&x[(size_t)b*P+t],K,tmp+(t-t0)*N*16,b>0);
            for(int t=t0;t<t1;t++){
                for(int j=0;j<4&&4*t+j<T;j++){
                    float*dst=y.data()+(size_t)(4*t+j)*O+g*4*N;
                    for(int o=0;o<N;o++)for(int c=0;c<4&&g*4*N+o*4+c<O;c++)
                        dst[o*4+c]=tmp[((t-t0)*N+o)*16+j*4+c];
                }
            }
        }
    }
    return y;
}
int main(int argc,char**argv){
 if(argc!=6)return 1;
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]),K=w.n/256,O=w.rows;Mat m(w);
 V x((size_t)T*w.n);std::mt19937 rng(31);std::normal_distribution<float>r;for(float&f:x)f=r(rng);
 auto aq=quant_rows(x,w.n,T);m.prepare();auto a=pack4a(aq,K,T);auto wp=pack4w(m);setenv("DIT_TURN","0",1);auto ref=project(m,x,T,&aq);
 for(int M:{2,4})for(int N:{2,4})for(int TB:{48,96,192,384}){
    auto f=[&](){if(w.typ==14){
      if(M==2&&N==2)return run4<2,2,true>(wp,a,K,O,T,TB);if(M==2&&N==4)return run4<2,4,true>(wp,a,K,O,T,TB);if(M==4&&N==2)return run4<4,2,true>(wp,a,K,O,T,TB);return run4<4,4,true>(wp,a,K,O,T,TB);
    }else{
      if(M==2&&N==2)return run4<2,2,false>(wp,a,K,O,T,TB);if(M==2&&N==4)return run4<2,4,false>(wp,a,K,O,T,TB);if(M==4&&N==2)return run4<4,2,false>(wp,a,K,O,T,TB);return run4<4,4,false>(wp,a,K,O,T,TB);
    }};
    auto y=f();size_t diff=0;for(size_t i=0;i<ref.size();i++)diff+=ref[i]!=y[i];std::vector<double> times;
    for(int r=0;r<3;r++){double st=omp_get_wtime();y=f();times.push_back(omp_get_wtime()-st);}
    std::sort(times.begin(),times.end());std::cout<<"M "<<M<<" N "<<N<<" T "<<TB<<" sec "<<times[1]<<" diff "<<diff<<std::endl;
 }
}
