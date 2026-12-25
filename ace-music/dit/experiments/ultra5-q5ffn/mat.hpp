#pragma once
#include "quant.h"
#include "compatible.hpp"
#include "write_first.h"
#include "float-write-first.h"
#include <array>
#include <memory>
#include <unordered_map>
#include <omp.h>
using ace_native::W;using ace_native::Bank;using ace_native::dense;using ace_native::dequant_row;using ace_native::Q8Block;
using V=std::vector<float,ace_native::FloatWriteFirst<float>>;
static inline V vdense(const W&w){V v(w.rows*w.n);for(size_t i=0;i<w.rows;i++)dequant_row(w,i,v.data()+i*w.n);return v;}
namespace native_dit {
using Q8Rows=std::vector<Q8Block,ace_native::WriteFirst<Q8Block>>;
// Stored Q5/Q6 blocks unpack to a cache-resident 16-output-column micro-panel.
// Keep byte-sized subgroup coefficients to minimize resident weights;
// extend to 32 bits when loading in the VNNI microkernel.
struct alignas(64) KPanel {
    uint8_t v[64][64];
    alignas(64) int8_t sc[16][16],mn[16][16]; // sc signed Q6; mn unsigned 0..63 Q5
    alignas(64) int16_t co[8][32]; // pairwise min coefficients (Q5) or scales (Q6)
    alignas(64) float ds[16],dm[16];
};
#include "turn-struct.hpp"
#include "weight-pack.hpp"
struct Mat {
    W w;int n,m;std::unique_ptr<KPanel[]> q;std::unique_ptr<uint32_t[]> b;V f;
    std::vector<WB> turn;int turn_m=0;bool quant=false,bfloat=false;
    Mat(const W &ww,int m0=0,int n0=0):w(ww),n(n0?n0:ww.n),m(m0?m0:int(ww.rows)) {
        if((size_t)n*m!=size_t(w.n)*w.rows)throw std::runtime_error("reshape");
        quant=w.typ==13||w.typ==14; bfloat=w.typ==30;
    }
    void prepare_turn(int M){
        if(!turn.empty()&&turn_m==M)return;
        turn.clear();turn_m=M;int K=n/256,G=(m+M-1)/M;turn.resize((size_t)G*K*M);
        const bool q6=w.typ==14;const int bytes=q6?210:176;
        bool simd=getenv("DIT_WEIGHT_PACK")&&atoi(getenv("DIT_WEIGHT_PACK"));
#pragma omp parallel for schedule(static)
        for(int c=0;c<m;c++)for(int b=0;b<K;b++){
            auto& o=turn[((size_t)(c/M)*K+b)*M+c%M];
            const auto* p=w.ptr+(size_t)c*w.rowbytes+b*bytes;
            if(simd){pack_wb_simd(o,p,q6);continue;}
            o.d=ace_native::f16(p+(q6?208:0));o.dm=q6?0:ace_native::f16(p+2);
            int16_t mn[8]={};for(int sub=0;sub<16;sub++){
                int sc,m=0;if(q6)sc=(int8_t)p[192+sub];else ace_native::scale_min(sub/2,p+4,sc,m);
                o.sc[sub]=sc;if(!q6)mn[sub/2]=m;
            }
            memcpy(o.mn,mn,16);int sum=0;
            for(int k=0;k<64;k++){
                int8_t buf[4];
                for(int l=0;l<4;l++){
                    int z=k*4+l,u=z/32,i=z%32,code;
                    if(!q6)code=((p[48+(u/2)*32+i]>>(4*(u%2)))&15)|(((p[16+i]>>u)&1)<<4);
                    else {int g=u/4,r=u%4;code=(((p[g*64+(r%2)*32+i]>>(4*(r/2)))&15)|(((p[128+g*32+i]>>(2*r))&3)<<4))-32;}
                    buf[l]=code;sum+=code*o.sc[z/16];
                }
                memcpy(o.q+k,buf,4);
            }
            o.off=sum*128;
        }
    }
    void prepare() {
        if(quant){
            if(q)return;
            int nb=n/256,oc=(m+15)/16;
            q.reset(new KPanel[(size_t)nb*oc]);
            bool simd=getenv("DIT_WEIGHT_PACK")&&atoi(getenv("DIT_WEIGHT_PACK"));
#pragma omp parallel for schedule(static)
            for(int g=0;g<oc;g++)for(int block=0;block<nb;block++){
                auto& a=q[(size_t)g*nb+block];
                if(simd&&(g+1)*16<=m){pack_kpanel_simd(a,w,g,block);continue;}
                memset(&a,0,sizeof(a));
                for(int j=0;j<16 && g*16+j<m;j++){
                    const auto* p=w.ptr+(size_t)(g*16+j)*w.rowbytes+block*(w.typ==13?176:210);
                    a.ds[j]=ace_native::f16(p+(w.typ==13?0:208));a.dm[j]=w.typ==13?ace_native::f16(p+2):0;
                    for(int sub=0;sub<16;sub++){
                        int sc,mn=0;
                        if(w.typ==13)ace_native::scale_min(sub/2,p+4,sc,mn);else sc=(int8_t)p[192+sub];
                        a.sc[sub][j]=(int8_t)sc;a.mn[sub][j]=(int8_t)mn;
                        if(w.typ==14)a.co[sub/2][2*j+sub%2]=int16_t(sc);
                        else if(sub%2==0)a.co[sub/4][2*j+(sub/2)%2]=int16_t(mn);
                        for(int k=0;k<16;k++){
                            int z=sub*16+k,u=z/32,i=z%32,code;
                            if(w.typ==13)code=((p[48+(u/2)*32+i]>>(4*(u%2)))&15)|(((p[16+i]>>u)&1)<<4);
                            else {
                                int g2=u/4,r=u%4;
                                code=((p[g2*64+(r%2)*32+i]>>(4*(r/2)))&15)|(((p[128+g2*32+i]>>(2*r))&3)<<4);
                            }
                            a.v[z/4][4*j+(z%4)]=uint8_t(code);
                        }
                    }
                }
            }
        } else if(bfloat){
            if(b)return;
            int nb=(n+1)/2,oc=(m+15)/16;b.reset(new uint32_t[(size_t)oc*nb*16]);
            auto* src=(const uint16_t*)w.ptr;
#pragma omp parallel for schedule(static)
            for(int g=0;g<oc;g++)for(int k=0;k<nb;k++)for(int j=0;j<16;j++){
                int c=g*16+j;uint32_t p=0;if(c<m){p=src[(size_t)c*n+2*k];if(2*k+1<n)p|=uint32_t(src[(size_t)c*n+2*k+1])<<16;}
                b[((size_t)g*nb+k)*16+j]=p;
            }
        } else if(f.empty())f=vdense(w);
    }
};
static inline __m512i ext(const int8_t* p){return _mm512_cvtepi8_epi32(_mm_load_si128((const __m128i*)p));}
static inline uint32_t word(const int8_t*p){uint32_t a;memcpy(&a,p,4);return a;}
template<int M,bool Q6>
static inline void kernel_q(const KPanel* p,const Q8Block* a,int K,float* dst,int ldc,int count,int oc){
    __m512 out[M];for(int t=0;t<M;t++)out[t]=_mm512_setzero_ps();
    for(int b=0;b<K;b++,p++){
        __m512i qs[M],ms[M];
        for(int t=0;t<M;t++)qs[t]=ms[t]=_mm512_setzero_si512();
        // Q5 scale shared across two 16-value subgroups; combine all eight
        // VNNI dwords of each such group before multiplying.
        constexpr int SG=Q6?16:32;
        for(int g=0;g<256/SG;g++){
            __m512i d[M];for(int t=0;t<M;t++)d[t]=_mm512_setzero_si512();
            for(int k=0;k<SG/4;k++){
                const __m512i w=_mm512_load_si512(p->v[g*(SG/4)+k]);
#pragma GCC unroll 4
                for(int t=0;t<M;t++)d[t]=_mm512_dpbusd_epi32(d[t],w,_mm512_set1_epi32(word(a[(size_t)t*K+b].q+g*SG+k*4)));
            }
            __m512i s=ext(p->sc[g*(SG/16)]),mn=ext(p->mn[g*(SG/16)]);
#pragma GCC unroll 4
            for(int t=0;t<M;t++){
                const auto& x=a[(size_t)t*K+b];
                int sum=x.sums[g*(SG/16)];if constexpr(!Q6)sum+=x.sums[2*g+1];
                if constexpr(Q6)d[t]=_mm512_sub_epi32(d[t],_mm512_set1_epi32(32*sum));
                qs[t]=_mm512_add_epi32(qs[t],_mm512_mullo_epi32(d[t],s));
                if constexpr(!Q6)ms[t]=_mm512_add_epi32(ms[t],_mm512_mullo_epi32(_mm512_set1_epi32(sum),mn));
            }
        }
        __m512 d=_mm512_load_ps(p->ds),dm=_mm512_load_ps(p->dm);
#pragma GCC unroll 4
        for(int t=0;t<M;t++){
            auto x=_mm512_set1_ps(a[(size_t)t*K+b].d);
            __m512 pp=_mm512_mul_ps(_mm512_cvtepi32_ps(qs[t]),d);
            if constexpr(!Q6)pp=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(ms[t]),dm,pp);
            out[t]=_mm512_fmadd_ps(pp,x,out[t]);
        }
    }
    __mmask16 mask=(1u<<oc)-1u;
    for(int t=0;t<count;t++)_mm512_mask_storeu_ps(dst+(size_t)t*ldc,mask,out[t]);
}
// Force hardware m32 broadcast in the dot instruction rather than a
// separate VPBROADCASTD (GCC does not fold the integer broadcast in this loop).
typedef uint32_t alias32 __attribute__((__may_alias__));
static inline __m512i dot_u8_s8_mem(__m512i acc,__m512i w,const void*x){
    const auto* m=(const alias32*)x;
    asm("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(acc) : "v"(w),"m"(*m));
    return acc;
}
static inline __m512i dot_s16_s16_mem(__m512i acc,__m512i w,const void*x){
    const auto* m=(const alias32*)x;
    asm("vpdpwssd %2%{1to16%}, %1, %0" : "+v"(acc) : "v"(w),"m"(*m));
    return acc;
}
#include "turn-kernel.hpp"
// New exact K-blocked microkernel. Min/zero-point corrections are separate
// VNNI16 dot products, independent of the high-volume VNNI8 multiply loop.
// This cuts register pressure and removes a multiply/add from each Q subgroup.
template<int M,bool Q6>
__attribute__((noinline)) static void kernel_panel(const KPanel* p,const Q8Block* a,int blocks,int at,
                                                   float* dst,bool add,bool complete=true){
    // Loading/storing the FP32 accumulator at each K panel rather than
    // preserving M accumulators through the integer loop frees M ZMMs.
    for(int b=0;b<blocks;b++,p++,a+=at){
        __m512i qs[M];
#pragma GCC unroll 8
        for(int t=0;t<M;t++)qs[t]=_mm512_setzero_si512();
        constexpr int SG=Q6?16:32,NG=256/SG;
        for(int g=0;g<NG;g++){
            __m512i d[M];
#pragma GCC unroll 8
            for(int t=0;t<M;t++)d[t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<SG/4;k++){
                const __m512i w=_mm512_load_si512(p->v[g*(SG/4)+k]);
#pragma GCC unroll 8
                for(int t=0;t<M;t++)d[t]=dot_u8_s8_mem(d[t],w,a[t].q+g*SG+k*4);
            }
            const __m512i s=ext(p->sc[g*(SG/16)]);
#pragma GCC unroll 8
            for(int t=0;t<M;t++)qs[t]=_mm512_add_epi32(qs[t],_mm512_mullo_epi32(d[t],s));
        }
        const __m512 d=_mm512_load_ps(p->ds),dm=_mm512_load_ps(p->dm);
#pragma GCC unroll 8
        for(int t=0;t<M;t++){
            const int16_t* sums=Q6?a[t].sums:a[t].sum32;
            __m512i corr=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<NG/2;k++){
                corr=dot_s16_s16_mem(corr,_mm512_load_si512(p->co[k]),sums+2*k);
            }
            if constexpr(Q6)qs[t]=_mm512_sub_epi32(qs[t],_mm512_slli_epi32(corr,5));
            __m512 pp=_mm512_mul_ps(_mm512_cvtepi32_ps(qs[t]),d);
            if constexpr(!Q6)pp=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr),dm,pp);
            __m512 old=(add||b)?_mm512_load_ps(dst+t*16):_mm512_setzero_ps();
            _mm512_store_ps(dst+t*16,_mm512_fmadd_ps(pp,_mm512_set1_ps(a[t].d),old));
        }
    }
}
template<int M,bool Q6>
__attribute__((noinline)) static void kernel_panel_acc(const KPanel* p,const Q8Block* a,int blocks,int at,
                                                   float* dst,bool add,bool complete=true){
    // Keep exact FP32 partial sums in registers over a short K tile.
    __m512 acc[M];
#pragma GCC unroll 8
    for(int t=0;t<M;t++)acc[t]=add?_mm512_load_ps(dst+t*16):_mm512_setzero_ps();
    for(int b=0;b<blocks;b++,p++,a+=at){
        __m512i qs[M];
#pragma GCC unroll 8
        for(int t=0;t<M;t++)qs[t]=_mm512_setzero_si512();
        constexpr int SG=Q6?16:32,NG=256/SG;
        for(int g=0;g<NG;g++){
            __m512i d[M];
#pragma GCC unroll 8
            for(int t=0;t<M;t++)d[t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<SG/4;k++){
                const __m512i w=_mm512_load_si512(p->v[g*(SG/4)+k]);
#pragma GCC unroll 8
                for(int t=0;t<M;t++)d[t]=dot_u8_s8_mem(d[t],w,a[t].q+g*SG+k*4);
            }
            const __m512i s=ext(p->sc[g*(SG/16)]);
#pragma GCC unroll 8
            for(int t=0;t<M;t++)qs[t]=_mm512_add_epi32(qs[t],_mm512_mullo_epi32(d[t],s));
        }
        const __m512 d=_mm512_load_ps(p->ds),dm=_mm512_load_ps(p->dm);
#pragma GCC unroll 8
        for(int t=0;t<M;t++){
            const int16_t* sums=Q6?a[t].sums:a[t].sum32;
            __m512i corr=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<NG/2;k++){
                corr=dot_s16_s16_mem(corr,_mm512_load_si512(p->co[k]),sums+2*k);
            }
            if constexpr(Q6)qs[t]=_mm512_sub_epi32(qs[t],_mm512_slli_epi32(corr,5));
            __m512 pp=_mm512_mul_ps(_mm512_cvtepi32_ps(qs[t]),d);
            if constexpr(!Q6)pp=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr),dm,pp);
            acc[t]=_mm512_fmadd_ps(pp,_mm512_set1_ps(a[t].d),acc[t]);
        }
    }
#pragma GCC unroll 8
    for(int t=0;t<M;t++)_mm512_store_ps(dst+t*16,acc[t]);
}
static int tuned_env(const char*name,int def,int lo,int hi){const char*s=getenv(name);return s?std::clamp(atoi(s),lo,hi):def;}
template<int M,bool Q6>
static void run_panel(const Mat& mat,const Q8Rows&a,int T,V& y){
    const int K=mat.n/256,O=mat.m,G=(O+15)/16,AT=(T+47)/48*48;
    // Tile over temporal rows, keeping intermediate FP32 results tightly
    // packed instead of updating the large, strided destination repeatedly.
    int TB=tuned_env("DIT_TBLOCK",96,M,960)/M*M,KB=tuned_env("DIT_KBLOCK",2,1,K);
    int chunks=(T+TB-1)/TB,GS=tuned_env("DIT_OC_GROUPS",2,1,8),batches=(G+GS-1)/GS;
    bool acc=tuned_env("DIT_PANEL_ACC",0,0,1)&&M<=8;
#pragma omp parallel
    {
        V temp((size_t)GS*(TB+16)*16+16);
        float* tmp=(float*)(((uintptr_t)temp.data()+63)&~uintptr_t(63));
        int plane=(TB+16)*16;
#pragma omp for schedule(static)
        for(int job=0;job<batches*chunks;job++){
            int g0=(job/chunks)*GS,g1=std::min(G,g0+GS),start=(job%chunks)*TB,end=std::min(T,start+TB);
            for(int kb=0;kb<K;kb+=KB){
                int len=std::min(K-kb,KB);
                for(int t=start;t<end;t+=M)
                    for(int g=g0;g<g1;g++){
                        const KPanel* wp=mat.q.get()+(size_t)g*K;
                        if(acc)
                            kernel_panel_acc<M,Q6>(wp+kb,a.data()+(size_t)kb*AT+t,len,AT,tmp+(g-g0)*plane+(t-start)*16,kb>0);
                        else kernel_panel<M,Q6>(wp+kb,a.data()+(size_t)kb*AT+t,len,AT,tmp+(g-g0)*plane+(t-start)*16,kb>0);
                    }
            }
            for(int g=g0;g<g1;g++){
                int valid=std::min(16,O-g*16);__mmask16 mask=(1u<<valid)-1u;
                for(int t=start;t<end;t++)_mm512_mask_storeu_ps(y.data()+(size_t)t*O+16*g,mask,_mm512_load_ps(tmp+(g-g0)*plane+(t-start)*16));
            }
        }
    }
}
template<int M>
static inline void kernel_b(const uint32_t* w,const uint32_t* x,int k,float* y,int ldc,int count,int oc){
    __m512 acc[M];for(int t=0;t<M;t++)acc[t]=_mm512_setzero_ps();
    for(int z=0;z<k;z++,w+=16){
        __m512bh ww=(__m512bh)_mm512_loadu_si512(w);
#pragma GCC unroll 4
        for(int t=0;t<M;t++)acc[t]=_mm512_dpbf16_ps(acc[t],ww,(__m512bh)_mm512_set1_epi32(x[(size_t)t*k+z]));
    }
    __mmask16 mask=(1u<<oc)-1u;
    for(int t=0;t<count;t++)_mm512_mask_storeu_ps(y+(size_t)t*ldc,mask,acc[t]);
}
#include "pair.hpp"
inline uint16_t rn_bf(float v){uint32_t u;memcpy(&u,&v,4);return (u+0x7fffu+((u>>16)&1u))>>16;}
static Q8Rows quant_rows(const V&x,int K,int T){
    int nb=K/256;
    int AT=(T+47)/48*48;
    Q8Rows a((size_t)AT*nb);
#pragma omp parallel for schedule(static)
    for(int i=0;i<AT*nb;i++){int b=i/AT,t=i%AT;auto*dst=a.data()+(size_t)b*AT+t;
        if(t<T)ace_native::quant8(x.data()+((size_t)t*nb+b)*256,dst,256);
        else memset(dst,0,sizeof(Q8Block));
    }
    return a;
}
static V project_turn_packed(Mat&mat,const APRows&a,int T){
    int K=mat.n/256,O=mat.m,M=mat.w.typ==14?16:12,TB=tuned_env("DIT_TURN_TBLOCK",96,16,960);
    M=tuned_env("DIT_TURN_M",M,4,16);if(M!=4&&M!=8&&M!=12&&M!=16)M=12;
    mat.prepare_turn(M);
    if(mat.w.typ==14){
        if(M==4)return run_turn<4,true>(mat.turn,a,K,O,T,TB);
        if(M==8)return run_turn<8,true>(mat.turn,a,K,O,T,TB);
        if(M==12)return run_turn<12,true>(mat.turn,a,K,O,T,TB);
        return run_turn<16,true>(mat.turn,a,K,O,T,TB);
    }
    if(M==4)return run_turn<4,false>(mat.turn,a,K,O,T,TB);
    if(M==8)return run_turn<8,false>(mat.turn,a,K,O,T,TB);
    if(M==12)return run_turn<12,false>(mat.turn,a,K,O,T,TB);
    return run_turn<16,false>(mat.turn,a,K,O,T,TB);
}
static inline void bf_pack_row(const float*in,uint16_t*out,int K){
    int k=0;for(;k+15<K;k+=16){
        __m512i u=_mm512_castps_si512(_mm512_loadu_ps(in+k));
        __m512i r=_mm512_add_epi32(_mm512_set1_epi32(0x7fff),_mm512_and_si512(_mm512_srli_epi32(u,16),_mm512_set1_epi32(1)));
        _mm256_storeu_si256((__m256i*)(out+k),_mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u,r),16)));
    }
    for(;k<K;k++)out[k]=rn_bf(in[k]);
}
static std::vector<uint16_t> bf_pack_rows(const V&x,int K,int T){
    int TP=(T+7)/8*8;std::vector<uint16_t>a((size_t)TP*K);
#pragma omp parallel for schedule(static)
    for(int t=0;t<T;t++)bf_pack_row(x.data()+(size_t)t*K,a.data()+(size_t)t*K,K);
    return a;
}
// GDN consumes the same normalized h as Q8_K (QKV and z) and BF16
// (small a/b projections). Produce both representations per 256-wide block
// in one worker, preserving scalar BF16 RN and Q8_K quantization.
static std::pair<Q8Rows,std::vector<uint16_t>> quant_bf_rows(const V&x,int K,int T){
    int nb=K/256,AT=(T+47)/48*48,TP=(T+7)/8*8;
    Q8Rows q((size_t)AT*nb);std::vector<uint16_t> bf((size_t)TP*K);
#pragma omp parallel for schedule(static)
    for(int i=0;i<AT*nb;i++){
        int b=i/AT,t=i%AT;auto*d=q.data()+(size_t)b*AT+t;
        if(t<T){
            const float*src=x.data()+(size_t)t*K+256*b;
            ace_native::quant8(src,d,256);bf_pack_row(src,bf.data()+(size_t)t*K+256*b,256);
        }else memset(d,0,sizeof(Q8Block));
    }
    return {std::move(q),std::move(bf)};
}
static V project_bf_packed(const Mat&mat,const std::vector<uint16_t>&a,int T){
    int K=mat.n,O=mat.m;constexpr int MB=8;
    if(!mat.bfloat||a.size()<(size_t)((T+MB-1)/MB*MB)*K)throw std::runtime_error("BF16 packed shape");
    V y((size_t)T*O);
    int groups=(O+7)/8,steps=(T+MB-1)/MB;
    int parts=(tuned_env("DIT_BF_SPLIT",0,0,1)&&groups<omp_get_max_threads()&&K%64==0)
        ?std::min(steps,(omp_get_max_threads()+groups-1)/groups):1;
#pragma omp parallel for schedule(static)
    for(int job=0;job<groups*parts;job++){
        int group=job/parts,part=job%parts,first=group*8,last=std::min(O,first+8);
        if(K%64==0)for(int bi=part*steps/parts;bi<(part+1)*steps/parts;bi++){
            int t=bi*MB;
            for(int c=first;c<last;c++)dot_bf_batch<MB>((const uint16_t*)mat.w.ptr+(size_t)c*K,a.data()+(size_t)t*K,K,std::min(MB,T-t),y.data()+(size_t)t*O+c,O);
        }
        else for(int t=0;t<T;t++)for(int c=first;c<last;c++)
            y[(size_t)t*O+c]=dot_bf_compatible((const uint16_t*)mat.w.ptr+(size_t)c*K,a.data()+(size_t)t*K,K);
    }
    return y;
}
static std::pair<V,V> project_bf_dual_small(const Mat&ma,const Mat&mb,const std::vector<uint16_t>&a,int T){
    constexpr int MB=8;int K=ma.n,O=ma.m;
    if(!ma.bfloat||!mb.bfloat||K!=mb.n||O!=mb.m||K%64||a.size()<(size_t)((T+MB-1)/MB*MB)*K)
        throw std::runtime_error("BF16 dual small shape");
    V y((size_t)T*O),z(y.size());int groups=(O+7)/8,steps=(T+MB-1)/MB;
    int parts=std::min(steps,std::max(1,(omp_get_max_threads()+2*groups-1)/(2*groups)));
#pragma omp parallel for schedule(static)
    for(int job=0;job<2*groups*parts;job++){
        int which=job/(groups*parts),group=(job/parts)%groups,part=job%parts;
        const Mat&w=which?mb:ma;float*out=which?z.data():y.data();
        int first=group*8,last=std::min(O,first+8);
        for(int bi=part*steps/parts;bi<(part+1)*steps/parts;bi++){
            int t=bi*MB;
            for(int c=first;c<last;c++)dot_bf_batch<MB>((const uint16_t*)w.w.ptr+(size_t)c*K,a.data()+(size_t)t*K,
                K,std::min(MB,T-t),out+(size_t)t*O+c,O);
        }
    }
    return {std::move(y),std::move(z)};
}
static V project(Mat& mat,const V& x,int T,const Q8Rows* shared=nullptr,const APRows* packed=nullptr){
    int K=mat.n,O=mat.m;
    if((size_t)T*K!=x.size())throw std::runtime_error("project shape");
    if(T<4 && mat.quant&&!mat.q) {
        V y((size_t)T*O);
        int nb=K/256;Q8Rows a((size_t)T*nb);
#pragma omp parallel for
        for(int t=0;t<T;t++)ace_native::quant8(x.data()+(size_t)t*K,a.data()+(size_t)t*nb,K);
#pragma omp parallel for
        for(int c=0;c<O;c++)for(int t=0;t<T;t++)y[(size_t)t*O+c]=ace_native::dot_raw(mat.w.ptr+(size_t)c*mat.w.rowbytes,x.data()+(size_t)t*K,a.data()+(size_t)t*nb,K,mat.w.typ);
        return y;
    }
    if(mat.bfloat){
        auto a=bf_pack_rows(x,K,T);
        return project_bf_packed(mat,a,T);
    }
    const int turnmode=tuned_env("DIT_TURN",2,0,2);
    if(mat.quant && (turnmode==1||(turnmode==2&&mat.w.typ==14))){
        APRows own;
        if(!packed){
            if(!shared&&tuned_env("DIT_DIRECT_QPACK",0,0,1))own=quant_pack_direct(x,mat.n,T);
            else{
                Q8Rows qown;if(!shared)qown=quant_rows(x,mat.n,T);
                own=pack_act(shared?*shared:qown,mat.n/256,T);
            }
        }
        return project_turn_packed(mat,packed?*packed:own,T);
    }
    V y((size_t)T*O);
    mat.prepare();
    constexpr int M=4;int groups=(O+15)/16;
    if(mat.quant){
        int nb=K/256;
        Q8Rows own; if(!shared)own=quant_rows(x,K,T);
        const auto& a=shared?*shared:own;
        int m=tuned_env("DIT_MTILE",8,4,16);
        if(mat.w.typ==14){
            if(m==16)run_panel<16,true>(mat,a,T,y);else if(m==12)run_panel<12,true>(mat,a,T,y);else if(m==8)run_panel<8,true>(mat,a,T,y);else if(m==6)run_panel<6,true>(mat,a,T,y);else run_panel<4,true>(mat,a,T,y);
        }else{
            if(m==16)run_panel<16,false>(mat,a,T,y);else if(m==12)run_panel<12,false>(mat,a,T,y);else if(m==8)run_panel<8,false>(mat,a,T,y);else if(m==6)run_panel<6,false>(mat,a,T,y);else run_panel<4,false>(mat,a,T,y);
        }
    } else if(mat.bfloat){
        int k=(K+1)/2;std::vector<uint32_t>a((size_t)((T+M-1)/M*M)*k);
#pragma omp parallel for
        for(int t=0;t<T;t++)for(int z=0;z<k;z++){
            auto* p=x.data()+(size_t)t*K;uint32_t v=rn_bf(p[z*2]);if(z*2+1<K)v|=uint32_t(rn_bf(p[z*2+1]))<<16;a[(size_t)t*k+z]=v;}
        int parts=groups<8?std::min(8,(T+M-1)/M):1;
#pragma omp parallel for schedule(static)
        for(int job=0;job<groups*parts;job++){
            int g=job/parts,part=job%parts,step=(T+M-1)/M,o=g*16;
            for(int bi=part*step/parts;bi<(part+1)*step/parts;bi++){
                int t=bi*M;
                kernel_b<M>(mat.b.get()+(size_t)g*k*16,a.data()+(size_t)t*k,k,y.data()+(size_t)t*O+o,O,std::min(M,T-t),std::min(16,O-o));
            }
        }
    }else {
#pragma omp parallel for collapse(2)
        for(int t=0;t<T;t++)for(int c=0;c<O;c++)y[(size_t)t*O+c]=dot_compatible(mat.f.data()+(size_t)c*K,x.data()+(size_t)t*K,K);
    }
    return y;
}
#include "ffn-fuse.hpp"
}
