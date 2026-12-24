#pragma once
#include "quant.h"
#include "compatible.hpp"
#include <array>
#include <memory>
#include <unordered_map>
#include <omp.h>
using ace_native::W;using ace_native::Bank;using ace_native::dense;using ace_native::dequant_row;using ace_native::Q8Block;
using V=std::vector<float>;
namespace native_dit {
// Stored Q5/Q6 blocks unpack to a cache-resident 16-output-column micro-panel.
// Keep byte-sized subgroup coefficients to minimize resident weights;
// extend to 32 bits when loading in the VNNI microkernel.
struct alignas(64) KPanel {
    uint8_t v[64][64];
    alignas(64) int8_t sc[16][16],mn[16][16]; // sc signed Q6; mn unsigned 0..63 Q5
    alignas(64) float ds[16],dm[16];
};
struct Mat {
    W w;int n,m;std::unique_ptr<KPanel[]> q;std::unique_ptr<uint32_t[]> b;V f;
    bool quant=false,bfloat=false;
    Mat(const W &ww,int m0=0,int n0=0):w(ww),n(n0?n0:ww.n),m(m0?m0:int(ww.rows)) {
        if((size_t)n*m!=size_t(w.n)*w.rows)throw std::runtime_error("reshape");
        quant=w.typ==13||w.typ==14; bfloat=w.typ==30;
    }
    void prepare() {
        if(quant){
            if(q)return;
            int nb=n/256,oc=(m+15)/16;
            q.reset(new KPanel[(size_t)nb*oc]);
#pragma omp parallel for schedule(static)
            for(int g=0;g<oc;g++)for(int block=0;block<nb;block++){
                auto& a=q[(size_t)g*nb+block];memset(&a,0,sizeof(a));
                for(int j=0;j<16 && g*16+j<m;j++){
                    const auto* p=w.ptr+(size_t)(g*16+j)*w.rowbytes+block*(w.typ==13?176:210);
                    a.ds[j]=ace_native::f16(p+(w.typ==13?0:208));a.dm[j]=w.typ==13?ace_native::f16(p+2):0;
                    for(int sub=0;sub<16;sub++){
                        int sc,mn=0;
                        if(w.typ==13)ace_native::scale_min(sub/2,p+4,sc,mn);else sc=(int8_t)p[192+sub];
                        a.sc[sub][j]=(int8_t)sc;a.mn[sub][j]=(int8_t)mn;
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
        } else if(f.empty())f=dense(w);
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
inline uint16_t rn_bf(float v){uint32_t u;memcpy(&u,&v,4);return (u+0x7fffu+((u>>16)&1u))>>16;}
static std::vector<Q8Block> quant_rows(const V&x,int K,int T){
    int nb=K/256;
    constexpr int M=4; // padded for the default 4-row kernel
    std::vector<Q8Block>a((size_t)((T+M-1)/M*M)*nb);
#pragma omp parallel for
    for(int i=0;i<T*nb;i++)ace_native::quant8(x.data()+(size_t)i*256,a.data()+i,256);
    return a;
}
static V project(Mat& mat,const V& x,int T,const std::vector<Q8Block>* shared=nullptr){
    int K=mat.n,O=mat.m;
    if((size_t)T*K!=x.size())throw std::runtime_error("project shape");
    V y((size_t)T*O);
    if(T<4 && mat.quant&&!mat.q) {
        int nb=K/256;std::vector<Q8Block> a((size_t)T*nb);
#pragma omp parallel for
        for(int t=0;t<T;t++)ace_native::quant8(x.data()+(size_t)t*K,a.data()+(size_t)t*nb,K);
#pragma omp parallel for
        for(int c=0;c<O;c++)for(int t=0;t<T;t++)y[(size_t)t*O+c]=ace_native::dot_raw(mat.w.ptr+(size_t)c*mat.w.rowbytes,x.data()+(size_t)t*K,a.data()+(size_t)t*nb,K,mat.w.typ);
        return y;
    }
    if(mat.bfloat){
        std::vector<uint16_t> a((size_t)T*K);
#pragma omp parallel for
        for(size_t i=0;i<a.size();i++)a[i]=rn_bf(x[i]);
        // Partition output groups, not token rows: each row of BF16 weights
        // remains resident while all tokens reuse it. Preserve exact dot order.
#pragma omp parallel for schedule(static)
        for(int group=0;group<(O+7)/8;group++){
            int first=group*8,last=std::min(O,first+8);
            for(int t=0;t<T;t++)for(int c=first;c<last;c++)
                y[(size_t)t*O+c]=dot_bf_compatible((const uint16_t*)mat.w.ptr+(size_t)c*K,a.data()+(size_t)t*K,K);
        }
        return y;
    }
    mat.prepare();
    constexpr int M=4;int groups=(O+15)/16;
    if(mat.quant){
        int nb=K/256;
        std::vector<Q8Block> own; if(!shared)own=quant_rows(x,K,T);
        const auto& a=shared?*shared:own;
        int parts=groups<8?8:1;parts=std::min(parts,(T+M-1)/M);
#pragma omp parallel for schedule(static)
        for(int job=0;job<groups*parts;job++){
            int g=job/parts,o=16*g,part=job%parts,count=std::min(16,O-o),step=(T+M-1)/M;
            auto* p=mat.q.get()+(size_t)g*nb;
            for(int bi=part*step/parts;bi<(part+1)*step/parts;bi++){
                int t=bi*M;auto* x8=a.data()+(size_t)t*nb;auto* dst=y.data()+(size_t)t*O+o;
                if(mat.w.typ==14)kernel_q<M,true>(p,x8,nb,dst,O,std::min(M,T-t),count);
                else kernel_q<M,false>(p,x8,nb,dst,O,std::min(M,T-t),count);
            }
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
}
