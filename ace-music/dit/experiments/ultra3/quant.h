#pragma once
#include "bank.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <limits>
namespace ace_native {
inline float f16(const void* p){uint16_t u;memcpy(&u,p,2);return _cvtsh_ss(u);}
inline float bf16(const void* p){uint16_t u;memcpy(&u,p,2);uint32_t v=(uint32_t)u<<16;float f;memcpy(&f,&v,4);return f;}
inline void scale_min(int j,const uint8_t*q,int&sc,int&m){
    if(j<4){sc=q[j]&63;m=q[j+4]&63;}
    else{sc=(q[j+4]&15)|((q[j-4]>>6)<<4);m=(q[j+4]>>4)|((q[j]>>6)<<4);}
}
inline void dequant_row(const W&w,size_t row,float*dst) {
    if(row>=w.rows)throw std::runtime_error("row outside tensor");
    const uint8_t*p=w.ptr+row*w.rowbytes;const int n=w.n;
    if(w.typ==0){memcpy(dst,p,n*4);return;}
    if(w.typ==1||w.typ==30){for(int i=0;i<n;i++)dst[i]=w.typ==1?f16(p+2*i):bf16(p+2*i);return;}
    int bs=w.typ==12?144:w.typ==13?176:210;
    for(int bi=0;bi<n/256;bi++,p+=bs,dst+=256){
      if(w.typ==12||w.typ==13){float d=f16(p),dm=f16(p+2);const uint8_t*sm=p+4,*hi=p+16,*lo=hi+(w.typ==13?32:0);
        for(int j=0;j<8;j++){int sc,m;scale_min(j,sm,sc,m);float ds=d*sc,dms=dm*m;
          for(int i=0;i<32;i++){int v=(lo[(j/2)*32+i]>>(4*(j%2)))&15;if(w.typ==13)v+=((hi[i]>>j)&1)*16;dst[j*32+i]=ds*v-dms;}}}
      else {float d=f16(p+208);const uint8_t*lo=p,*hi=p+128;const int8_t*sc=(const int8_t*)(p+192);
        for(int j=0;j<8;j++)for(int i=0;i<32;i++){
          int gr=j/4,r=j%4;int q=(lo[gr*64+(r%2)*32+i]>>(4*(r/2)))&15;q|=((hi[gr*32+i]>>(2*r))&3)<<4;
          dst[j*32+i]=d*sc[j*2+i/16]*(q-32);}}
    }
}
inline std::vector<float> dense(const W&w){std::vector<float>v(w.rows*w.n);for(size_t i=0;i<w.rows;i++)dequant_row(w,i,v.data()+i*w.n);return v;}
struct Q8Block {float d;alignas(64) int8_t q[256];int16_t sums[16];int16_t sum32[8];};
inline void quant8_ref(const float*x,Q8Block*y,int n){
  for(int b=0;b<n/256;b++,x+=256){
    auto& a=y[b];float m=0,am=0;
    __m512 mmax=_mm512_setzero_ps();
    for(int j=0;j<256;j+=16)mmax=_mm512_max_ps(mmax,_mm512_abs_ps(_mm512_loadu_ps(x+j)));
    am=_mm512_reduce_max_ps(mmax);
    if(am>0.f)for(int j=0;j<256;j+=16){
        unsigned mask=_mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x+j)),_mm512_set1_ps(am),_CMP_EQ_OQ);
        if(mask){m=x[j+__builtin_ctz(mask)];break;}
    }
    if(am==0){a.d=0;memset(a.q,0,256);memset(a.sums,0,32);memset(a.sum32,0,16);continue;}
    float inv=-127.f/m;a.d=1.f/inv;__m512 v=_mm512_set1_ps(inv);
    for(int i=0;i<16;i++){
        __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x+i*16),v));
        q=_mm512_min_epi32(q,_mm512_set1_epi32(127));a.sums[i]=(int16_t)_mm512_reduce_add_epi32(q);
        _mm_storeu_si128((__m128i*)(a.q+i*16),_mm512_cvtsepi32_epi8(q));
    }
    for(int i=0;i<8;i++)a.sum32[i]=a.sums[2*i]+a.sums[2*i+1];
  }
}
// Exact block quantizer. Keep four independent max chains, preserve the
// first-absolute-max sign, round/saturate in the original order. VNNI sums
// the already packed bytes in four-lane groups; no approximation.
inline void quant8_fast(const float*x,Q8Block*y,int n){
    for(int b=0;b<n/256;b++,x+=256){
        auto&a=y[b];
        __m512 mm[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};
        for(int i=0;i<16;i++)mm[i%4]=_mm512_max_ps(mm[i%4],_mm512_abs_ps(_mm512_loadu_ps(x+16*i)));
        float am=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(mm[0],mm[1]),_mm512_max_ps(mm[2],mm[3])));
        if(!std::isfinite(am)){quant8_ref(x,&a,256);continue;}
        if(am==0){a.d=0;memset(a.q,0,256);memset(a.sums,0,32);memset(a.sum32,0,16);continue;}
        float m=0;auto maxv=_mm512_set1_ps(am);
        for(int i=0;i<16;i++){
            unsigned mask=_mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x+16*i)),maxv,_CMP_EQ_OQ);
            if(mask){m=x[16*i+__builtin_ctz(mask)];break;}
        }
        float inv=-127.f/m;
        if(!std::isfinite(inv)){quant8_ref(x,&a,256);continue;}
        a.d=1.f/inv;auto scale=_mm512_set1_ps(inv);auto hi=_mm512_set1_epi32(127);
        const auto ones=_mm512_set1_epi8(1);
        for(int i=0;i<256;i+=64){
            __m128i q[4];
#pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto z=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x+i+16*j),scale));
                z=_mm512_min_epi32(z,hi);
                q[j]=_mm512_cvtsepi32_epi8(z);
            }
            auto packed=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(q[0]),q[1],1),q[2],2),q[3],3);
            _mm512_store_si512(a.q+i,packed);
            auto sum=_mm512_dpbusd_epi32(_mm512_setzero_si512(),ones,packed);
            sum=_mm512_add_epi32(sum,_mm512_shuffle_epi32(sum,(_MM_PERM_ENUM)_MM_SHUFFLE(2,3,0,1)));
            sum=_mm512_add_epi32(sum,_mm512_shuffle_epi32(sum,(_MM_PERM_ENUM)_MM_SHUFFLE(1,0,3,2)));
            auto z=_mm512_maskz_compress_epi32(0x1111,sum);
            _mm_storel_epi64((__m128i*)(a.sums+i/16),_mm_packs_epi32(_mm512_castsi512_si128(z),_mm_setzero_si128()));
        }
        for(int i=0;i<8;i++)a.sum32[i]=a.sums[2*i]+a.sums[2*i+1];
    }
}
inline void quant8(const float*x,Q8Block*y,int n){
    static bool fast=[](){auto e=getenv("DIT_QUANT_FAST");return e&&atoi(e)!=0;}();
    if(fast)quant8_fast(x,y,n);else quant8_ref(x,y,n);
}
inline __m512i join(__m256i lo,__m256i hi){return _mm512_inserti64x4(_mm512_castsi256_si512(lo),hi,1);}
inline float dot_k(const uint8_t*p,const Q8Block*a,int n,int typ){
    __m512 acc=_mm512_setzero_ps();float offs=0;
    const __m256i mask=_mm256_set1_epi8(15);
    for(int b=0;b<n/256;b++){
      auto &x=a[b];__m512i sum=_mm512_setzero_si512();
      if(typ==12||typ==13){
        float d=f16(p)*x.d,dm=f16(p+2)*x.d;const uint8_t*sc=p+4;const uint8_t*l=p+(typ==13?48:16);
        __m256i h=typ==13?_mm256_loadu_si256((const __m256i*)(p+16)):_mm256_setzero_si256();int corr=0;
        for(int j=0;j<4;j++){
           int s0,m0,s1,m1;scale_min(j*2,sc,s0,m0);scale_min(j*2+1,sc,s1,m1);
           corr+=m0*(x.sums[j*4]+x.sums[j*4+1])+m1*(x.sums[j*4+2]+x.sums[j*4+3]);
           __m256i l0=_mm256_loadu_si256((const __m256i*)(l+j*32)),l1=_mm256_and_si256(_mm256_srli_epi16(l0,4),mask);l0=_mm256_and_si256(l0,mask);
           if(typ==13){__m256i h0=_mm256_and_si256(h,_mm256_set1_epi8((int8_t)(1<<(2*j))));
             __m256i h1=_mm256_and_si256(h,_mm256_set1_epi8((int8_t)(2<<(2*j))));
             l0=_mm256_or_si256(l0,_mm256_andnot_si256(_mm256_cmpeq_epi8(h0,_mm256_setzero_si256()),_mm256_set1_epi8(16)));
             l1=_mm256_or_si256(l1,_mm256_andnot_si256(_mm256_cmpeq_epi8(h1,_mm256_setzero_si256()),_mm256_set1_epi8(16)));}
           __m512i x8=_mm512_load_si512((const void*)(x.q+j*64));__m512i qv=_mm512_dpbusd_epi32(_mm512_setzero_si512(),join(l0,l1),x8);
           __m512i scales=join(_mm256_set1_epi32(s0),_mm256_set1_epi32(s1));sum=_mm512_add_epi32(sum,_mm512_mullo_epi32(qv,scales));
        }
        acc=_mm512_fmadd_ps(_mm512_set1_ps(d),_mm512_cvtepi32_ps(sum),acc);offs-=dm*corr;p+=typ==13?176:144;
      }else{
        float d=f16(p+208)*x.d;const int8_t*s=(const int8_t*)(p+192);int corr=0;
        for(int g=0;g<2;g++){
          __m256i h=_mm256_loadu_si256((const __m256i*)(p+128+g*32));
          for(int j=0;j<4;j+=2){
            __m256i l0=_mm256_loadu_si256((const __m256i*)(p+g*64)),l1=_mm256_loadu_si256((const __m256i*)(p+g*64+32));
            if(j){l0=_mm256_srli_epi16(l0,4);l1=_mm256_srli_epi16(l1,4);}
            l0=_mm256_and_si256(l0,mask);l1=_mm256_and_si256(l1,mask);
            __m256i m3=_mm256_set1_epi8(3);
            l0=_mm256_or_si256(l0,_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h,2*j),m3),4));
            l1=_mm256_or_si256(l1,_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h,2*(j+1)),m3),4));
            int ix=g*8+j*2;__m512i s1=_mm512_set_epi32(s[ix+3],s[ix+3],s[ix+3],s[ix+3],s[ix+2],s[ix+2],s[ix+2],s[ix+2],
                                                       s[ix+1],s[ix+1],s[ix+1],s[ix+1],s[ix],s[ix],s[ix],s[ix]);
            __m512i xv=_mm512_load_si512((const void*)(x.q+ix*16));
            __m512i v=_mm512_dpbusd_epi32(_mm512_setzero_si512(),join(l0,l1),xv);
            sum=_mm512_add_epi32(sum,_mm512_mullo_epi32(v,s1));
            for(int q=0;q<4;q++)corr+=(int)s[ix+q]*x.sums[ix+q];
          }}
        acc=_mm512_fmadd_ps(_mm512_set1_ps(d),_mm512_cvtepi32_ps(sum),acc);offs-=32*d*corr;p+=210;
      }
    }
    return _mm512_reduce_add_ps(acc)+offs;
}
inline float dot_f(const float*a,const float*b,int n){
    __m512 s=_mm512_setzero_ps();int i=0;for(;i+15<n;i+=16)s=_mm512_fmadd_ps(_mm512_loadu_ps(a+i),_mm512_loadu_ps(b+i),s);
    float v=_mm512_reduce_add_ps(s);for(;i<n;i++)v+=a[i]*b[i];return v;
}
inline float dot_raw(const uint8_t*p,const float*x,const Q8Block*q,int n,int typ){
    if(typ>=12&&typ<=14)return dot_k(p,q,n,typ);
    if(typ==0)return dot_f((const float*)p,x,n);
    float s=0;for(int i=0;i<n;i++)s+=(typ==1?f16(p+i*2):bf16(p+i*2))*x[i];return s;
}
}
