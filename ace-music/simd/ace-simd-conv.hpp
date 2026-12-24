// ACE VAE CPU convolution. Row-major channel planes; output not transposed.
// 8 output channels by 32 adjacent spatial positions per register tile.
// Float32 accumulate, optional BF16 RNE pair input and weight multiply.
// Only the contiguous-time, unit stride/dilation, single batch case is intercepted.
// The unmodified GGML path remains for all other shapes and unsupported CPUs.
#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__F16C__)
#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <memory>
#include <cstdio>
namespace acekern {
constexpr int M=8, N=32;
static inline uint16_t b16(float f) {
    uint32_t u; memcpy(&u,&f,4); return uint16_t((u + 0x7fff + ((u>>16)&1))>>16);
}
struct D {
    int w,h,oc,ic,kw,kh,ow,oh,px,py,sh,sc,dc,k,kp;
    const float* x; const void* weight; float* out; bool f16;
};
static inline float wf(const D& d, size_t at) {
    return d.f16 ? _cvtsh_ss(((const uint16_t*)d.weight)[at]) : ((const float*)d.weight)[at];
}
template<bool BF>
static void packw(const D& d, int g, uint32_t *dst){
    const int n=std::min(M,d.oc-g*M);
    for(int z=0; z<d.kp; z++)
        for(int j=0;j<M;j++){
            uint32_t a=0;
            if(j<n){
                size_t off=(size_t)(M*g+j)*d.k + z*(BF?2:1);
                auto v=wf(d,off);
                if constexpr(BF){a=b16(v);if(2*z+1<d.k)a|=uint32_t(b16(wf(d,off+1)))<<16;}
                else memcpy(&a,&v,4);
            }
            *dst++=a;
        }
}
// Load 16 adjacent patches, checking image and plugin's view strides. Fast path
// in the interior. In a flattened patch tile straddling two rows, gather just the edge.
static inline __m512 x16(const D& d,int zi,int p){
    if (zi>=d.k) return _mm512_setzero_ps();
    int rx=zi%d.kw-d.px, ry=(zi/d.kw)%d.kh-d.py, c=zi/(d.kw*d.kh);
    int px=p%d.ow, py=p/d.ow, sx=px+rx,sy=py+ry;
    const float *a=d.x+(size_t)c*d.sc;
    if(px+16<=d.ow && p+16<=d.ow*d.oh){
        if (sy<0||sy>=d.h) return _mm512_setzero_ps();
        auto row=a+(size_t)sy*d.sh;
        if(sx>=0 && sx+16<=d.w) return _mm512_loadu_ps(row+sx);
    }
    alignas(64) float tmp[16]={};
    for(int i=0;i<16 && p+i<d.ow*d.oh;i++){
        int xx=(p+i)%d.ow+rx, yy=(p+i)/d.ow+ry;
        if(xx>=0 && xx<d.w && yy>=0 && yy<d.h) tmp[i]=a[(size_t)yy*d.sh+xx];
    }
    return _mm512_load_ps(tmp);
}
template<bool BF>
static inline __m512i xpack(const D& d,int z,int p){
    if constexpr (BF) {
        __m256i lo=(__m256i)_mm512_cvtneps_pbh(x16(d,z*2,p));
        __m256i hi=(__m256i)_mm512_cvtneps_pbh(x16(d,z*2+1,p));
        return _mm512_or_si512(_mm512_cvtepu16_epi32(lo),_mm512_slli_epi32(_mm512_cvtepu16_epi32(hi),16));
    } else return _mm512_castps_si512(x16(d,z,p));
}
template<bool BF,int ROWS>
__attribute__((noinline)) static void core(const uint32_t* __restrict__ w,const uint32_t* __restrict__ x,
                          int k,float* __restrict__ out,int ldc,int valid,bool partial=false){
    __m512 acc[ROWS][2];
    auto mask=[](int v){return (__mmask16)((1u<<std::clamp(v,0,16))-1u);};
    for(int m=0;m<ROWS;m++){
        if(!partial)acc[m][0]=acc[m][1]=_mm512_setzero_ps();
        else {const float* y=out+(size_t)ldc*m;acc[m][0]=_mm512_maskz_loadu_ps(mask(valid),y);
            acc[m][1]=valid>16?_mm512_maskz_loadu_ps(mask(valid-16),y+16):_mm512_setzero_ps();}
    }
    for(int z=0;z<k;z++, w+=M,x+=N){
        __m512i a=_mm512_loadu_si512(x), b=_mm512_loadu_si512(x+16);
        #pragma GCC unroll 8
        for(int m=0;m<ROWS;m++){
            __m512i ww=_mm512_set1_epi32(w[m]);
            if constexpr(BF){
                acc[m][0]=_mm512_dpbf16_ps(acc[m][0],(__m512bh)a,(__m512bh)ww);
                acc[m][1]=_mm512_dpbf16_ps(acc[m][1],(__m512bh)b,(__m512bh)ww);
            } else {
                acc[m][0]=_mm512_fmadd_ps(_mm512_castsi512_ps(a),_mm512_castsi512_ps(ww),acc[m][0]);
                acc[m][1]=_mm512_fmadd_ps(_mm512_castsi512_ps(b),_mm512_castsi512_ps(ww),acc[m][1]);
            }
        }
    }

    for(int m=0;m<ROWS;m++){
        if(valid==N){_mm512_storeu_ps(out,acc[m][0]);_mm512_storeu_ps(out+16,acc[m][1]);}
        else{_mm512_mask_storeu_ps(out,mask(valid),acc[m][0]);if(valid>16)_mm512_mask_storeu_ps(out+16,mask(valid-16),acc[m][1]);}
        out+=ldc;
    }
}
template<bool BF>
static void compute(const D& d,const ggml_compute_params* t, uint32_t* wt, uint32_t* xb) {
    const int ith=t->ith,nth=t->nth,G=(d.oc+M-1)/M,P=d.ow*d.oh, pt=(P+N-1)/N;
    for(int g=ith;g<G;g+=nth)packw<BF>(d,g,wt+(size_t)g*d.kp*M);
    ggml_barrier(t->threadpool);
    const int cap=std::max(1, std::min(64,int((t->wsize-64)/(d.kp*N*4))));
    for(int start=0;start<pt;start+=cap){
        int len=std::min(cap,pt-start);
        for(int j=ith;j<len*d.kp;j+=nth){
            int b=j/d.kp,z=j%d.kp,p=(start+b)*N;
            uint32_t* x=xb+(size_t)j*N;
            _mm512_storeu_si512(x,xpack<BF>(d,z,p));
            _mm512_storeu_si512(x+16,xpack<BF>(d,z,p+16));
        }
        ggml_barrier(t->threadpool);
        // Cycle contiguous (g,p) macrotiles among workers. An 8-channel pack of
        // weights and up to eight X panels normally fit in the per-core L2.
        const int kblock=getenv("ACE_KBLOCK")?std::max(0,atoi(getenv("ACE_KBLOCK"))):0;
        if(kblock && d.oc>=M) {
            constexpr int GS=8; // 64 output channels, 32 samples.
            for(int job=ith;job<len*((G+GS-1)/GS);job+=nth){
                int bin=job/((G+GS-1)/GS), g0=(job%((G+GS-1)/GS))*GS;
                int p=(start+bin)*N,num=std::min(N,P-p);
                for(int z0=0;z0<d.kp;z0+=kblock){
                    const int kz=std::min(kblock,d.kp-z0);
                    const auto* x=xb+((size_t)bin*d.kp+z0)*N;
                    for(int g=g0;g<std::min(G,g0+GS);g++){
                        auto pw=wt+((size_t)g*d.kp+z0)*M;
                        auto y=d.out+(size_t)g*M*d.dc+p;int rr=std::min(M,d.oc-g*M);
                        if(rr==M) core<BF,M>(pw,x,kz,y,d.dc,num,z0>0);
                        else for(int i=0;i<rr;i++)core<BF,1>(pw+i,x,kz,y+i*d.dc,d.dc,num,z0>0);
                    }
                }
            }
            ggml_barrier(t->threadpool);continue;
        }
        int per=8;
        for(int job=ith;job<G*((len+per-1)/per);job+=nth){
            int g = job/((len+per-1)/per), b0=job%((len+per-1)/per)*per;
            int rr=std::min(M,d.oc-g*M); const uint32_t* pw=wt+(size_t)g*d.kp*M;
            for(int b=b0; b<std::min(len,b0+per);b++){
                int p=(start+b)*N,num=std::min(N,P-p);
                const uint32_t* x=xb+(size_t)b*d.kp*N;
                float* y=d.out+(size_t)g*M*d.dc+p;
                if(rr==M)core<BF,M>(pw,x,d.kp,y,d.dc,num);
                else if(rr==2)core<BF,2>(pw,x,d.kp,y,d.dc,num);
                else for(int i=0;i<rr;i++)core<BF,1>(pw+i,x,d.kp,y+i*d.dc,d.dc,num);
            }
        }
        ggml_barrier(t->threadpool);
    }
}
#include "final-direct.hpp"
} // namespace acekern
static bool ace_simd_conv(const ggml_compute_params* t,const ggml_tensor* ker,const ggml_tensor* src,ggml_tensor* dst) {
    const char* mode=getenv("ACE_SIMD"); if(!mode || !(strcmp(mode,"f32")==0||strcmp(mode,"bf16")==0)) return false;
    if(src->ne[3]!=1 || src->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 || src->nb[0]!=4 || dst->nb[0]!=4
       || dst->nb[1]!=size_t(dst->ne[0])*4 || dst->op_params[0]!=1 || dst->op_params[1]!=1
       || dst->op_params[4]!=1||dst->op_params[5]!=1 || !__builtin_cpu_supports("avx512bf16")) return false;
    using namespace acekern; bool bf=mode[0]=='b';
    D d{int(src->ne[0]),int(src->ne[1]),int(ker->ne[3]),int(src->ne[2]),int(ker->ne[0]),int(ker->ne[1]),int(dst->ne[0]),int(dst->ne[1]),
        dst->op_params[2],dst->op_params[3],int(src->nb[1]/4),int(src->nb[2]/4),int(dst->nb[2]/4),0,0,
        (const float*)src->data,ker->data,(float*)dst->data,ker->type==GGML_TYPE_F16};
    d.k=d.kw*d.kh*d.ic;d.kp=bf?(d.k+1)/2:d.k;
    if(t->wsize<64+(size_t)d.kp*N*4) return false;
    const auto t0=std::chrono::steady_clock::now();
    if(d.oc==2 && d.kw==7 && d.kh==7 && d.ow==d.w && d.oh==d.h && d.px==3 && d.py==3 && t->wsize>=size_t(d.k*8) && !getenv("ACE_GENERIC_HEAD")){
        final_conv(d,t);
        if(!t->ith && getenv("ACE_PROFILE"))fprintf(stderr,"[simd] direct-f32 P=%dx%d in=%d out=2 k=7x7 %.6fs\n",d.ow,d.oh,d.ic,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
        return true;
    }
    uint32_t *w=nullptr;
    if(!t->ith){w=new uint32_t[(size_t)((d.oc+M-1)/M)*d.kp*M];memcpy(t->wdata,&w,sizeof(w));}
    ggml_barrier(t->threadpool);memcpy(&w,t->wdata,sizeof(w));
    auto x=(uint32_t*)((char*)t->wdata+64);
    if(bf) compute<true>(d,t,w,x); else compute<false>(d,t,w,x);
    if(!t->ith){delete[] w;if(getenv("ACE_PROFILE"))fprintf(stderr,"[simd] %s P=%dx%d in=%d out=%d k=%dx%d %.6fs\n",mode,d.ow,d.oh,d.ic,d.oc,d.kw,d.kh,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());}
    return true;
}

#else
static bool ace_simd_conv(const ggml_compute_params*,const ggml_tensor*,const ggml_tensor*,ggml_tensor*){return false;}
#endif
