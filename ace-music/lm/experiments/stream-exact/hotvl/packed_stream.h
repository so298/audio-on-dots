// Lossless, load-interleaved Q5_K/Q6_K layout for AVX512 VNNI.
// Each input quad's high bit vector is adjacent to each low-nibble vector.
// Integer group sums, scales, minimum corrections and FP32 block FMA order
// are exactly those of the legacy native packed implementation.
#pragma once
#include "quant.h"
#include "write_first.h"
#include <omp.h>
namespace ace_native {
struct alignas(64) StreamSlice5 {
    union{uint8_t hi[64];uint64_t masks[8];};
    uint8_t lo[4][64];
};
struct alignas(64) StreamBlock5 {
    StreamSlice5 slices[8];
    uint8_t sc[8][16];
    union {uint8_t mn[8][16];uint8_t mn4[2][64];};
    // Keep the original half bits; conversion to float is exact.
    uint16_t d[16],dm[16];
};
struct alignas(64) StreamSlice6 {
    union{uint8_t hi[64];uint64_t masks[4][2];};
    uint8_t lo[2][64];
};
struct alignas(64) StreamBlock6 {
    StreamSlice6 slices[2][8];
    union {int8_t sc[16][16];int8_t sc4[4][64];};
    float d[16];
};
static_assert(sizeof(StreamBlock5)==2880,"Q5 stream compact size");
static_assert(sizeof(StreamBlock6)==3392,"Q6 stream size");
class StreamPacked {
public:
    int typ,nb,nt;
    bool corr5=getenv("LM_STREAM_CORR5")!=nullptr;
    bool corr6=getenv("LM_STREAM_CORR6")!=nullptr;
    bool prep5=getenv("LM_STREAM_PREP_SUMS")!=nullptr;
    bool signedlo=getenv("LM_STREAM_SIGNED_LO")!=nullptr;
    bool fast5=getenv("LM_STREAM_HOT5")!=nullptr,fast6=getenv("LM_STREAM_HOT6")!=nullptr;
    bool vl5=getenv("LM_STREAM_VL5")!=nullptr,vl6=getenv("LM_STREAM_VL6")!=nullptr;
    bool mask5=getenv("LM_STREAM_MASK5")!=nullptr,mask6=getenv("LM_STREAM_MASK6")!=nullptr;
    int pf=getenv("LM_STREAM_PREFETCH")?atoi(getenv("LM_STREAM_PREFETCH")):0;
    int pfstride=getenv("LM_STREAM_PREFETCH_STRIDE")?atoi(getenv("LM_STREAM_PREFETCH_STRIDE")):0;
    bool pft0=getenv("LM_STREAM_PREFETCH_T0")!=nullptr;
    int q5_group_hint=getenv("LM_STREAM_Q5_GROUP")?atoi(getenv("LM_STREAM_Q5_GROUP")):0;
    int q6_group_hint=getenv("LM_STREAM_Q6_GROUP")?atoi(getenv("LM_STREAM_Q6_GROUP")):0;
    std::vector<StreamBlock5,WriteFirst<StreamBlock5>> p5;
    std::vector<StreamBlock6,WriteFirst<StreamBlock6>> p6;
    StreamPacked(const W&w,int offset,int rows):typ(w.typ),nb(w.n/256),nt((rows+15)/16){
        if(typ!=13&&typ!=14)throw std::runtime_error("stream Q5/Q6 only");
        if(w.n%256)throw std::runtime_error("stream block dims");
        if(typ==13)p5.resize((size_t)nt*nb);else p6.resize((size_t)nt*nb);
#pragma omp parallel for schedule(static)
        for(int tile=0;tile<nt;tile++)for(int b=0;b<nb;b++){
            size_t ix=(size_t)tile*nb+b;
            if(typ==13){
                auto&o=p5[ix];
                if(mask5)for(auto&s:o.slices)memset(s.masks,0,sizeof(s.masks));
                for(int r=0;r<16;r++){
                    int row=tile*16+r;
                    const uint8_t*p=row<rows?w.ptr+(size_t)(row+offset)*w.rowbytes+(size_t)b*176:nullptr;
                    if(p){
                        memcpy(&o.d[r],p,2);memcpy(&o.dm[r],p+2,2);
                        for(int j=0;j<8;j++){int s,m;scale_min(j,p+4,s,m);o.sc[j][r]=s;if(corr5)o.mn4[j/4][r*4+j%4]=m;else o.mn[j][r]=m;}
                    }else{o.d[r]=o.dm[r]=0;for(int j=0;j<8;j++){o.sc[j][r]=0;if(corr5)o.mn4[j/4][r*4+j%4]=0;else o.mn[j][r]=0;}}
                    for(int i=0;i<8;i++){
                        if(mask5){
                            uint32_t h=0;if(p)memcpy(&h,p+16+i*4,4);
                            for(int j=0;j<8;j++)o.slices[i].masks[j]|=(uint64_t)_pext_u32(h>>j,0x01010101u)<<(r*4);
                        }else if(p)memcpy(o.slices[i].hi+r*4,p+16+i*4,4);else memset(o.slices[i].hi+r*4,0,4);
                        for(int j=0;j<4;j++){
                            if(p)memcpy(o.slices[i].lo[j]+r*4,p+48+(j*8+i)*4,4);
                            else memset(o.slices[i].lo[j]+r*4,0,4);
                        }
                    }
                }
            }else{
                auto&o=p6[ix];
                if(mask6)for(auto&h:o.slices)for(auto&s:h)memset(s.masks,0,sizeof(s.masks));
                for(int r=0;r<16;r++){
                    int row=tile*16+r;
                    const uint8_t*p=row<rows?w.ptr+(size_t)(row+offset)*w.rowbytes+(size_t)b*210:nullptr;
                    o.d[r]=p?f16(p+208):0.f;
                    for(int j=0;j<16;j++){int8_t v=p?(int8_t)p[192+j]:0;if(corr6)o.sc4[j/4][r*4+j%4]=signedlo?(int8_t)((int)v+128):v;else o.sc[j][r]=v;}
                    for(int half=0;half<2;half++)for(int i=0;i<8;i++){
                        auto&s=o.slices[half][i];
                        if(mask6){
                            uint32_t h=0;if(p)memcpy(&h,p+128+half*32+i*4,4);
                            for(int j=0;j<4;j++)for(int b=0;b<2;b++)
                                s.masks[j][b]|=(uint64_t)_pext_u32(h>>(2*j+b),0x01010101u)<<(r*4);
                        }else if(p)memcpy(s.hi+r*4,p+128+half*32+i*4,4);else memset(s.hi+r*4,0,4);
                        if(p){memcpy(s.lo[0]+r*4,p+half*64+i*4,4);memcpy(s.lo[1]+r*4,p+half*64+32+i*4,4);}
                        else{memset(s.lo[0]+r*4,0,4);memset(s.lo[1]+r*4,0,4);}
                    }
                }
            }
        }
    }
    size_t bytes()const{return p5.size()*sizeof(StreamBlock5)+p6.size()*sizeof(StreamBlock6);}
    static inline __m512i broad(const int8_t*p){int32_t v;memcpy(&v,p,4);return _mm512_set1_epi32(v);}
    template<int B,int Base,int G,bool CorrDot>
    static inline void q5_group(const StreamBlock5&w,const Q8Block*x,int nb,int b,__m512i (&sum)[B],__m512i (&corr)[B],bool usemask){
        __m512i dot[G][B],zero=_mm512_setzero_si512();
        for(auto&grp:dot)for(auto&v:grp)v=zero;
        __m512i mask=_mm512_set1_epi8(15),add=_mm512_set1_epi8(16);
#pragma GCC unroll 2
        for(int i=0;i<8;i++){
            const auto&s=w.slices[i];
            __m512i high;if(!usemask)high=_mm512_load_si512(s.hi);
#pragma GCC unroll 4
            for(int pair=0;pair<G/2;pair++){
                constexpr int start=Base;
                int j=Base+pair*2;
                __m512i lo=_mm512_load_si512(s.lo[j/2]);
                __m512i a=_mm512_and_si512(lo,mask),c=_mm512_and_si512(_mm512_srli_epi16(lo,4),mask);
                __mmask64 m0=usemask?(__mmask64)s.masks[j]:_mm512_test_epi8_mask(high,_mm512_set1_epi8((int8_t)(1<<j)));
                __mmask64 m1=usemask?(__mmask64)s.masks[j+1]:_mm512_test_epi8_mask(high,_mm512_set1_epi8((int8_t)(1<<(j+1))));
                a=_mm512_mask_add_epi8(a,m0,a,add);
                c=_mm512_mask_add_epi8(c,m1,c,add);
#pragma GCC unroll 8
                for(int k=0;k<B;k++){
                    const auto*q=x[k*nb+b].q+j*32+i*4;
                    dot[pair*2][k]=_mm512_dpbusd_epi32(dot[pair*2][k],a,broad(q));
                    dot[pair*2+1][k]=_mm512_dpbusd_epi32(dot[pair*2+1][k],c,broad(q+32));
                }
            }
        }
#pragma GCC unroll 8
        for(int r=0;r<G;r++){
            int j=Base+r;
            __m512i sc=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)w.sc[j]));
            __m512i mn;
            if constexpr(!CorrDot)mn=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)w.mn[j]));
#pragma GCC unroll 8
            for(int k=0;k<B;k++){
                sum[k]=_mm512_add_epi32(sum[k],_mm512_mullo_epi32(dot[r][k],sc));
                if constexpr(!CorrDot){
                    int s=x[k*nb+b].sums[j*2]+x[k*nb+b].sums[j*2+1];
                    corr[k]=_mm512_add_epi32(corr[k],_mm512_mullo_epi32(mn,_mm512_set1_epi32(s)));
                }
            }
        }
    }
    // Exact min correction with VNNI. Represent each int16 group sum s as
    // signed byte lo=(s&255)-128, hi=s>>8; s=lo+128+256*hi.
    // Four unsigned min weights occupy one VNNI lane. No per-group
    // vector multiply required and the min metadata remains 128 bytes.
    template<int B> static inline void calc_corr5(const StreamBlock5&w,const Q8Block*x,int nb,int b,__m512i (&corr)[B],bool prep,bool sign){
        __m512i z=_mm512_setzero_si512(),m0=_mm512_load_si512(w.mn4[0]),m1=_mm512_load_si512(w.mn4[1]);
        __m512i sum=z;
        if(!sign){
            sum=_mm512_dpbusd_epi32(z,m0,_mm512_set1_epi8(1));
            sum=_mm512_dpbusd_epi32(sum,m1,_mm512_set1_epi8(1));
            sum=_mm512_slli_epi32(sum,7);
        }
        // Signed-low encoding: lo=signextend8(s), hi=(s-lo)>>8.
        // s=lo+256*hi, eliminating the extra sum(min)*128 dot/correction.
        for(int k=0;k<B;k++){
            uint64_t lp,hp;
            if(prep){lp=x[k*nb+b].corr5_lo;hp=x[k*nb+b].corr5_hi;}
            else{
                __m256i s=_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)x[k*nb+b].sums),_mm256_set1_epi16(1));
                __m256i lo,hi;
                if(sign){lo=_mm256_srai_epi32(_mm256_slli_epi32(s,24),24);hi=_mm256_srai_epi32(_mm256_sub_epi32(s,lo),8);}
                else{lo=_mm256_sub_epi32(_mm256_and_si256(s,_mm256_set1_epi32(255)),_mm256_set1_epi32(128));hi=_mm256_srai_epi32(s,8);}
                lp=(uint64_t)_mm_cvtsi128_si64(_mm256_cvtsepi32_epi8(lo));
                hp=(uint64_t)_mm_cvtsi128_si64(_mm256_cvtsepi32_epi8(hi));
            }
            __m512i a=_mm512_dpbusd_epi32(z,m0,_mm512_set1_epi32((uint32_t)lp));
            a=_mm512_dpbusd_epi32(a,m1,_mm512_set1_epi32((uint32_t)(lp>>32)));
            __m512i c=_mm512_dpbusd_epi32(z,m0,_mm512_set1_epi32((uint32_t)hp));
            c=_mm512_dpbusd_epi32(c,m1,_mm512_set1_epi32((uint32_t)(hp>>32)));
            corr[k]=_mm512_add_epi32(_mm512_add_epi32(a,_mm512_slli_epi32(c,8)),sum);
        }
    }
    template<class Block> inline void prefetch_block(const std::vector<Block,WriteFirst<Block>>&v,size_t i)const{
        if(pf<=0||i+(size_t)pf>=v.size())return;
        const char*p=reinterpret_cast<const char*>(&v[i+pf]);
        size_t stride=pfstride>0?(size_t)pfstride:sizeof(Block);
        for(size_t off=0;off<sizeof(Block);off+=stride){
            if(pft0)_mm_prefetch(p+off,_MM_HINT_T0);else _mm_prefetch(p+off,_MM_HINT_T1);
        }
    }
    template<int B,bool CorrDot> void mul5_impl(int tile,const Q8Block*x,float*out,int stride,int valid)const{
        __m512 acc[B];for(auto&v:acc)v=_mm512_setzero_ps();
        for(int b=0;b<nb;b++){
            prefetch_block(p5,(size_t)tile*nb+b);
            const auto&w=p5[(size_t)tile*nb+b];
            __m512i sum[B],corr[B];for(int k=0;k<B;k++)sum[k]=corr[k]=_mm512_setzero_si512();
            // B=1 can sustain all eight independent dot accumulators. Wider
            // calls trade some high vector reuse for lower register pressure.
            int hint=q5_group_hint;
            if constexpr(B==1){
                if(hint==2){
                    q5_group<B,0,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,2,2,CorrDot>(w,x,nb,b,sum,corr,mask5);
                    q5_group<B,4,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,6,2,CorrDot>(w,x,nb,b,sum,corr,mask5);
                }else if(hint==4){
                    q5_group<B,0,4,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,4,4,CorrDot>(w,x,nb,b,sum,corr,mask5);
                }else q5_group<B,0,8,CorrDot>(w,x,nb,b,sum,corr,mask5);
            }else if constexpr(B<=3){
                if(hint==2){
                    q5_group<B,0,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,2,2,CorrDot>(w,x,nb,b,sum,corr,mask5);
                    q5_group<B,4,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,6,2,CorrDot>(w,x,nb,b,sum,corr,mask5);
                }else{q5_group<B,0,4,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,4,4,CorrDot>(w,x,nb,b,sum,corr,mask5);}
            }else{q5_group<B,0,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,2,2,CorrDot>(w,x,nb,b,sum,corr,mask5);
                 q5_group<B,4,2,CorrDot>(w,x,nb,b,sum,corr,mask5);q5_group<B,6,2,CorrDot>(w,x,nb,b,sum,corr,mask5);}
            if constexpr(CorrDot)calc_corr5<B>(w,x,nb,b,corr,prep5,signedlo);
            __m512 d=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w.d));
            __m512 dm=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w.dm));
            for(int k=0;k<B;k++){
                __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]),d);
                v=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[k]),dm,v);
                acc[k]=_mm512_fmadd_ps(v,_mm512_set1_ps(x[k*nb+b].d),acc[k]);
            }
        }
        __mmask16 m=valid>=16?0xffff:(1u<<valid)-1;
        for(int k=0;k<B;k++)_mm512_mask_storeu_ps(out+(size_t)k*stride,m,acc[k]);
    }
    // Fixed single-column, group-8, mask layout inner loop. Unlike the
    // generic tune dispatch this has no group-hint/prefetch/bitplane branches
    // in each 256-value block and no width-dependent indexing.
    template<bool Mask,bool Corr> __attribute__((noinline))
    void mul5_hot(int tile,const Q8Block*x,float*out,int valid)const {
        const StreamBlock5*wp=p5.data()+(size_t)tile*nb;
        __m512 acc=_mm512_setzero_ps();
        const __m512i mask=_mm512_set1_epi8(15),add=_mm512_set1_epi8(16),z=_mm512_setzero_si512();
        for(int b=0;b<nb;b++){
            const StreamBlock5&w=wp[b];const Q8Block&q=x[b];
            __m512i dots[8];for(auto&d:dots)d=z;
#pragma GCC unroll 2
            for(int i=0;i<8;i++){
                const auto&s=w.slices[i];
                __m512i high;
                if constexpr(!Mask)high=_mm512_load_si512(s.hi);
#pragma GCC unroll 4
                for(int j=0;j<8;j+=2){
                    __m512i lo=_mm512_load_si512(s.lo[j/2]);
                    __m512i a=_mm512_and_si512(lo,mask),c=_mm512_and_si512(_mm512_srli_epi16(lo,4),mask);
                    __mmask64 m0,m1;
                    if constexpr(Mask){m0=s.masks[j];m1=s.masks[j+1];}
                    else{m0=_mm512_test_epi8_mask(high,_mm512_set1_epi8((int8_t)(1<<j)));m1=_mm512_test_epi8_mask(high,_mm512_set1_epi8((int8_t)(1<<(j+1))));}
                    a=_mm512_mask_add_epi8(a,m0,a,add);c=_mm512_mask_add_epi8(c,m1,c,add);
                    dots[j]=_mm512_dpbusd_epi32(dots[j],a,broad(q.q+j*32+i*4));
                    dots[j+1]=_mm512_dpbusd_epi32(dots[j+1],c,broad(q.q+(j+1)*32+i*4));
                }
            }
            __m512i sum=z,corr[1]={z};
#pragma GCC unroll 8
            for(int j=0;j<8;j++){
                const __m512i sc=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)w.sc[j]));
                sum=_mm512_add_epi32(sum,_mm512_mullo_epi32(dots[j],sc));
                if constexpr(!Corr){
                    const __m512i mn=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)w.mn[j]));
                    corr[0]=_mm512_add_epi32(corr[0],_mm512_mullo_epi32(mn,_mm512_set1_epi32(q.sums[j*2]+q.sums[j*2+1])));
                }
            }
            if constexpr(Corr)calc_corr5<1>(w,x,nb,b,corr,prep5,signedlo);
            __m512 d=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w.d));
            __m512 dm=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)w.dm));
            __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(sum),d);
            v=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(corr[0]),dm,v);
            acc=_mm512_fmadd_ps(v,_mm512_set1_ps(q.d),acc);
        }
        _mm512_mask_storeu_ps(out,valid>=16?0xffff:(1u<<valid)-1,acc);
    }
    static inline __m256i broad256(const int8_t*p){int32_t v;memcpy(&v,p,4);return _mm256_set1_epi32(v);}
    // AVX512-VL / 256-bit VNNI experiment, same lossless 16-row layout.
    // Process the first and second 8-row halves independently; FP32 block
    // accumulation order is unchanged. This is a diagnostic for vector
    // width/issue behavior, not a lower-precision model.
    template<bool Mask> __attribute__((noinline))
    void mul5_vl1(int tile,const Q8Block*x,float*out,int valid)const{
        const auto*wp=p5.data()+(size_t)tile*nb;
        __m256 acc[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        const __m256i mask=_mm256_set1_epi8(15),add=_mm256_set1_epi8(16),z=_mm256_setzero_si256();
        for(int b=0;b<nb;b++){
            const auto&w=wp[b];const auto&q=x[b];
            for(int h=0;h<2;h++){
                __m256i dot[8];for(auto&d:dot)d=z;
#pragma GCC unroll 2
                for(int i=0;i<8;i++){
                    const auto&sl=w.slices[i];__m256i hi;
                    if constexpr(!Mask)hi=_mm256_load_si256((const __m256i*)(sl.hi+h*32));
#pragma GCC unroll 4
                    for(int j=0;j<8;j+=2){
                        __m256i lo=_mm256_load_si256((const __m256i*)(sl.lo[j/2]+h*32));
                        auto a=_mm256_and_si256(lo,mask),c=_mm256_and_si256(_mm256_srli_epi16(lo,4),mask);
                        __mmask32 m0,m1;
                        if constexpr(Mask){m0=(uint32_t)(sl.masks[j]>>(h*32));m1=(uint32_t)(sl.masks[j+1]>>(h*32));}
                        else {m0=_mm256_test_epi8_mask(hi,_mm256_set1_epi8((int8_t)(1<<j)));m1=_mm256_test_epi8_mask(hi,_mm256_set1_epi8((int8_t)(1<<(j+1))));}
                        a=_mm256_mask_add_epi8(a,m0,a,add);c=_mm256_mask_add_epi8(c,m1,c,add);
                        dot[j]=_mm256_dpbusd_epi32(dot[j],a,broad256(q.q+j*32+i*4));
                        dot[j+1]=_mm256_dpbusd_epi32(dot[j+1],c,broad256(q.q+(j+1)*32+i*4));
                    }
                }
                auto sum=z,corr=z;
#pragma GCC unroll 8
                for(int j=0;j<8;j++){
                    auto sc=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(w.sc[j]+h*8)));
                    auto mn=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(w.mn[j]+h*8)));
                    sum=_mm256_add_epi32(sum,_mm256_mullo_epi32(dot[j],sc));
                    corr=_mm256_add_epi32(corr,_mm256_mullo_epi32(mn,_mm256_set1_epi32(q.sums[j*2]+q.sums[j*2+1])));
                }
                auto d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w.d+h*8))),dm=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w.dm+h*8)));
                auto v=_mm256_mul_ps(_mm256_cvtepi32_ps(sum),d);
                v=_mm256_fnmadd_ps(_mm256_cvtepi32_ps(corr),dm,v);
                acc[h]=_mm256_fmadd_ps(v,_mm256_set1_ps(q.d),acc[h]);
            }
        }
        for(int h=0;h<2;h++){int n=std::min(valid-h*8,8);if(n>0)_mm256_mask_storeu_ps(out+h*8,(1u<<n)-1,acc[h]);}
    }
    template<int B> void mul5(int tile,const Q8Block*x,float*out,int stride,int valid)const{
        if constexpr(B==1){
            if(vl5&&!corr5){if(mask5)mul5_vl1<true>(tile,x,out,valid);else mul5_vl1<false>(tile,x,out,valid);return;}
            if(fast5){
                if(mask5){if(corr5)mul5_hot<true,true>(tile,x,out,valid);else mul5_hot<true,false>(tile,x,out,valid);}
                else{if(corr5)mul5_hot<false,true>(tile,x,out,valid);else mul5_hot<false,false>(tile,x,out,valid);}
                return;
            }
        }
        if(corr5)mul5_impl<B,true>(tile,x,out,stride,valid);else mul5_impl<B,false>(tile,x,out,stride,valid);
    }
    template<int G> static inline __m512i q6_mask_decode(__m512i raw,const StreamSlice6&s){
        if constexpr(G>=2)raw=_mm512_srli_epi16(raw,4);
        raw=_mm512_and_si512(raw,_mm512_set1_epi8(15));
        raw=_mm512_mask_add_epi8(raw,s.masks[G][0],raw,_mm512_set1_epi8(16));
        return _mm512_mask_add_epi8(raw,s.masks[G][1],raw,_mm512_set1_epi8(32));
    }
    template<int G> static inline __m512i q6_decode(__m512i raw,__m512i high){
        __m512i masklo=_mm512_set1_epi8(15),maskhi=_mm512_set1_epi8(48);
        if constexpr(G>=2)raw=_mm512_srli_epi16(raw,4);
        if constexpr(G==0)high=_mm512_slli_epi16(high,4);
        else if constexpr(G==1)high=_mm512_slli_epi16(high,2);
        else if constexpr(G==3)high=_mm512_srli_epi16(high,2);
        high=_mm512_and_si512(high,maskhi);
        return _mm512_ternarylogic_epi32(raw,masklo,high,0xea); // (raw&masklo)|high
    }
    template<int B,int Half,int Seg,int Base,int G,bool CorrDot>
    static inline void q6_group(const StreamBlock6&w,const Q8Block*x,int nb,int b,__m512i (&sum)[B],bool sign,bool usemask){
        __m512i dot[G][B];for(auto&grp:dot)for(auto&v:grp)v=_mm512_setzero_si512();
#pragma GCC unroll 2
        for(int i=0;i<4;i++){
            const auto&s=w.slices[Half][Seg*4+i];
            __m512i high;if(!usemask)high=_mm512_load_si512(s.hi);
            __m512i r0=_mm512_load_si512(s.lo[0]),r1=_mm512_load_si512(s.lo[1]);
            // Template constants avoid per-vector branches in decoding.
            __m512i q[G];
            if constexpr(Base==0){q[0]=(usemask?q6_mask_decode<0>(r0,s):q6_decode<0>(r0,high));q[1]=(usemask?q6_mask_decode<1>(r1,s):q6_decode<1>(r1,high));}
            if constexpr(Base==2){q[0]=(usemask?q6_mask_decode<2>(r0,s):q6_decode<2>(r0,high));q[1]=(usemask?q6_mask_decode<3>(r1,s):q6_decode<3>(r1,high));}
            if constexpr(G==4){q[2]=(usemask?q6_mask_decode<2>(r0,s):q6_decode<2>(r0,high));q[3]=(usemask?q6_mask_decode<3>(r1,s):q6_decode<3>(r1,high));}
#pragma GCC unroll 4
            for(int g=0;g<G;g++){
                constexpr int first=Half*128+Base*32+Seg*16;
#pragma GCC unroll 8
                for(int k=0;k<B;k++)dot[g][k]=_mm512_dpbusd_epi32(dot[g][k],q[g],broad(x[k*nb+b].q+first+g*32+i*4));
            }
        }
#pragma GCC unroll 4
        for(int g=0;g<G;g++){
            int j=Half*8+(Base+g)*2+Seg;
            __m512i sc;
            if constexpr(CorrDot){
                __m512i p=_mm512_load_si512(w.sc4[j/4]);
                if(sign)p=_mm512_xor_si512(p,_mm512_set1_epi8((char)128));
                switch(j&3){
                    case 0:sc=_mm512_srai_epi32(_mm512_slli_epi32(p,24),24);break;
                    case 1:sc=_mm512_srai_epi32(_mm512_slli_epi32(p,16),24);break;
                    case 2:sc=_mm512_srai_epi32(_mm512_slli_epi32(p,8),24);break;
                    default:sc=_mm512_srai_epi32(p,24);
                }
            }else sc=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)w.sc[j]));
#pragma GCC unroll 8
            for(int k=0;k<B;k++){
                __m512i v=dot[g][k];
                if constexpr(!CorrDot)v=_mm512_sub_epi32(v,_mm512_set1_epi32(32*x[k*nb+b].sums[j]));
                sum[k]=_mm512_add_epi32(sum[k],_mm512_mullo_epi32(v,sc));
            }
        }
    }
    template<int B,int H,int S,bool CorrDot> static inline void q6_segment(const StreamBlock6&w,const Q8Block*x,int nb,int b,__m512i (&sum)[B],int hint,bool sign,bool usemask){
        if constexpr(B<=3){
            if(hint==2){q6_group<B,H,S,0,2,CorrDot>(w,x,nb,b,sum,sign,usemask);q6_group<B,H,S,2,2,CorrDot>(w,x,nb,b,sum,sign,usemask);}
            else q6_group<B,H,S,0,4,CorrDot>(w,x,nb,b,sum,sign,usemask);
        }else{q6_group<B,H,S,0,2,CorrDot>(w,x,nb,b,sum,sign,usemask);q6_group<B,H,S,2,2,CorrDot>(w,x,nb,b,sum,sign,usemask);}
    }
    // Factor Q6 centering: sum sc_g*(dot_g-32*s_g)
    // = sum sc_g*dot_g - 32*sum sc_g*s_g. The latter is a
    // short VNNI byte-dot with int16 sums represented as unsigned
    // lo=s&255 and hi=(s>>8)+128; s=lo+256*hi-32768.
    template<int B> static inline void center6(const StreamBlock6&w,const Q8Block*x,int nb,int b,__m512i (&sum)[B],bool sign){
        __m512i sc[4],z=_mm512_setzero_si512(),ss=z,ones=_mm512_set1_epi8(1);
        for(int j=0;j<4;j++){sc[j]=_mm512_load_si512(w.sc4[j]);if(!sign)ss=_mm512_dpbusd_epi32(ss,ones,sc[j]);}
        if(!sign)ss=_mm512_slli_epi32(ss,15);
        for(int k=0;k<B;k++){
            __m512i lo=z,hi=z;
#pragma GCC unroll 4
            for(int j=0;j<4;j++){
                __m512i a=_mm512_set1_epi32(x[k*nb+b].corr6_lo[j]),c=_mm512_set1_epi32(x[k*nb+b].corr6_hi[j]);
                if(sign){
                    // Unsigned offset scale = signed scale +128; signed
                    // low/high sum bytes reconstruct s without carry bias.
                    lo=_mm512_dpbusd_epi32(lo,sc[j],a);
                    hi=_mm512_dpbusd_epi32(hi,sc[j],c);
                }else{
                    lo=_mm512_dpbusd_epi32(lo,a,sc[j]);
                    hi=_mm512_dpbusd_epi32(hi,c,sc[j]);
                }
            }
            __m512i offset=sign?_mm512_set1_epi32(128*x[k*nb+b].corr_sum_all):ss;
            auto corr=_mm512_sub_epi32(_mm512_add_epi32(lo,_mm512_slli_epi32(hi,8)),offset);
            sum[k]=_mm512_sub_epi32(sum[k],_mm512_slli_epi32(corr,5));
        }
    }
    template<int B,bool CorrDot> void mul6_impl(int tile,const Q8Block*x,float*out,int stride,int valid)const{
        __m512 acc[B];for(auto&v:acc)v=_mm512_setzero_ps();
        for(int b=0;b<nb;b++){
            prefetch_block(p6,(size_t)tile*nb+b);
            const auto&w=p6[(size_t)tile*nb+b];
            __m512i sum[B];for(auto&v:sum)v=_mm512_setzero_si512();
            q6_segment<B,0,0,CorrDot>(w,x,nb,b,sum,q6_group_hint,signedlo,mask6);q6_segment<B,0,1,CorrDot>(w,x,nb,b,sum,q6_group_hint,signedlo,mask6);
            q6_segment<B,1,0,CorrDot>(w,x,nb,b,sum,q6_group_hint,signedlo,mask6);q6_segment<B,1,1,CorrDot>(w,x,nb,b,sum,q6_group_hint,signedlo,mask6);
            if constexpr(CorrDot)center6<B>(w,x,nb,b,sum,signedlo);
            __m512 d=_mm512_load_ps(w.d);
            for(int k=0;k<B;k++){
                __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(sum[k]),d);
                acc[k]=_mm512_fmadd_ps(v,_mm512_set1_ps(x[k*nb+b].d),acc[k]);
            }
        }
        __mmask16 m=valid>=16?0xffff:(1u<<valid)-1;
        for(int k=0;k<B;k++)_mm512_mask_storeu_ps(out+(size_t)k*stride,m,acc[k]);
    }
    __attribute__((noinline)) void mul6_hot(int tile,const Q8Block*x,float*out,int valid)const{
        const StreamBlock6*wp=p6.data()+(size_t)tile*nb;__m512 acc=_mm512_setzero_ps();
        for(int b=0;b<nb;b++){
            const auto&w=wp[b];__m512i sum[1]={_mm512_setzero_si512()};
            q6_group<1,0,0,0,4,false>(w,x,nb,b,sum,false,false);
            q6_group<1,0,1,0,4,false>(w,x,nb,b,sum,false,false);
            q6_group<1,1,0,0,4,false>(w,x,nb,b,sum,false,false);
            q6_group<1,1,1,0,4,false>(w,x,nb,b,sum,false,false);
            __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(sum[0]),_mm512_load_ps(w.d));
            acc=_mm512_fmadd_ps(v,_mm512_set1_ps(x[b].d),acc);
        }
        _mm512_mask_storeu_ps(out,valid>=16?0xffff:(1u<<valid)-1,acc);
    }
    template<int G> static inline __m256i q6_decode_vl(__m256i raw,__m256i hi){
        if constexpr(G>=2)raw=_mm256_srli_epi16(raw,4);
        if constexpr(G==0)hi=_mm256_slli_epi16(hi,4);
        else if constexpr(G==1)hi=_mm256_slli_epi16(hi,2);
        else if constexpr(G==3)hi=_mm256_srli_epi16(hi,2);
        hi=_mm256_and_si256(hi,_mm256_set1_epi8(48));
        return _mm256_ternarylogic_epi32(raw,_mm256_set1_epi8(15),hi,0xea);
    }
    __attribute__((noinline)) void mul6_vl1(int tile,const Q8Block*x,float*out,int valid)const{
        const auto*wp=p6.data()+(size_t)tile*nb;
        __m256 acc[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};const __m256i z=_mm256_setzero_si256();
        for(int b=0;b<nb;b++){
            const auto&w=wp[b];const auto&q=x[b];
            for(int h=0;h<2;h++){
                __m256i sum=z;
                for(int half=0;half<2;half++)for(int seg=0;seg<2;seg++){
                    __m256i dot[4]={z,z,z,z};
#pragma GCC unroll 4
                    for(int i=0;i<4;i++){
                        const auto&sl=w.slices[half][seg*4+i];
                        auto hi=_mm256_load_si256((const __m256i*)(sl.hi+h*32));
                        auto r0=_mm256_load_si256((const __m256i*)(sl.lo[0]+h*32)),r1=_mm256_load_si256((const __m256i*)(sl.lo[1]+h*32));
                        const int first=half*128+seg*16+i*4;
                        dot[0]=_mm256_dpbusd_epi32(dot[0],q6_decode_vl<0>(r0,hi),broad256(q.q+first));
                        dot[1]=_mm256_dpbusd_epi32(dot[1],q6_decode_vl<1>(r1,hi),broad256(q.q+first+32));
                        dot[2]=_mm256_dpbusd_epi32(dot[2],q6_decode_vl<2>(r0,hi),broad256(q.q+first+64));
                        dot[3]=_mm256_dpbusd_epi32(dot[3],q6_decode_vl<3>(r1,hi),broad256(q.q+first+96));
                    }
#pragma GCC unroll 4
                    for(int g=0;g<4;g++){
                        int j=half*8+g*2+seg;
                        auto sc=_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w.sc[j]+h*8)));
                        auto v=_mm256_sub_epi32(dot[g],_mm256_set1_epi32(32*q.sums[j]));
                        sum=_mm256_add_epi32(sum,_mm256_mullo_epi32(v,sc));
                    }
                }
                auto v=_mm256_mul_ps(_mm256_cvtepi32_ps(sum),_mm256_load_ps(w.d+h*8));
                acc[h]=_mm256_fmadd_ps(v,_mm256_set1_ps(q.d),acc[h]);
            }
        }
        for(int h=0;h<2;h++){int n=std::min(valid-h*8,8);if(n>0)_mm256_mask_storeu_ps(out+h*8,(1u<<n)-1,acc[h]);}
    }
    template<int B> void mul6(int tile,const Q8Block*x,float*out,int stride,int valid)const{
        if constexpr(B==1){if(vl6&&!corr6&&!mask6){mul6_vl1(tile,x,out,valid);return;}if(fast6&&!corr6&&!mask6){mul6_hot(tile,x,out,valid);return;}}
        if(corr6)mul6_impl<B,true>(tile,x,out,stride,valid);else mul6_impl<B,false>(tile,x,out,stride,valid);
    }
    template<int B> void dispatch(int tile,const Q8Block*x,float*y,int stride,int valid)const{
        if(typ==13)mul5<B>(tile,x,y,stride,valid);else mul6<B>(tile,x,y,stride,valid);
    }
    void run_tile(int tile,const Q8Block*a,int T,int rows,float*y)const{
        int i=0,valid=std::min(rows-tile*16,16);
        // Keep register pressure bounded at wide prefill; the important
        // speculative verification widths are explicitly specialized.
        static const bool odd=getenv("LM_TILE_ODD")!=nullptr;
        static const bool tile2=getenv("LM_TILE2")!=nullptr;
        static const bool wide=getenv("LM_STREAM_TILE8")!=nullptr;
        if(wide)for(;i+7<T;i+=8)dispatch<8>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);
        if(odd&&T-i==5){dispatch<5>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);i+=5;}
        for(;i+3<T;i+=4)dispatch<4>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);
        if(odd&&T-i==3){dispatch<3>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);i+=3;}
        if(tile2)for(;i+1<T;i+=2)dispatch<2>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);
        for(;i<T;i++)dispatch<1>(tile,a+(size_t)i*nb,y+(size_t)i*rows+tile*16,rows,valid);
    }
};
} // namespace ace_native
