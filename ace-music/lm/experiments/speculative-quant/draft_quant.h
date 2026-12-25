// DSpark experimental draft-only symmetric group-wise INT8 / packed INT4.
// 16 output rows per AVX512 VNNI vector; weights uint8 or uint4 centered
// around 128/8, activations signed INT8, with exact integer zero-point correction.
// Target LM precision and arithmetic are not changed.
#pragma once
#include "target/native_lm.h"
#include <cstdlib>
#include <limits>
namespace ace_native {
// Aligned packing avoids split 64-byte VNNI weight loads.
struct alignas(64) DraftBytes64 { uint8_t v[64]; };
struct alignas(64) DraftScales16 { float v[16]; };
inline __m512 draft_16_bf(const uint8_t*p){
    __m256i x=_mm256_loadu_si256((const __m256i*)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(x),16));
}
inline __m512 draft_abs(__m512 x){return _mm512_andnot_ps(_mm512_set1_ps(-0.0f),x);}
struct DraftAQ {
    int n,t,g,ng;
    std::vector<int8_t,WriteFirst<int8_t>> q;
    F32 scales;
    std::vector<int32_t> sum;
    DraftAQ(const Mat&x,int group):n(x.n),t(x.t),g(group),ng(n/g),q((size_t)n*t),scales((size_t)t*ng),sum((size_t)t*ng){
        if(n%g||g<32||(g%32))throw std::runtime_error("activation group");
        // Quantize each independent token/group; no shared rounding state.
#pragma omp parallel for schedule(static) if(t*ng>=256)
        for(int j=0;j<t*ng;j++){
            const float* a=x.v.data()+(size_t)j*g;
            int8_t* b=q.data()+(size_t)j*g;
            __m512 mx=_mm512_setzero_ps();
            for(int k=0;k<g;k+=16)mx=_mm512_max_ps(mx,draft_abs(_mm512_loadu_ps(a+k)));
            float m=_mm512_reduce_max_ps(mx);
            float d=m/127.f,id=m?127.f/m:0.f;scales[j]=d;
            __m512i total=_mm512_setzero_si512(),lo=_mm512_set1_epi32(-127),hi=_mm512_set1_epi32(127);
            for(int k=0;k<g;k+=16){
                __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(a+k),_mm512_set1_ps(id)));
                q=_mm512_min_epi32(_mm512_max_epi32(q,lo),hi);
                _mm_storeu_si128((__m128i*)(b+k),_mm512_cvtsepi32_epi8(q));
                total=_mm512_add_epi32(total,q);
            }
            sum[j]=_mm512_reduce_add_epi32(total);
        }
    }
    const int8_t*at(int col,int block)const{return q.data()+((size_t)col*ng+block)*g;}
    float scale(int col,int block)const{return scales[(size_t)col*ng+block];}
    int s(int col,int block)const{return sum[(size_t)col*ng+block];}
};
struct DraftQW {
    int bits,g,n,rows,ng,nt;
    size_t block_stride;
    std::vector<DraftBytes64,WriteFirst<DraftBytes64>> packed;
    std::vector<DraftScales16,WriteFirst<DraftScales16>> scales;
    DraftQW(const W&w,int qbits,int group):bits(qbits),g(group),n(w.n),rows(w.rows),ng(n/g),nt((rows+15)/16),
        block_stride((size_t)16*g*(bits==8?1:0)+((bits==4)?(size_t)8*g:0)),
        packed((size_t)nt*ng*block_stride/64),scales((size_t)nt*ng){
        if(w.typ!=30||(bits!=4&&bits!=8)||(g!=32&&g!=64&&g!=128&&g!=256)||n%g)
            throw std::runtime_error("unsupported draft quant geometry");
        const int max_q=bits==8?127:7,zero=bits==8?128:8;
#pragma omp parallel for schedule(static)
        for(int tile=0;tile<nt;tile++)for(int b=0;b<ng;b++){
            auto* out=packed[index(tile,b)*block_stride/64].v;
            auto* sc=scales[index(tile,b)].v;
            for(int r=0;r<16;r++){
                int row=tile*16+r;
                if(row>=rows){
                    sc[r]=0.f;
                    for(int j=0;j<(bits==8?g/4:g/8);j++)
                        memset(out+(size_t)j*64+r*4,bits==8?128:0x88,4);
                    continue;
                }
                const uint8_t* p=w.ptr+(size_t)row*w.rowbytes+(size_t)b*g*2;
                __m512 mxv=_mm512_setzero_ps();
                for(int k=0;k<g;k+=16)mxv=_mm512_max_ps(mxv,draft_abs(draft_16_bf(p+k*2)));
                float mx=_mm512_reduce_max_ps(mxv);
                float id=mx?max_q/mx:0.f;sc[r]=mx/max_q;
                uint8_t q[256];
                __m512i lo=_mm512_set1_epi32(-max_q),hi=_mm512_set1_epi32(max_q),zp=_mm512_set1_epi32(zero);
                for(int k=0;k<g;k+=16){
                    __m512i v=_mm512_cvtps_epi32(_mm512_mul_ps(draft_16_bf(p+k*2),_mm512_set1_ps(id)));
                    v=_mm512_add_epi32(_mm512_min_epi32(_mm512_max_epi32(v,lo),hi),zp);
                    _mm_storeu_si128((__m128i*)(q+k),_mm512_cvtusepi32_epi8(v));
                }
                if(bits==8){
                    for(int j=0;j<g/4;j++)
                        memcpy(out+(size_t)j*64+r*4,q+j*4,4);
                }else{
                    for(int j=0;j<g/8;j++)for(int k=0;k<4;k++)
                        out[(size_t)j*64+r*4+k]=q[j*8+k]|(q[j*8+4+k]<<4);
                }
            }
        }
    }
    size_t bytes()const{return packed.size()*sizeof(DraftBytes64)+scales.size()*sizeof(DraftScales16);}
    size_t index(int tile,int b)const{return (size_t)tile*ng+b;}
    // Reference accessor for test only.
    int weight(int row,int block,int k)const{
        const auto*p=packed[index(row/16,block)*block_stride/64].v;
        int r=row%16;
        if(bits==8)return (int)p[(size_t)(k/4)*64+r*4+k%4]-128;
        int v=p[(size_t)(k/8)*64+r*4+k%4];return ((k%8>=4?v>>4:v&15)-8);
    }
    float scale(int row,int block)const{return scales[index(row/16,block)].v[row%16];}
    static inline __m512i broadcast4(const int8_t*p){int32_t v;memcpy(&v,p,4);return _mm512_set1_epi32(v);}
    template<int B,int G,int Bits> void run(int tile,const DraftAQ&a,int first,float*out,int stride,int valid)const{
        __m512 acc[B];
        for(auto&v:acc)v=_mm512_setzero_ps();
        constexpr int zp=Bits==8?128:8;
        __m512i mask=_mm512_set1_epi8(15),zero=_mm512_setzero_si512();
        for(int b=0;b<ng;b++){
            const auto*w=packed[index(tile,b)*block_stride/64].v;
            __m512i dot[B];for(auto&v:dot)v=zero;
            const int8_t* x[B];for(int j=0;j<B;j++)x[j]=a.at(first+j,b);
            if constexpr(Bits==8){
#pragma GCC unroll 4
                for(int u=0;u<G/4;u++){
                    __m512i wi=_mm512_load_si512(w+(size_t)u*64);
#pragma GCC unroll 8
                    for(int j=0;j<B;j++)dot[j]=_mm512_dpbusd_epi32(dot[j],wi,broadcast4(x[j]+u*4));
                }
            }else{
#pragma GCC unroll 4
                for(int u=0;u<G/8;u++){
                    __m512i wi=_mm512_load_si512(w+(size_t)u*64);
                    __m512i lo=_mm512_and_si512(wi,mask),hi=_mm512_and_si512(_mm512_srli_epi16(wi,4),mask);
#pragma GCC unroll 8
                    for(int j=0;j<B;j++){
                        dot[j]=_mm512_dpbusd_epi32(dot[j],lo,broadcast4(x[j]+u*8));
                        dot[j]=_mm512_dpbusd_epi32(dot[j],hi,broadcast4(x[j]+u*8+4));
                    }
                }
            }
            __m512 dw=_mm512_load_ps(scales[index(tile,b)].v);
#pragma GCC unroll 8
            for(int j=0;j<B;j++){
                __m512i d=_mm512_sub_epi32(dot[j],_mm512_set1_epi32(zp*a.s(first+j,b)));
                __m512 s=_mm512_mul_ps(dw,_mm512_set1_ps(a.scale(first+j,b)));
                acc[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(d),s,acc[j]);
            }
        }
        __mmask16 m=valid>=16?0xffff:(1u<<valid)-1;
        for(int j=0;j<B;j++)_mm512_mask_storeu_ps(out+(size_t)j*stride,m,acc[j]);
    }
    template<int B,int G> void dispatch_bits(int tile,const DraftAQ&a,int first,float*out,int stride,int valid)const{
        if(bits==8)run<B,G,8>(tile,a,first,out,stride,valid);else run<B,G,4>(tile,a,first,out,stride,valid);
    }
    template<int B> void dispatch(int tile,const DraftAQ&a,int first,float*out,int stride,int valid)const{
        if(g==32)dispatch_bits<B,32>(tile,a,first,out,stride,valid);
        else if(g==64)dispatch_bits<B,64>(tile,a,first,out,stride,valid);
        else if(g==128)dispatch_bits<B,128>(tile,a,first,out,stride,valid);
        else dispatch_bits<B,256>(tile,a,first,out,stride,valid);
    }
    void run_tile(int tile,const DraftAQ&a,Mat&out)const{
        int i=0,valid=std::min(16,rows-tile*16);
        for(;i+7<a.t;i+=8)dispatch<8>(tile,a,i,out.at(i)+tile*16,rows,valid);
        if(i+3<a.t){dispatch<4>(tile,a,i,out.at(i)+tile*16,rows,valid);i+=4;}
        if(i+1<a.t){dispatch<2>(tile,a,i,out.at(i)+tile*16,rows,valid);i+=2;}
        if(i<a.t)dispatch<1>(tile,a,i,out.at(i)+tile*16,rows,valid);
    }
    Mat matmul(const Mat&x)const{
        if(x.n!=n)throw std::runtime_error("draft quant input dims");
        DraftAQ a(x,g);Mat out(rows,x.t);
#pragma omp parallel for schedule(static)
        for(int tile=0;tile<nt;tile++)run_tile(tile,a,out);
        return out;
    }
};
class DraftQuantBank {
    std::map<const uint8_t*,std::unique_ptr<DraftQW>> ws;
public:
    int bits=0,g=64,markov_bits=0,fc_bits=0,attn_bits=0,mlp_bits=0;
    bool grouped=true;
    double pack_seconds=0;
    size_t packed_bytes=0;
    DraftQuantBank(){
        auto setting=[](const char* key,int def){const char* v=getenv(key);return v?atoi(v):def;};
        bits=setting("DRAFT_WQ_BITS",0);g=setting("DRAFT_WQ_GROUP",64);
        markov_bits=setting("DRAFT_MARKOV_BITS",bits);fc_bits=setting("DRAFT_FC_BITS",bits);
        attn_bits=setting("DRAFT_ATTN_BITS",bits);mlp_bits=setting("DRAFT_MLP_BITS",bits);
        grouped=setting("DRAFT_Q_GROUPED",1)!=0;
        auto valid=[](int q){return q==0||q==4||q==8;};
        if(!valid(bits)||!valid(markov_bits)||!valid(fc_bits)||!valid(attn_bits)||!valid(mlp_bits)||(g!=32&&g!=64&&g!=128&&g!=256))
            throw std::runtime_error("quant bits=0/4/8, groups=32/64/128/256");
    }
    void pack(const W&w,int q){
        if(!q)return;
        if(ws.count(w.ptr))throw std::runtime_error("duplicate quant weight");
        double t=clock_s();auto p=std::make_unique<DraftQW>(w,q,g);pack_seconds+=clock_s()-t;packed_bytes+=p->bytes();
        ws.emplace(w.ptr,std::move(p));
    }
    const DraftQW* find(const W&w)const{
        auto it=ws.find(w.ptr);return it==ws.end()?nullptr:it->second.get();
    }
    std::vector<Mat> group(const Mat&x,const std::vector<const DraftQW*>& w)const{
        if(w.empty())throw std::runtime_error("bad draft quant group");
        DraftAQ a(x,g);std::vector<Mat> y;std::vector<int>base{0};
        for(auto*p:w){if(!p||p->n!=x.n||p->g!=g)throw std::runtime_error("draft quant group dims");y.emplace_back(p->rows,x.t);base.push_back(base.back()+p->nt);}
        std::vector<int> which;
        for(int j=0;j<(int)w.size();j++)for(int t=0;t<w[j]->nt;t++)which.push_back(j);
#pragma omp parallel for schedule(static)
        for(int task=0;task<base.back();task++){int j=which[task];w[j]->run_tile(task-base[j],a,y[j]);}
        return y;
    }
};
} // namespace ace_native
