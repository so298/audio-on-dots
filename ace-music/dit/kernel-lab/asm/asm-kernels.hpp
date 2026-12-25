#pragma once
#include <cstddef>
static_assert(sizeof(native_dit::KPanel)==5248&&offsetof(native_dit::KPanel,v)==0&&offsetof(native_dit::KPanel,sc)==4096&&
    offsetof(native_dit::KPanel,co)==4608&&offsetof(native_dit::KPanel,ds)==5120&&offsetof(native_dit::KPanel,dm)==5184);
static_assert(sizeof(ace_native::Q8Block)==384&&offsetof(ace_native::Q8Block,q)==64&&offsetof(ace_native::Q8Block,sum32)==352);
static_assert(sizeof(native_dit::WB)==384&&offsetof(native_dit::WB,sc)==256&&offsetof(native_dit::WB,off)==320&&offsetof(native_dit::WB,d)==340);
static_assert(sizeof(native_dit::AP16)==4416&&offsetof(native_dit::AP16,d)==4352);
extern "C" void pair4_asm(const native_dit::KPanel*w0,const native_dit::KPanel*w1,const ace_native::Q8Block*a,int blocks,int AT,float*g,float*u,bool add);
extern "C" void turn8_asm(const native_dit::WB*w,const native_dit::AP16*in,int blocks,int stride,float*y,bool add);
namespace native_dit {
static V asm_pair_project(Mat&gate,Mat&up,const Q8Rows&a,int T,int TB,int KB){
    constexpr int M=4;gate.prepare();up.prepare();
    int O=gate.m,K=gate.n/256,G=(O+15)/16,AT=(T+47)/48*48;
    TB=TB/M*M;int chunks=(T+TB-1)/TB;V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float>b0((TB+M+1)*16+16),b1((TB+M+1)*16+16);
        auto*g=(float*)(((uintptr_t)b0.data()+63)&~uintptr_t(63)),*u=(float*)(((uintptr_t)b1.data()+63)&~uintptr_t(63));
#pragma omp for schedule(static)
        for(int job=0;job<G*chunks;job++){
            int c=job/chunks,t0=job%chunks*TB,t1=std::min(T,t0+TB),valid=std::min(16,O-c*16);
            auto*w0=gate.q.get()+(size_t)c*K,*w1=up.q.get()+(size_t)c*K;
            for(int kb=0;kb<K;kb+=KB)for(int t=t0;t<t1;t+=M)
                pair4_asm(w0+kb,w1+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,g+(t-t0)*16,u+(t-t0)*16,kb>0);
            __mmask16 mask=(1u<<valid)-1u;
            for(int t=t0;t<t1;t++)_mm512_mask_storeu_ps(y.data()+(size_t)t*O+c*16,mask,
                _mm512_mul_ps(compatible_v_silu(_mm512_load_ps(g+(t-t0)*16)),_mm512_load_ps(u+(t-t0)*16)));
        }
    }return y;
}
static V asm_turn_project(Mat&mat,const APRows&a,int T,int TB,int KB,int GS){
    constexpr int M=8;mat.prepare_turn(M);int K=mat.n/256,O=mat.m,tiles=(T+15)/16,G=(O+M-1)/M;
    TB=std::max(1,TB/16);int chunks=(tiles+TB-1)/TB,groups=(G+GS-1)/GS;V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float>mem((size_t)GS*(TB+2)*M*16+16);
        auto*tmp=(float*)(((uintptr_t)mem.data()+63)&~uintptr_t(63));int plane=(TB+2)*M*16;
#pragma omp for schedule(static)
        for(int job=0;job<groups*chunks;job++){
            int g0=(job/chunks)*GS,g1=std::min(G,g0+GS),t0=(job%chunks)*TB,t1=std::min(tiles,t0+TB);
            for(int b=0;b<K;b+=KB)for(int t=t0;t<t1;t++)for(int g=g0;g<g1;g++)
                turn8_asm(&mat.turn[((size_t)g*K+b)*M],&a[(size_t)b*tiles+t],std::min(KB,K-b),tiles,tmp+(g-g0)*plane+(t-t0)*M*16,b>0);
            for(int g=g0;g<g1;g++){
                int valid=std::min(M,O-g*M);
                for(int t=t0;t<t1;t++){
                    const float*v=tmp+(g-g0)*plane+(t-t0)*M*16;
                    int N=std::min(16,T-t*16),j=0;
                    for(;j+3<N;j+=4){
                        int m=0;
                        for(;m+3<valid;m+=4){
                            __m128 x0=_mm_load_ps(v+m*16+j),x1=_mm_load_ps(v+(m+1)*16+j),
                                   x2=_mm_load_ps(v+(m+2)*16+j),x3=_mm_load_ps(v+(m+3)*16+j);
                            _MM_TRANSPOSE4_PS(x0,x1,x2,x3);
                            float*d=y.data()+(size_t)(t*16+j)*O+g*M+m;
                            _mm_storeu_ps(d,x0);_mm_storeu_ps(d+O,x1);_mm_storeu_ps(d+2*O,x2);_mm_storeu_ps(d+3*O,x3);
                        }
                        for(;m<valid;m++)for(int z=0;z<4;z++)y[(size_t)(t*16+j+z)*O+g*M+m]=v[m*16+j+z];
                    }
                    for(;j<N;j++)for(int m=0;m<valid;m++)y[(size_t)(t*16+j)*O+g*M+m]=v[m*16+j];
                }
            }
        }
    }return y;
}
}
