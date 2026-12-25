#pragma once
template<int M,bool Q6>
__attribute__((noinline)) static void ker(const WB*w,const AP16&x,float* y,bool add){
    __m512i qs[M];
#pragma GCC unroll 16
    for(int m=0;m<M;m++)qs[m]=_mm512_setzero_si512();
    constexpr int SG=Q6?4:8,NG=64/SG;
    for(int g=0;g<NG;g++){
        __m512i d[M];
#pragma GCC unroll 16
        for(int m=0;m<M;m++)d[m]=_mm512_setzero_si512();
#pragma GCC unroll 8
        for(int k=0;k<SG;k++){
            auto a=_mm512_load_si512(x.q[g*SG+k]);
#pragma GCC unroll 16
            for(int m=0;m<M;m++)d[m]=dot_u8_s8_mem(d[m],a,w[m].q+g*SG+k);
        }
#pragma GCC unroll 16
        for(int m=0;m<M;m++)qs[m]=_mm512_add_epi32(qs[m],_mm512_mullo_epi32(d[m],_mm512_set1_epi32(w[m].sc[g*(Q6?1:2)])));
    }
    auto dx=_mm512_load_ps(x.d);
    for(int m=0;m<M;m++){
        auto qi=_mm512_sub_epi32(qs[m],_mm512_set1_epi32(w[m].off));
        auto f=_mm512_mul_ps(_mm512_cvtepi32_ps(qi),_mm512_set1_ps(w[m].d));
        if constexpr(!Q6){
            __m512i co=_mm512_setzero_si512();for(int i=0;i<4;i++)co=dot_s16_s16_mem(co,_mm512_load_si512(x.mn_q[i]),w[m].mn+i);
            f=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(co),_mm512_set1_ps(w[m].dm),f);}
        _mm512_store_ps(y+m*16,_mm512_fmadd_ps(f,dx,add?_mm512_load_ps(y+m*16):_mm512_setzero_ps()));
    }
}
template<int M,bool Q6>
__attribute__((noinline)) static void ker_block(const WB*w,const AP16*in,int blocks,int stride,float* y,bool add){
    __m512 acc[M];for(int m=0;m<M;m++)acc[m]=add?_mm512_load_ps(y+m*16):_mm512_setzero_ps();
    for(int b=0;b<blocks;b++,w+=M,in+=stride){
    const auto&x=*in;
    __m512i qs[M];
#pragma GCC unroll 16
    for(int m=0;m<M;m++)qs[m]=_mm512_setzero_si512();
    constexpr int SG=Q6?4:8,NG=64/SG;
    for(int g=0;g<NG;g++){
        __m512i d[M];
#pragma GCC unroll 16
        for(int m=0;m<M;m++)d[m]=_mm512_setzero_si512();
#pragma GCC unroll 8
        for(int k=0;k<SG;k++){
            auto a=_mm512_load_si512(x.q[g*SG+k]);
#pragma GCC unroll 16
            for(int m=0;m<M;m++)d[m]=dot_u8_s8_mem(d[m],a,w[m].q+g*SG+k);
        }
#pragma GCC unroll 16
        for(int m=0;m<M;m++)qs[m]=_mm512_add_epi32(qs[m],_mm512_mullo_epi32(d[m],_mm512_set1_epi32(w[m].sc[g*(Q6?1:2)])));
    }
    auto dx=_mm512_load_ps(x.d);
    for(int m=0;m<M;m++){
        auto qi=_mm512_sub_epi32(qs[m],_mm512_set1_epi32(w[m].off));
        auto f=_mm512_mul_ps(_mm512_cvtepi32_ps(qi),_mm512_set1_ps(w[m].d));
        if constexpr(!Q6){
            __m512i co=_mm512_setzero_si512();for(int i=0;i<4;i++)co=dot_s16_s16_mem(co,_mm512_load_si512(x.mn_q[i]),w[m].mn+i);
            f=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(co),_mm512_set1_ps(w[m].dm),f);}
        acc[m]=_mm512_fmadd_ps(f,dx,acc[m]);
    }
    }
    for(int m=0;m<M;m++)_mm512_store_ps(y+m*16,acc[m]);
}
template<int M,bool Q6>
static V run_turn(const std::vector<WB>&p,const APRows&a,int K,int O,int T,int TB){
    int tiles=(T+15)/16,G=(O+M-1)/M;TB=std::max(1,TB/16);
    int chunks=(tiles+TB-1)/TB;
    const char* e=getenv("DIT_GROUPS");int GS=e?std::clamp(atoi(e),1,8):4;
    int groups=(G+GS-1)/GS;V y((size_t)T*O);
    bool acc=getenv("DIT_TURN_ACC")&&atoi(getenv("DIT_TURN_ACC"))&&M<=12;
    int KB=acc?(getenv("DIT_TURN_KBLOCK")?std::clamp(atoi(getenv("DIT_TURN_KBLOCK")),1,K):2):1;
#pragma omp parallel
    {
        std::vector<float> mem((size_t)GS*(TB+2)*M*16+16);
        float*tmp=(float*)(((uintptr_t)mem.data()+63)&~uintptr_t(63));
        int plane=(TB+2)*M*16;
#pragma omp for schedule(static)
        for(int job=0;job<groups*chunks;job++){
            int g0=(job/chunks)*GS,g1=std::min(G,g0+GS),t0=(job%chunks)*TB,t1=std::min(tiles,t0+TB);
            for(int b=0;b<K;b+=KB)
                for(int t=t0;t<t1;t++)
                    for(int g=g0;g<g1;g++){
                        if constexpr(M<=12){
                            if(acc){ker_block<M,Q6>(&p[((size_t)g*K+b)*M],&a[(size_t)b*tiles+t],
                                std::min(KB,K-b),tiles,tmp+(g-g0)*plane+(t-t0)*M*16,b>0);continue;}
                        }
                        ker<M,Q6>(&p[((size_t)g*K+b)*M],a[(size_t)b*tiles+t],tmp+(g-g0)*plane+(t-t0)*M*16,b>0);
                    }
            for(int g=g0;g<g1;g++){
                int valid=std::min(M,O-g*M);
                for(int t=t0;t<t1;t++){
                    const float* v=tmp+(g-g0)*plane+(t-t0)*M*16;
                    int N=std::min(16,T-t*16),j=0;
                    // Four-channel × four-token transpose converts the
                    // token-lane accumulators to contiguous channel rows.
                    for(;j+3<N;j+=4){
                        int m=0;
                        for(;m+3<valid;m+=4){
                            __m128 x0=_mm_load_ps(v+m*16+j),x1=_mm_load_ps(v+(m+1)*16+j);
                            __m128 x2=_mm_load_ps(v+(m+2)*16+j),x3=_mm_load_ps(v+(m+3)*16+j);
                            _MM_TRANSPOSE4_PS(x0,x1,x2,x3);
                            float* d=y.data()+(size_t)(t*16+j)*O+g*M+m;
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
