#pragma once
// G adjacent 16-output Q5 panels share one broadcast of each activation
// quartet across all output groups. Integer subgroup sums + FP32 scale FMA
// match native's output-lane kernel. Optional register-resident K partial
// sums when G*M permits, otherwise store/reload each block as baseline.
template<int M,int G,bool KEEP>
__attribute__((noinline)) static void group_panel(const KPanel*const*weight,const Q8Block*a,int blocks,int AT,float*const*dst,bool add){
    __m512 acc[G][M];
    if constexpr(KEEP){
        for(int g=0;g<G;g++)for(int t=0;t<M;t++)acc[g][t]=add?_mm512_load_ps(dst[g]+16*t):_mm512_setzero_ps();
    }
    for(int b=0;b<blocks;b++,a+=AT){
        const KPanel*p[G];for(int g=0;g<G;g++)p[g]=weight[g]+b;
        __m512i q[G][M];
#pragma GCC unroll 4
        for(int g=0;g<G;g++)for(int t=0;t<M;t++)q[g][t]=_mm512_setzero_si512();
        for(int z=0;z<8;z++){
            __m512i d[G][M];
#pragma GCC unroll 4
            for(int g=0;g<G;g++)for(int t=0;t<M;t++)d[g][t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<8;k++){
                __m512i w[G];
#pragma GCC unroll 4
                for(int g=0;g<G;g++)w[g]=_mm512_load_si512(p[g]->v[8*z+k]);
#pragma GCC unroll 4
                for(int t=0;t<M;t++){
                    auto x=_mm512_set1_epi32(word(a[t].q+32*z+4*k));
#pragma GCC unroll 4
                    for(int g=0;g<G;g++)d[g][t]=_mm512_dpbusd_epi32(d[g][t],w[g],x);
                }
            }
#pragma GCC unroll 4
            for(int g=0;g<G;g++){
                auto sc=ext(p[g]->sc[2*z]);
#pragma GCC unroll 4
                for(int t=0;t<M;t++)q[g][t]=_mm512_add_epi32(q[g][t],_mm512_mullo_epi32(d[g][t],sc));
            }
        }
#pragma GCC unroll 4
        for(int t=0;t<M;t++){
            __m512i co[G];
#pragma GCC unroll 4
            for(int g=0;g<G;g++)co[g]=_mm512_setzero_si512();
#pragma GCC unroll 4
            for(int k=0;k<4;k++){
                uint32_t v;memcpy(&v,a[t].sum32+2*k,4);auto x=_mm512_set1_epi32(v);
#pragma GCC unroll 4
                for(int g=0;g<G;g++)co[g]=_mm512_dpwssd_epi32(co[g],_mm512_load_si512(p[g]->co[k]),x);
            }
            auto x=_mm512_set1_ps(a[t].d);
#pragma GCC unroll 4
            for(int g=0;g<G;g++){
                auto f=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(co[g]),_mm512_load_ps(p[g]->dm),
                                      _mm512_mul_ps(_mm512_cvtepi32_ps(q[g][t]),_mm512_load_ps(p[g]->ds)));
                if constexpr(KEEP)acc[g][t]=_mm512_fmadd_ps(f,x,acc[g][t]);
                else _mm512_store_ps(dst[g]+16*t,_mm512_fmadd_ps(f,x,(add||b)?_mm512_load_ps(dst[g]+16*t):_mm512_setzero_ps()));
            }
        }
    }
    if constexpr(KEEP){
#pragma GCC unroll 4
        for(int g=0;g<G;g++)for(int t=0;t<M;t++)_mm512_store_ps(dst[g]+16*t,acc[g][t]);
    }
}
template<int M,int G,bool KEEP>
static V group_project(Mat&mat,const Q8Rows&a,int T,int TB,int KB){
    mat.prepare();int O=mat.m,K=mat.n/256,AT=(T+47)/48*48,N=O/(G*16);
    if(mat.w.typ!=13||O%(16*G))throw std::runtime_error("group requires Q5 full output groups");
    TB=std::max(M,TB/M*M);int chunks=(T+TB-1)/TB;V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float>temp((size_t)G*(TB+M)*16+16);
        auto*buf=(float*)(((uintptr_t)temp.data()+63)&~uintptr_t(63));size_t plane=(size_t)(TB+M)*16;
#pragma omp for schedule(static)
        for(int job=0;job<N*chunks;job++){
            int c=job/chunks*G,t0=(job%chunks)*TB,t1=std::min(T,t0+TB);
            for(int kb=0;kb<K;kb+=KB){
                const KPanel*w[G];for(int g=0;g<G;g++)w[g]=mat.q.get()+(size_t)(c+g)*K+kb;
                for(int t=t0;t<t1;t+=M){
                    float*dst[G];for(int g=0;g<G;g++)dst[g]=buf+g*plane+(t-t0)*16;
                    group_panel<M,G,KEEP>(w,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,dst,kb>0);
                }
            }
            for(int t=t0;t<t1;t++)for(int g=0;g<G;g++)
                _mm512_storeu_ps(y.data()+(size_t)t*O+(c+g)*16,_mm512_load_ps(buf+g*plane+(t-t0)*16));
        }
    }
    return y;
}
// Group 4 = two output-channel groups of both gate and up. Keep SwiGLU
// multiply local, optionally retain FP partial sums across K blocks.
template<int M,bool KEEP>
static V group_pair_project(Mat&gate,Mat&up,const Q8Rows&a,int T,int TB,int KB){
    gate.prepare();up.prepare();int O=gate.m,K=gate.n/256,AT=(T+47)/48*48,N=O/32;
    if(O%32||gate.m!=up.m||gate.n!=up.n||gate.w.typ!=13||up.w.typ!=13)throw std::runtime_error("pair group requires full matching Q5 panels");
    TB=std::max(M,TB/M*M);int chunks=(T+TB-1)/TB;V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float>temp((size_t)4*(TB+M)*16+16);
        auto*buf=(float*)(((uintptr_t)temp.data()+63)&~uintptr_t(63));size_t plane=(size_t)(TB+M)*16;
#pragma omp for schedule(static)
        for(int job=0;job<N*chunks;job++){
            int c=job/chunks*2,t0=(job%chunks)*TB,t1=std::min(T,t0+TB);
            for(int kb=0;kb<K;kb+=KB){
                const KPanel*w[4]={gate.q.get()+(size_t)c*K+kb,up.q.get()+(size_t)c*K+kb,
                    gate.q.get()+(size_t)(c+1)*K+kb,up.q.get()+(size_t)(c+1)*K+kb};
                for(int t=t0;t<t1;t+=M){
                    float*dst[4];for(int g=0;g<4;g++)dst[g]=buf+g*plane+(t-t0)*16;
                    group_panel<M,4,KEEP>(w,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,dst,kb>0);
                }
            }
            for(int t=t0;t<t1;t++)for(int g=0;g<2;g++){
                auto gl=compatible_v_silu(_mm512_load_ps(buf+(2*g)*plane+(t-t0)*16));
                auto u=_mm512_load_ps(buf+(2*g+1)*plane+(t-t0)*16);
                _mm512_storeu_ps(y.data()+(size_t)t*O+(c+g)*16,_mm512_mul_ps(gl,u));
            }
        }
    }
    return y;
}
