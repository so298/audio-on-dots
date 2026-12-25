#pragma once
// Paired gate/up VNNI microkernel. One broadcast of a Q8 quartet
// feeds both Q5 matrices. Integer reductions and FP32 scale accumulation
// are identical to the separate projections.
template<int M>
__attribute__((noinline)) static void pair_panel(const KPanel* w0,const KPanel* w1,const Q8Block* a,int blocks,int AT,float* g,float* u,bool add){
    for(int b=0;b<blocks;b++,w0++,w1++,a+=AT){
        __m512i q0[M],q1[M];
#pragma GCC unroll 8
        for(int t=0;t<M;t++)q0[t]=q1[t]=_mm512_setzero_si512();
        for(int z=0;z<8;z++){
            __m512i s0[M],s1[M];
#pragma GCC unroll 8
            for(int t=0;t<M;t++)s0[t]=s1[t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto v0=_mm512_load_si512(w0->v[z*8+k]),v1=_mm512_load_si512(w1->v[z*8+k]);
#pragma GCC unroll 8
                for(int t=0;t<M;t++){
                    auto x=_mm512_set1_epi32(word(a[t].q+32*z+4*k));
                    s0[t]=_mm512_dpbusd_epi32(s0[t],v0,x);s1[t]=_mm512_dpbusd_epi32(s1[t],v1,x);
                }
            }
            auto s0v=ext(w0->sc[z*2]),s1v=ext(w1->sc[z*2]);
#pragma GCC unroll 8
            for(int t=0;t<M;t++){
                q0[t]=_mm512_add_epi32(q0[t],_mm512_mullo_epi32(s0[t],s0v));
                q1[t]=_mm512_add_epi32(q1[t],_mm512_mullo_epi32(s1[t],s1v));
            }
        }
        auto d0=_mm512_load_ps(w0->ds),d1=_mm512_load_ps(w1->ds),dm0=_mm512_load_ps(w0->dm),dm1=_mm512_load_ps(w1->dm);
        for(int t=0;t<M;t++){
            __m512i c0=_mm512_setzero_si512(),c1=c0;
            for(int k=0;k<4;k++){
                uint32_t p;memcpy(&p,a[t].sum32+2*k,4);auto x=_mm512_set1_epi32(p);
                c0=_mm512_dpwssd_epi32(c0,_mm512_load_si512(w0->co[k]),x);
                c1=_mm512_dpwssd_epi32(c1,_mm512_load_si512(w1->co[k]),x);
            }
            auto f0=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(c0),dm0,_mm512_mul_ps(_mm512_cvtepi32_ps(q0[t]),d0));
            auto f1=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(c1),dm1,_mm512_mul_ps(_mm512_cvtepi32_ps(q1[t]),d1));
            auto x=_mm512_set1_ps(a[t].d);
            _mm512_store_ps(g+t*16,_mm512_fmadd_ps(f0,x,(add||b)?_mm512_load_ps(g+t*16):_mm512_setzero_ps()));
            _mm512_store_ps(u+t*16,_mm512_fmadd_ps(f1,x,(add||b)?_mm512_load_ps(u+t*16):_mm512_setzero_ps()));
        }
    }
}
template<int M>
__attribute__((noinline)) static void pair_panel_acc(const KPanel* w0,const KPanel* w1,const Q8Block* a,int blocks,int AT,float* g,float* u,bool add){
    __m512 ag[M],au[M];
    for(int t=0;t<M;t++){ag[t]=add?_mm512_load_ps(g+t*16):_mm512_setzero_ps();au[t]=add?_mm512_load_ps(u+t*16):_mm512_setzero_ps();}
    for(int b=0;b<blocks;b++,w0++,w1++,a+=AT){
        __m512i q0[M],q1[M];
#pragma GCC unroll 8
        for(int t=0;t<M;t++)q0[t]=q1[t]=_mm512_setzero_si512();
        for(int z=0;z<8;z++){
            __m512i s0[M],s1[M];
#pragma GCC unroll 8
            for(int t=0;t<M;t++)s0[t]=s1[t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto v0=_mm512_load_si512(w0->v[z*8+k]),v1=_mm512_load_si512(w1->v[z*8+k]);
#pragma GCC unroll 8
                for(int t=0;t<M;t++){
                    auto x=_mm512_set1_epi32(word(a[t].q+32*z+4*k));
                    s0[t]=_mm512_dpbusd_epi32(s0[t],v0,x);s1[t]=_mm512_dpbusd_epi32(s1[t],v1,x);
                }
            }
            auto s0v=ext(w0->sc[z*2]),s1v=ext(w1->sc[z*2]);
#pragma GCC unroll 8
            for(int t=0;t<M;t++){
                q0[t]=_mm512_add_epi32(q0[t],_mm512_mullo_epi32(s0[t],s0v));
                q1[t]=_mm512_add_epi32(q1[t],_mm512_mullo_epi32(s1[t],s1v));
            }
        }
        auto d0=_mm512_load_ps(w0->ds),d1=_mm512_load_ps(w1->ds),dm0=_mm512_load_ps(w0->dm),dm1=_mm512_load_ps(w1->dm);
        for(int t=0;t<M;t++){
            __m512i c0=_mm512_setzero_si512(),c1=c0;
            for(int k=0;k<4;k++){
                uint32_t p;memcpy(&p,a[t].sum32+2*k,4);auto x=_mm512_set1_epi32(p);
                c0=_mm512_dpwssd_epi32(c0,_mm512_load_si512(w0->co[k]),x);
                c1=_mm512_dpwssd_epi32(c1,_mm512_load_si512(w1->co[k]),x);
            }
            auto f0=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(c0),dm0,_mm512_mul_ps(_mm512_cvtepi32_ps(q0[t]),d0));
            auto f1=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(c1),dm1,_mm512_mul_ps(_mm512_cvtepi32_ps(q1[t]),d1));
            auto x=_mm512_set1_ps(a[t].d);
            ag[t]=_mm512_fmadd_ps(f0,x,ag[t]);au[t]=_mm512_fmadd_ps(f1,x,au[t]);
        }
    }
    for(int t=0;t<M;t++){_mm512_store_ps(g+t*16,ag[t]);_mm512_store_ps(u+t*16,au[t]);}
}
template<int M>
static V run_pair(Mat& gate,Mat& up,const Q8Rows&a,int T){
    if(gate.w.typ!=13||up.w.typ!=13||gate.n!=up.n||gate.m!=up.m)throw std::runtime_error("pair requires matched Q5 matrices");
    gate.prepare();up.prepare();
    int O=gate.m,K=gate.n/256,G=(O+15)/16,AT=(T+47)/48*48,TB=tuned_env("DIT_PAIR_TBLOCK",192,M,960)/M*M,KB=tuned_env("DIT_PAIR_KBLOCK",1,1,K),chunks=(T+TB-1)/TB;
    bool acc=tuned_env("DIT_PAIR_ACC",0,0,1)&&M<=4;
    V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float> buf0((TB+M+1)*16+16),buf1((TB+M+1)*16+16);
        float *g=(float*)(((uintptr_t)buf0.data()+63)&~uintptr_t(63)),*u=(float*)(((uintptr_t)buf1.data()+63)&~uintptr_t(63));
#pragma omp for schedule(static)
        for(int job=0;job<G*chunks;job++){
            int c=job/chunks,t0=job%chunks*TB,t1=std::min(T,t0+TB),valid=std::min(16,O-c*16);
            const KPanel* w0=gate.q.get()+(size_t)c*K,*w1=up.q.get()+(size_t)c*K;
            for(int kb=0;kb<K;kb+=KB)
                for(int t=t0;t<t1;t+=M)
                    if(acc)pair_panel_acc<M>(w0+kb,w1+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,g+(t-t0)*16,u+(t-t0)*16,kb>0);
                    else pair_panel<M>(w0+kb,w1+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,g+(t-t0)*16,u+(t-t0)*16,kb>0);
            __mmask16 mask=(1u<<valid)-1u;
            for(int t=t0;t<t1;t++){
                auto gl=compatible_v_silu(_mm512_load_ps(g+(t-t0)*16));
                _mm512_mask_storeu_ps(y.data()+(size_t)t*O+c*16,mask,_mm512_mul_ps(gl,_mm512_load_ps(u+(t-t0)*16)));
            }
        }
    }
    return y;
}
static V pair_project(Mat&gate,Mat&up,const Q8Rows&a,int T) {
    int M=tuned_env("DIT_PAIR_M",4,4,8);
    if(M==8)return run_pair<8>(gate,up,a,T);
    if(M==6)return run_pair<6>(gate,up,a,T);
    return run_pair<4>(gate,up,a,T);
}
