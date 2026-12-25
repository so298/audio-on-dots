#pragma once
// The original pair kernel accumulates gate/up exactly. Group 16 output
// panels (= one 256-wide Q8_K activation block) and a token tile together,
// apply the same vector SiLU/multiply, then immediately quantize/transpose
// into the Q6 down-projection's activation panel. Never write the full
// T x intermediate-width FP32 SwiGLU matrix to global memory.
template<int M,bool Q5=false>
static std::conditional_t<Q5,Q8Rows,APRows> pair_quant_pack(Mat&gate,Mat&up,const Q8Rows&a,int T){
    int O=gate.m,K=gate.n/256,AT=(T+47)/48*48,blocks=O/256,tiles=(T+15)/16;
    constexpr int LCM=M==6?48:16;
    int TB=tuned_env("DIT_FFN_TBLOCK",96,LCM,960)/LCM*LCM;
    int KB=tuned_env("DIT_PAIR_KBLOCK",1,1,K),chunks=(T+TB-1)/TB;
    bool acc=tuned_env("DIT_PAIR_ACC",0,0,1)&&M<=4;
    std::conditional_t<Q5,Q8Rows,APRows> packed((size_t)blocks*(Q5?AT:tiles));
    gate.prepare();up.prepare();
#pragma omp parallel
    {
        V gb((TB+M)*16+16),ub((TB+M)*16+16),local((size_t)TB*256);
        float*g=(float*)(((uintptr_t)gb.data()+63)&~uintptr_t(63)),*u=(float*)(((uintptr_t)ub.data()+63)&~uintptr_t(63));
        alignas(64) Q8Block q[16];
#pragma omp for schedule(static)
        for(int job=0;job<blocks*chunks;job++){
            int block=job/chunks,t0=(job%chunks)*TB,t1=std::min(T,t0+TB);
            for(int z=0;z<16;z++){
                int c=block*16+z;
                const KPanel*w0=gate.q.get()+(size_t)c*K,*w1=up.q.get()+(size_t)c*K;
                for(int kb=0;kb<K;kb+=KB)
                    for(int t=t0;t<t1;t+=M)
                        if(acc)pair_panel_acc<M>(w0+kb,w1+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,
                            g+(t-t0)*16,u+(t-t0)*16,kb>0);
                        else pair_panel<M>(w0+kb,w1+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,
                            g+(t-t0)*16,u+(t-t0)*16,kb>0);
                for(int t=t0;t<t1;t++){
                    auto gl=compatible_v_silu(_mm512_load_ps(g+(t-t0)*16));
                    _mm512_storeu_ps(local.data()+(size_t)(t-t0)*256+z*16,_mm512_mul_ps(gl,_mm512_load_ps(u+(t-t0)*16)));
                }
            }
            if constexpr(Q5) {
                // K-block-major Q8 rows for the existing panel GEMM. Each
                // task owns disjoint tokens and one complete 256-wide block.
                Q8Block*dst=packed.data()+(size_t)block*AT;
                for(int t=t0;t<t1;t++)ace_native::quant8(local.data()+(size_t)(t-t0)*256,dst+t,256);
                if(t1==T)for(int t=T;t<AT;t++)memset(dst+t,0,sizeof(Q8Block));
            } else {
                for(int t=t0;t<t1;t+=16){
                    for(int j=0;j<16;j++){
                        if(t+j<t1)ace_native::quant8(local.data()+(size_t)(t+j-t0)*256,q+j,256);
                        else memset(q+j,0,sizeof(Q8Block));
                    }
                    pack_act_tile(q,packed[(size_t)block*tiles+t/16]);
                }
            }
        }
    }
    return packed;
}
static V fused_ffn_project(Mat&gate,Mat&up,Mat&down,const Q8Rows&a,int T){
    if(gate.w.typ!=13||up.w.typ!=13||(down.w.typ!=14&&down.w.typ!=13)||gate.n!=up.n||gate.m!=up.m||gate.m!=down.n||gate.m%256)
        throw std::runtime_error("unsupported fused FFN shape");
    int M=tuned_env("DIT_PAIR_M",4,4,8);
    if(down.w.typ==13 && tuned_env("DIT_TURN",2,0,2)!=1){
        Q8Rows q;
        if(M==8)q=pair_quant_pack<8,true>(gate,up,a,T);
        else if(M==6)q=pair_quant_pack<6,true>(gate,up,a,T);
        else q=pair_quant_pack<4,true>(gate,up,a,T);
        V y((size_t)T*down.m);down.prepare();
        int m=tuned_env("DIT_MTILE",8,4,16);
        if(m==16)run_panel<16,false>(down,q,T,y);
        else if(m==12)run_panel<12,false>(down,q,T,y);
        else if(m==8)run_panel<8,false>(down,q,T,y);
        else if(m==6)run_panel<6,false>(down,q,T,y);
        else run_panel<4,false>(down,q,T,y);
        return y;
    }
    APRows packed;
    if(M==8)packed=pair_quant_pack<8>(gate,up,a,T);
    else if(M==6)packed=pair_quant_pack<6>(gate,up,a,T);
    else packed=pair_quant_pack<4>(gate,up,a,T);
    return project_turn_packed(down,packed,T);
}
