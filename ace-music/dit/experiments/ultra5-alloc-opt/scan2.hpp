#pragma once
// Two adjacent value-state rows in register tiles. Keep each row's exact
// four FP32 accumulators and reduction tree; share key/query loads across
// adjacent rows without writing the scaled state before the update.
template<int Rows>
static void scan_rows2(const V&qkv,const V&decay,const V&beta,V&out,int T,int head,int j0){
    constexpr int G=16,D=128,W=G*D,C=3*W;
    alignas(64) float state[Rows][D]={};
    const float scale=1.f/sqrtf(D);
    for(int t=0;t<T;t++){
        const float*q=qkv.data()+(size_t)t*C+head*D,*k=q+W,*v=q+2*W;
        auto df=_mm512_set1_ps(decay[(size_t)t*G+head]);float bf=beta[(size_t)t*G+head];
        for(int j=0;j<Rows;j+=2){
            __m512 s0[8],s1[8],d0[4],d1[4];
            for(int i=0;i<4;i++)d0[i]=d1[i]=_mm512_setzero_ps();
#pragma GCC unroll 8
            for(int i=0;i<8;i++){
                auto kk=_mm512_loadu_ps(k+16*i);
                s0[i]=_mm512_mul_ps(_mm512_load_ps(state[j]+16*i),df);
                s1[i]=_mm512_mul_ps(_mm512_load_ps(state[j+1]+16*i),df);
                d0[i%4]=_mm512_fmadd_ps(s0[i],kk,d0[i%4]);
                d1[i%4]=_mm512_fmadd_ps(s1[i],kk,d1[i%4]);
            }
            auto a0=_mm512_set1_ps((v[j0+j]-_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(d0[0],d0[2]),_mm512_add_ps(d0[1],d0[3]))))*bf);
            auto a1=_mm512_set1_ps((v[j0+j+1]-_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(d1[0],d1[2]),_mm512_add_ps(d1[1],d1[3]))))*bf);
            __m512 r0[4],r1[4];for(int i=0;i<4;i++)r0[i]=r1[i]=_mm512_setzero_ps();
#pragma GCC unroll 8
            for(int i=0;i<8;i++){
                auto kk=_mm512_loadu_ps(k+16*i),qq=_mm512_loadu_ps(q+16*i);
                s0[i]=_mm512_fmadd_ps(kk,a0,s0[i]);s1[i]=_mm512_fmadd_ps(kk,a1,s1[i]);
                _mm512_store_ps(state[j]+16*i,s0[i]);_mm512_store_ps(state[j+1]+16*i,s1[i]);
                r0[i%4]=_mm512_fmadd_ps(s0[i],qq,r0[i%4]);r1[i%4]=_mm512_fmadd_ps(s1[i],qq,r1[i%4]);
            }
            float* dst=out.data()+(size_t)t*W+head*D+j0+j;
            dst[0]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(r0[0],r0[2]),_mm512_add_ps(r0[1],r0[3])))*scale;
            dst[1]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(r1[0],r1[2]),_mm512_add_ps(r1[1],r1[3])))*scale;
        }
    }
}
