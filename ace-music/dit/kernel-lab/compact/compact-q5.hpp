#pragma once
// Exact resident Q5 codes compressed to 5 bits; decode 64 codes on demand
// with AVX512VBMI. Original scales/mins, dot and FP reductions unchanged.
// 3072-byte panel instead of 5248 bytes, no quantization changes.
struct alignas(64) CPanel {
    uint8_t packed[64][40];
    alignas(64) int8_t sc[8][16];
    alignas(64) int16_t co[4][32];
    alignas(64) float ds[16],dm[16];
};
alignas(64) static const uint8_t cidx[64]={0,1,2,3,4,4,4,4,5,6,7,8,9,9,9,9,10,11,12,13,14,14,14,14,15,16,17,18,19,19,19,19,20,21,22,23,24,24,24,24,25,26,27,28,29,29,29,29,30,31,32,33,34,34,34,34,35,36,37,38,39,39,39,39};
alignas(64) static const uint8_t cshift[64]={0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35,0,5,10,15,20,25,30,35};
static inline __m512i cdecode(const uint8_t*p){
    // 64B load is within the CPanel even for the final packed row;
    // only the first 40 input bytes participate.
    auto q=_mm512_loadu_si512(p);
    q=_mm512_permutexvar_epi8(_mm512_load_si512(cidx),q);
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512(cshift),q),_mm512_set1_epi8(31));
}
static inline void cpack(CPanel&c,const KPanel&w){
    for(int k=0;k<64;k++)for(int g=0;g<8;g++){
        uint64_t x=0;for(int j=0;j<8;j++)x|=uint64_t(w.v[k][g*8+j])<<(5*j);
        memcpy(c.packed[k]+5*g,&x,5);
    }
    for(int g=0;g<8;g++)memcpy(c.sc[g],w.sc[g*2],16);
    memcpy(c.co,w.co,sizeof(c.co));memcpy(c.ds,w.ds,sizeof(c.ds));memcpy(c.dm,w.dm,sizeof(c.dm));
}
static std::unique_ptr<CPanel[]> cprepare(Mat&m){
    if(m.w.typ!=13)throw std::runtime_error("compact Q5 only");
    m.prepare();int n=(m.n/256)*((m.m+15)/16);
    std::unique_ptr<CPanel[]>p(new CPanel[n]);
#pragma omp parallel for
    for(int i=0;i<n;i++)cpack(p[i],m.q[i]);
    // Unit check on every resident code row, no tensor data emitted.
    for(int i=0;i<n;i++)for(int k=0;k<64;k++){
        alignas(64) uint8_t v[64];_mm512_store_si512(v,cdecode(p[i].packed[k]));
        if(memcmp(v,m.q[i].v[k],64))throw std::runtime_error("compact decode mismatch");
    }
    return p;
}
template<int M>
__attribute__((noinline)) static void ckernel(const CPanel*p,const Q8Block*a,int blocks,int AT,float*dst,bool add){
    for(int b=0;b<blocks;b++,p++,a+=AT){
        __m512i qs[M];
#pragma GCC unroll 8
        for(int t=0;t<M;t++)qs[t]=_mm512_setzero_si512();
        for(int g=0;g<8;g++){
            __m512i d[M];
#pragma GCC unroll 8
            for(int t=0;t<M;t++)d[t]=_mm512_setzero_si512();
#pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto w=cdecode(p->packed[g*8+k]);
#pragma GCC unroll 8
                for(int t=0;t<M;t++)d[t]=dot_u8_s8_mem(d[t],w,a[t].q+g*32+k*4);
            }
            auto sc=ext(p->sc[g]);
#pragma GCC unroll 8
            for(int t=0;t<M;t++)qs[t]=_mm512_add_epi32(qs[t],_mm512_mullo_epi32(d[t],sc));
        }
        auto d=_mm512_load_ps(p->ds),dm=_mm512_load_ps(p->dm);
#pragma GCC unroll 8
        for(int t=0;t<M;t++){
            auto co=_mm512_setzero_si512();
#pragma GCC unroll 4
            for(int k=0;k<4;k++)co=dot_s16_s16_mem(co,_mm512_load_si512(p->co[k]),a[t].sum32+2*k);
            auto f=_mm512_fnmadd_ps(_mm512_cvtepi32_ps(co),dm,_mm512_mul_ps(_mm512_cvtepi32_ps(qs[t]),d));
            auto old=(add||b)?_mm512_load_ps(dst+t*16):_mm512_setzero_ps();
            _mm512_store_ps(dst+t*16,_mm512_fmadd_ps(f,_mm512_set1_ps(a[t].d),old));
        }
    }
}
template<int M>
static V cproject(const Mat&mat,const CPanel*p,const Q8Rows&a,int T,int TB,int KB,int GS){
    int O=mat.m,K=mat.n/256,G=(O+15)/16,AT=(T+47)/48*48;
    TB=TB/M*M;int chunks=(T+TB-1)/TB,batches=(G+GS-1)/GS;
    V y((size_t)T*O);
#pragma omp parallel
    {
        std::vector<float>temp((size_t)GS*(TB+M)*16+16);
        auto*buf=(float*)(((uintptr_t)temp.data()+63)&~uintptr_t(63));int plane=(TB+M)*16;
#pragma omp for schedule(static)
        for(int job=0;job<batches*chunks;job++){
            int g0=(job/chunks)*GS,g1=std::min(G,g0+GS),start=(job%chunks)*TB,end=std::min(T,start+TB);
            for(int kb=0;kb<K;kb+=KB)for(int t=start;t<end;t+=M)for(int g=g0;g<g1;g++)
                ckernel<M>(p+(size_t)g*K+kb,a.data()+(size_t)kb*AT+t,std::min(KB,K-kb),AT,buf+(g-g0)*plane+(t-start)*16,kb>0);
            for(int g=g0;g<g1;g++){
                int valid=std::min(16,O-g*16);__mmask16 mask=(1u<<valid)-1u;
                for(int t=start;t<end;t++)_mm512_mask_storeu_ps(y.data()+(size_t)t*O+g*16,mask,_mm512_load_ps(buf+(g-g0)*plane+(t-start)*16));
            }
        }
    }return y;
}
