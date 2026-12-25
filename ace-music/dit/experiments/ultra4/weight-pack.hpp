#pragma once
// Exact unpack of 32 stored GGUF Q5_K/Q6_K codes using AVX2 nibble/bit
// planes. No weight format/precision change; only the resident packed layout
// is produced more efficiently. Caller chooses signed Q6 codes for the
// token-lane kernel, or unsigned codes for the output-lane panel.
static inline __m256i q5_decode32(const uint8_t*p,int u){
    auto lo=_mm256_loadu_si256((const __m256i*)(p+48+(u/2)*32));
    if(u&1)lo=_mm256_srli_epi16(lo,4);
    lo=_mm256_and_si256(lo,_mm256_set1_epi8(15));
    auto h=_mm256_loadu_si256((const __m256i*)(p+16));
    auto b=_mm256_set1_epi8((char)(1u<<u));
    auto high=_mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h,b),_mm256_setzero_si256()),_mm256_set1_epi8(16));
    return _mm256_or_si256(lo,high);
}
static inline __m256i q6_decode32(const uint8_t*p,int u,bool signed_q){
    int g=u/4,r=u%4;
    auto lo=_mm256_loadu_si256((const __m256i*)(p+g*64+(r%2)*32));
    if(r>=2)lo=_mm256_srli_epi16(lo,4);
    lo=_mm256_and_si256(lo,_mm256_set1_epi8(15));
    auto h=_mm256_loadu_si256((const __m256i*)(p+128+g*32));
    // Shift amount is scalar per 32-code group; high-plane bits are byte-local.
    switch(r){case 1:h=_mm256_srli_epi16(h,2);break;case 2:h=_mm256_srli_epi16(h,4);break;case 3:h=_mm256_srli_epi16(h,6);break;default:break;}
    h=_mm256_slli_epi16(_mm256_and_si256(h,_mm256_set1_epi8(3)),4);
    auto q=_mm256_or_si256(lo,h);
    return signed_q?_mm256_sub_epi8(q,_mm256_set1_epi8(32)):q;
}
static inline int sum4(__m128i v){
    v=_mm_hadd_epi32(v,v);v=_mm_hadd_epi32(v,v);return _mm_cvtsi128_si32(v);
}
// Same WB fields and signed-offset correction as scalar prepare_turn.
static inline void pack_wb_simd(WB&o,const uint8_t*p,bool q6){
    o.d=ace_native::f16(p+(q6?208:0));o.dm=q6?0:ace_native::f16(p+2);
    int16_t mn[8]={};int met[16];
    for(int u=0;u<8;u++){
        if(q6){met[2*u]=(int8_t)p[192+2*u];met[2*u+1]=(int8_t)p[193+2*u];}
        else {int sc,m;ace_native::scale_min(u,p+4,sc,m);met[2*u]=met[2*u+1]=sc;mn[u]=m;}
    }
    memcpy(o.mn,mn,16);
    memcpy(o.sc,met,64);int sum=0;
    const auto ones=_mm256_set1_epi8(1);
    for(int u=0;u<8;u++){
        auto q=q6?q6_decode32(p,u,true):q5_decode32(p,u);
        _mm256_storeu_si256((__m256i*)(o.q+8*u),q);
        auto d=_mm256_dpbusd_epi32(_mm256_setzero_si256(),ones,q);
        int s0=sum4(_mm256_castsi256_si128(d)),s1=sum4(_mm256_extracti128_si256(d,1));
        sum+=s0*met[2*u]+s1*met[2*u+1];
    }
    o.off=sum*128;
}
static inline void transpose4_dwords(__m128i a,__m128i b,__m128i c,__m128i d,
                                      uint8_t*dst,int stride){
    auto l0=_mm_unpacklo_epi32(a,b),h0=_mm_unpackhi_epi32(a,b);
    auto l1=_mm_unpacklo_epi32(c,d),h1=_mm_unpackhi_epi32(c,d);
    _mm_store_si128((__m128i*)dst,_mm_unpacklo_epi64(l0,l1));
    _mm_store_si128((__m128i*)(dst+stride),_mm_unpackhi_epi64(l0,l1));
    _mm_store_si128((__m128i*)(dst+2*stride),_mm_unpacklo_epi64(h0,h1));
    _mm_store_si128((__m128i*)(dst+3*stride),_mm_unpackhi_epi64(h0,h1));
}
// Generate exactly the original KPanel for 16 full output channels. Short
// output tails stay on the scalar implementation (all large model matrices
// are multiples of 16). No global temporary dequantized weight matrix.
static inline void pack_kpanel_simd(KPanel&a,const W&w,int g,int block){
    bool q6=w.typ==14;int bytes=q6?210:176;
    const uint8_t* raw[16];
    for(int j=0;j<16;j++){
        raw[j]=w.ptr+(size_t)(g*16+j)*w.rowbytes+block*bytes;
        const uint8_t*p=raw[j];
        a.ds[j]=ace_native::f16(p+(q6?208:0));a.dm[j]=q6?0:ace_native::f16(p+2);
        for(int u=0;u<8;u++){
            int sc0,sc1,mn=0;
            if(q6){sc0=(int8_t)p[192+2*u];sc1=(int8_t)p[193+2*u];}
            else{ace_native::scale_min(u,p+4,sc0,mn);sc1=sc0;}
            a.sc[2*u][j]=(int8_t)sc0;a.sc[2*u+1][j]=(int8_t)sc1;
            a.mn[2*u][j]=a.mn[2*u+1][j]=(int8_t)mn;
            if(q6){a.co[u][2*j]=int16_t(sc0);a.co[u][2*j+1]=int16_t(sc1);}
            else a.co[u/2][2*j+u%2]=int16_t(mn);
        }
    }
    if(!q6)memset(a.co+4,0,4*sizeof(a.co[0]));
    for(int u=0;u<8;u++)for(int j=0;j<16;j+=4){
        __m256i q[4];
        for(int r=0;r<4;r++)q[r]=q6?q6_decode32(raw[j+r],u,false):q5_decode32(raw[j+r],u);
        transpose4_dwords(_mm256_castsi256_si128(q[0]),_mm256_castsi256_si128(q[1]),
                          _mm256_castsi256_si128(q[2]),_mm256_castsi256_si128(q[3]),
                          a.v[8*u]+4*j,64);
        transpose4_dwords(_mm256_extracti128_si256(q[0],1),_mm256_extracti128_si256(q[1],1),
                          _mm256_extracti128_si256(q[2],1),_mm256_extracti128_si256(q[3],1),
                          a.v[8*u+4]+4*j,64);
    }
}
