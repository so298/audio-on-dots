#pragma once
struct alignas(64) AP16 {
    uint8_t q[64][64];
    int16_t mn_q[4][32];
    float d[16];
};
struct alignas(64) WB {
    uint32_t q[64];
    int32_t sc[16],off;
    uint32_t mn[4];
    float d,dm;
};
static std::vector<AP16> pack_act(const std::vector<Q8Block>&a,int K,int T){
    int AT=(T+47)/48*48,tiles=(T+15)/16;std::vector<AP16> out((size_t)K*tiles);
#pragma omp parallel for
    for(int i=0;i<K*tiles;i++){
        int b=i/tiles,tile=i%tiles;auto& p=out[i];
        const auto* in=a.data()+(size_t)b*AT+16*tile;
        auto xmask=_mm_set1_epi8((char)0x80);
        for(int t=0;t<16;t++){
            p.d[t]=in[t].d;
            for(int j=0;j<4;j++){p.mn_q[j][2*t]=in[t].sum32[j*2];p.mn_q[j][2*t+1]=in[t].sum32[j*2+1];}
        }
        for(int t=0;t<16;t+=4)for(int k=0;k<64;k+=4){
            __m128i x0=_mm_xor_si128(_mm_loadu_si128((const __m128i*)(in[t].q+4*k)),xmask);
            __m128i x1=_mm_xor_si128(_mm_loadu_si128((const __m128i*)(in[t+1].q+4*k)),xmask);
            __m128i x2=_mm_xor_si128(_mm_loadu_si128((const __m128i*)(in[t+2].q+4*k)),xmask);
            __m128i x3=_mm_xor_si128(_mm_loadu_si128((const __m128i*)(in[t+3].q+4*k)),xmask);
            auto l0=_mm_unpacklo_epi32(x0,x1),h0=_mm_unpackhi_epi32(x0,x1);
            auto l1=_mm_unpacklo_epi32(x2,x3),h1=_mm_unpackhi_epi32(x2,x3);
            _mm_store_si128((__m128i*)(p.q[k]+4*t),_mm_unpacklo_epi64(l0,l1));
            _mm_store_si128((__m128i*)(p.q[k+1]+4*t),_mm_unpackhi_epi64(l0,l1));
            _mm_store_si128((__m128i*)(p.q[k+2]+4*t),_mm_unpacklo_epi64(h0,h1));
            _mm_store_si128((__m128i*)(p.q[k+3]+4*t),_mm_unpackhi_epi64(h0,h1));
        }
    }
    return out;
}
