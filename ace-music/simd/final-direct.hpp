// 7x7 planar 128->2 spectrum head. Don't create a 6272-value patch for each pixel.
// For every 128 adjacent output samples, accumulate two channels in sixteen
// registers. Adjacent taps hit the same 7 short input-row strips in cache.
template<int V>
__attribute__((noinline)) static void final_row(const D& d,int y,int x0,const float* ww){
    __m512 a[V], b[V];
    for(int v=0;v<V;v++){a[v]=_mm512_setzero_ps();b[v]=_mm512_setzero_ps();}
    bool interior=x0>=3 && x0+16*V+3<=d.w;
    for(int c=0;c<d.ic;c++)for(int dy=0;dy<7;dy++){
        int iy=y+dy-3;if(iy<0||iy>=d.h)continue;
        const float* row=d.x+(size_t)c*d.sc+(size_t)iy*d.sh;
        alignas(64) float clipped[V*16+6];
        const float* s;
        if(interior)s=row+x0-3;
        else{
            const int first=std::max(0,3-x0),last=std::min(V*16+6,d.w+3-x0);
            memset(clipped,0,sizeof(clipped));
            if(last>first)memcpy(clipped+first,row+(x0+first-3),size_t(last-first)*4);
            s=clipped;
        }
        const int base=c*49+dy*7;
        for(int i=0;i<7;i++){
            auto u=_mm512_set1_ps(ww[base+i]),v=_mm512_set1_ps(ww[d.k+base+i]);
            #pragma GCC unroll 8
            for(int j=0;j<V;j++){
                auto in=_mm512_loadu_ps(s+i+16*j);
                a[j]=_mm512_fmadd_ps(in,u,a[j]);
                b[j]=_mm512_fmadd_ps(in,v,b[j]);
            }
        }
    }
    for(int j=0;j<V && x0+16*j<d.ow;j++){
        const auto mask=(__mmask16)((1u<<std::min(16,d.ow-x0-16*j))-1u);
        float* out=d.out+(size_t)y*d.ow+x0+16*j;
        _mm512_mask_storeu_ps(out,mask,a[j]);_mm512_mask_storeu_ps(out+d.dc,mask,b[j]);
    }
}
static void final_conv(const D&d,const ggml_compute_params*t) {
    float* w=(float*)t->wdata;
    for(int j=t->ith;j<d.k*2;j+=t->nth)w[j]=wf(d,j);
    ggml_barrier(t->threadpool);
    constexpr int V=8;
    const int xp=(d.ow+16*V-1)/(16*V);
    for(int job=t->ith;job<d.oh*xp;job+=t->nth)
        final_row<V>(d,job/xp,(job%xp)*(V*16),w);
    ggml_barrier(t->threadpool);
}
