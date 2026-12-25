// Optional multi-column BF16 projection: keep each weight vector in a
// register and update B independent output columns before advancing K.
// Same accumulation order per column as the scalar-column AVX512 path.
#pragma once
#include "target/native_lm.h"
namespace ace_native {
template<int B>
inline void draft_bf16_tile(const uint8_t*w,const uint16_t*x,int n,float*y,int rows){
    __m512 a[B];
    for(int j=0;j<B;j++)a[j]=_mm512_setzero_ps();
    int i=0;
    for(;i+31<n;i+=32){
        __m512bh weight=(__m512bh)_mm512_loadu_si512(w+2*i);
#pragma GCC unroll 8
        for(int j=0;j<B;j++){
            __m512bh act=(__m512bh)_mm512_loadu_si512(x+(size_t)j*n+i);
            a[j]=_mm512_dpbf16_ps(a[j],weight,act);
        }
    }
    for(int j=0;j<B;j++){
        float v=_mm512_reduce_add_ps(a[j]);
        for(int k=i;k<n;k++)v+=bf16(w+k*2)*bf16(x+(size_t)j*n+k);
        y[(size_t)j*rows]=v;
    }
}
inline Mat draft_bf16_linear(const W&w,const Mat&x,int row0=0,int rows=-1){
    if(rows<0)rows=w.rows-row0;
    if(w.typ!=30||w.n!=x.n||row0<0||rows<1||row0+rows>(int)w.rows)
        throw std::runtime_error("draft bf16 tiled shape");
    Mat out(rows,x.t);auto a=bf_pack(x.v);int n=w.n;
#pragma omp parallel for schedule(static)
    for(int r=0;r<rows;r++){
        const uint8_t*wp=w.ptr+(size_t)(r+row0)*w.rowbytes;
        int i=0;
        for(;i+7<x.t;i+=8)draft_bf16_tile<8>(wp,a.data()+(size_t)i*n,n,out.at(i)+r,rows);
        if(i+3<x.t){draft_bf16_tile<4>(wp,a.data()+(size_t)i*n,n,out.at(i)+r,rows);i+=4;}
        if(i+1<x.t){draft_bf16_tile<2>(wp,a.data()+(size_t)i*n,n,out.at(i)+r,rows);i+=2;}
        if(i<x.t)draft_bf16_tile<1>(wp,a.data()+(size_t)i*n,n,out.at(i)+r,rows);
    }
    return out;
}
} // namespace ace_native
