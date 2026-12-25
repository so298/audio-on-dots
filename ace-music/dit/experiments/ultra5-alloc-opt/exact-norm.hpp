#pragma once
#include <cfloat>
// The reference sums float32-rounded squares sequentially in float64,
// then rounds the (optionally scaled) positive sum to float32. Sum in
// SIMD float64, and prove both results have the same float32 rounding
// bin using a conservative bound; ambiguous cases take exact scalar order.
// For D=128/256/1024/2048 the divisor is a power of two and exact.
static inline float ordered_square_sum(const float*x,int n,int divisor){
    double s=0;for(int i=0;i<n;i++)s+=double(x[i]*x[i]);return float(s/divisor);
}
static inline float checked_square_sum(const float*x,int n,int divisor){
    // Upper bound includes all additions, horizontal sum, bound arithmetic,
    // and non-power-of-two division if a caller later adds a dimension.
    static bool fast=[](){const char*s=getenv("DIT_NORM_VECTOR");return !s||atoi(s)!=0;}();
    if(!fast)return ordered_square_sum(x,n,divisor);
    __m512d a=_mm512_setzero_pd(),b=a,c=a,d=a;int i=0;
    for(;i+31<n;i+=32){
        auto x0=_mm512_loadu_ps(x+i),x1=_mm512_loadu_ps(x+i+16);
        auto s0=_mm512_mul_ps(x0,x0),s1=_mm512_mul_ps(x1,x1);
        a=_mm512_add_pd(a,_mm512_cvtps_pd(_mm512_castps512_ps256(s0)));
        b=_mm512_add_pd(b,_mm512_cvtps_pd(_mm512_extractf32x8_ps(s0,1)));
        c=_mm512_add_pd(c,_mm512_cvtps_pd(_mm512_castps512_ps256(s1)));
        d=_mm512_add_pd(d,_mm512_cvtps_pd(_mm512_extractf32x8_ps(s1,1)));
    }
    double s=_mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a,c),_mm512_add_pd(b,d)));
    for(;i<n;i++)s+=double(x[i]*x[i]);
    s/=divisor;
    if(std::isfinite(s)){
        double err=(double(n)+32.0)*4.0*DBL_EPSILON*s;
        if(float(s-err)==float(s+err))return float(s);
    }
    return ordered_square_sum(x,n,divisor);
}
