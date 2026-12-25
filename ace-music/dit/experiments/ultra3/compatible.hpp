#pragma once
// AVX-512 exp/silu polynomial adapted from GGML vec.h (MIT).
// Copyright (c) 2023-2026 The ggml authors. See LICENSE-ggml.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
inline static __m512 compatible_v_expf(__m512 x) {
  const __m512 r = _mm512_set1_ps(0x1.8p23f);
  const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
  const __m512 n = _mm512_sub_ps(z, r);
  const __m512 b =
      _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                       _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
  const __mmask16 d =
      _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
  const __m512 u = _mm512_mul_ps(b, b);
  const __m512 j = _mm512_fmadd_ps(
      _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b,
                                      _mm512_set1_ps(0x1.573e2ep-5f)),
                      u,
                      _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b,
                                      _mm512_set1_ps(0x1.fffdb6p-2f))),
      u,
      _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
  const __m512 res = _mm512_scalef_ps(j, n);
  if (_mm512_kortestz(d, d))
    return res;
  const __m512 zero = _mm512_setzero_ps();
  const __m512 alt = _mm512_mask_blend_ps(
      _mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
  return _mm512_mask_blend_ps(d, res, alt);
}

// computes silu x/(1+exp(-x)) in single precision vector
inline static __m512 compatible_v_silu(__m512 x) {
    const __m512 one = _mm512_set1_ps(1);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 neg_x = _mm512_sub_ps(zero, x);
    const __m512 exp_neg_x = compatible_v_expf(neg_x);
    const __m512 one_plus_exp_neg_x = _mm512_add_ps(one, exp_neg_x);
    return _mm512_div_ps(x, one_plus_exp_neg_x);
}


static inline float dot_compatible(const float*x,const float*y,int n){
    __m512 a[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};
    int i=0;
    for(;i+63<n;i+=64)for(int j=0;j<4;j++)a[j]=_mm512_fmadd_ps(_mm512_loadu_ps(x+i+j*16),_mm512_loadu_ps(y+i+j*16),a[j]);
    float v=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0],a[2]),_mm512_add_ps(a[1],a[3])));
    for(;i<n;i++)v+=x[i]*y[i];return v;
}
static inline void compatible_silu(float*p,int n){
    int i=0;for(;i+15<n;i+=16)_mm512_storeu_ps(p+i,compatible_v_silu(_mm512_loadu_ps(p+i)));for(;i<n;i++)p[i]=p[i]/(1.f+expf(-p[i]));
}
static inline float dot_bf_compatible(const uint16_t*x,const uint16_t*y,int n){
    __m512 a=_mm512_setzero_ps(),b=a;int i=0;
    for(;i+63<n;i+=64){
        a=_mm512_dpbf16_ps(a,(__m512bh)_mm512_loadu_si512(x+i),(__m512bh)_mm512_loadu_si512(y+i));
        b=_mm512_dpbf16_ps(b,(__m512bh)_mm512_loadu_si512(x+i+32),(__m512bh)_mm512_loadu_si512(y+i+32));
    }
    double v=double(_mm512_reduce_add_ps(a))+double(_mm512_reduce_add_ps(b));
    for(;i<n;i++){uint32_t u=uint32_t(x[i])<<16,w=uint32_t(y[i])<<16;float f,g;memcpy(&f,&u,4);memcpy(&g,&w,4);v+=f*g;}
    return float(v);
}

// Exact BF16/F32 batched dot kernels. Same lanes and two/four accumulators
// as the scalar-row reference, but reuse loaded weight vectors across inputs.
template<int M>
__attribute__((noinline)) static void dot_bf_batch(const uint16_t*w,const uint16_t*x,int K,int count,float* out,int stride){
    __m512 a[M],b[M];for(int t=0;t<M;t++)a[t]=b[t]=_mm512_setzero_ps();
    // For this DiT all BF16 projection input dimensions are multiples of 64.
    for(int i=0;i<K;i+=64){
        const auto wa=(__m512bh)_mm512_loadu_si512(w+i),wb=(__m512bh)_mm512_loadu_si512(w+i+32);
#pragma GCC unroll 8
        for(int t=0;t<M;t++){
            a[t]=_mm512_dpbf16_ps(a[t],wa,(__m512bh)_mm512_loadu_si512(x+(size_t)t*K+i));
            b[t]=_mm512_dpbf16_ps(b[t],wb,(__m512bh)_mm512_loadu_si512(x+(size_t)t*K+i+32));
        }
    }
    for(int t=0;t<count;t++)out[(size_t)t*stride]=float(double(_mm512_reduce_add_ps(a[t]))+double(_mm512_reduce_add_ps(b[t])));
}
template<int M>
__attribute__((noinline)) static void dot_f32_batch(const float*w,const float*x,int K,int count,float* out,int stride,float bias){
    __m512 s[M][4];for(int t=0;t<M;t++)for(int j=0;j<4;j++)s[t][j]=_mm512_setzero_ps();
    for(int i=0;i<K;i+=64){
#pragma GCC unroll 4
        for(int j=0;j<4;j++){
            const __m512 wt=_mm512_loadu_ps(w+i+16*j);
#pragma GCC unroll 4
            for(int t=0;t<M;t++)s[t][j]=_mm512_fmadd_ps(wt,_mm512_loadu_ps(x+(size_t)t*K+i+16*j),s[t][j]);
        }
    }
    for(int t=0;t<count;t++)out[(size_t)t*stride]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[t][0],s[t][2]),_mm512_add_ps(s[t][1],s[t][3])))+bias;
}
