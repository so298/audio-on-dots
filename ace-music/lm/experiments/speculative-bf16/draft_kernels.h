// Exact BF16 DPBF16 microkernels: preserve the baseline accumulator reduction
// order per output. Row grouping reuses activation loads and creates ILP.
// All weights remain original BF16 and all output roundings are unchanged.
#pragma once
#include "target/native_lm.h"
namespace ace_native {
template<int R,int B>
inline void bf_rows(const uint8_t *wp,const uint16_t*act,int n,size_t rowbytes,
                    float*y,int ld){
    __m512 acc[R][B];
#pragma GCC unroll 4
    for(int r=0;r<R;r++)for(int b=0;b<B;b++)acc[r][b]=_mm512_setzero_ps();
    int i=0;
    for(;i+31<n;i+=32){
        __m512bh a[B];
#pragma GCC unroll 8
        for(int b=0;b<B;b++)a[b]=(__m512bh)_mm512_loadu_si512(act+(size_t)b*n+i);
#pragma GCC unroll 4
        for(int r=0;r<R;r++){
            __m512bh w=(__m512bh)_mm512_loadu_si512(wp+(size_t)r*rowbytes+2*i);
#pragma GCC unroll 8
            for(int b=0;b<B;b++)acc[r][b]=_mm512_dpbf16_ps(acc[r][b],w,a[b]);
        }
    }
    for(int b=0;b<B;b++)for(int r=0;r<R;r++){
        float z=_mm512_reduce_add_ps(acc[r][b]);
        for(int k=i;k<n;k++)z+=bf16(wp+(size_t)r*rowbytes+2*k)*bf16(act+(size_t)b*n+k);
        y[(size_t)b*ld+r]=bf_round(z);
    }
}
template<int R,int B>
inline void bf_pair_rows(const uint8_t *wg,const uint8_t*wu,const uint16_t*act,int n,size_t rowbytes,
                         float*g,float*u,int ld){
    __m512 accg[R][B],accu[R][B];
    for(int r=0;r<R;r++)for(int b=0;b<B;b++)accg[r][b]=accu[r][b]=_mm512_setzero_ps();
    int i=0;
    for(;i+31<n;i+=32){
        __m512bh a[B];
#pragma GCC unroll 8
        for(int b=0;b<B;b++)a[b]=(__m512bh)_mm512_loadu_si512(act+(size_t)b*n+i);
#pragma GCC unroll 4
        for(int r=0;r<R;r++){
            __m512bh x=(__m512bh)_mm512_loadu_si512(wg+(size_t)r*rowbytes+2*i);
            __m512bh y=(__m512bh)_mm512_loadu_si512(wu+(size_t)r*rowbytes+2*i);
#pragma GCC unroll 8
            for(int b=0;b<B;b++){
                accg[r][b]=_mm512_dpbf16_ps(accg[r][b],x,a[b]);
                accu[r][b]=_mm512_dpbf16_ps(accu[r][b],y,a[b]);
            }
        }
    }
    for(int b=0;b<B;b++)for(int r=0;r<R;r++){
        float x=_mm512_reduce_add_ps(accg[r][b]),y=_mm512_reduce_add_ps(accu[r][b]);
        for(int k=i;k<n;k++){
            float v=bf16(act+(size_t)b*n+k);
            x+=bf16(wg+(size_t)r*rowbytes+2*k)*v;y+=bf16(wu+(size_t)r*rowbytes+2*k)*v;
        }
        g[(size_t)b*ld+r]=bf_round(x);u[(size_t)b*ld+r]=bf_round(y);
    }
}
template<int R>
inline void bf_single_dispatch(const W&w,const uint16_t*a,int T,int r,float*out,int rows,int row0=0){
    const auto*wp=w.ptr+(size_t)(r+row0)*w.rowbytes;int b=0;
    for(;b+7<T;b+=8) {
        // 32 live accumulators would spill at R=4/B8.
        if constexpr(R<=2)bf_rows<R,8>(wp,a+(size_t)b*w.n,w.n,w.rowbytes,out+(size_t)b*rows,rows);
        else{bf_rows<R,4>(wp,a+(size_t)b*w.n,w.n,w.rowbytes,out+(size_t)b*rows,rows);
             bf_rows<R,4>(wp,a+(size_t)(b+4)*w.n,w.n,w.rowbytes,out+(size_t)(b+4)*rows,rows);}
    }
    if(b+3<T){bf_rows<R,4>(wp,a+(size_t)b*w.n,w.n,w.rowbytes,out+(size_t)b*rows,rows);b+=4;}
    if(b+1<T){bf_rows<R,2>(wp,a+(size_t)b*w.n,w.n,w.rowbytes,out+(size_t)b*rows,rows);b+=2;}
    if(b<T)bf_rows<R,1>(wp,a+(size_t)b*w.n,w.n,w.rowbytes,out+(size_t)b*rows,rows);
}
inline int bf_group(int T){return T<=2?4:2;}
inline void bf_group_single(const W&w,const uint16_t*a,int T,int r,int group,float*out,int rows,int row0=0){
    if(group==4 && r+4<=rows)bf_single_dispatch<4>(w,a,T,r,out+r,rows,row0);
    else if(group>=2 && r+2<=rows){
        bf_single_dispatch<2>(w,a,T,r,out+r,rows,row0);
        if(group==4){if(r+4<=rows)bf_single_dispatch<2>(w,a,T,r+2,out+r+2,rows,row0);
            else if(r+2<rows)bf_single_dispatch<1>(w,a,T,r+2,out+r+2,rows,row0);}
    }else if(r<rows)bf_single_dispatch<1>(w,a,T,r,out+r,rows,row0);
}
inline Mat bf_linear_rows(const W&w,const Mat&x,int row0=0,int rows=-1){
    if(rows<0)rows=w.rows-row0;
    if(w.typ!=30||w.n!=x.n||row0<0||rows<1||size_t(row0+rows)>w.rows)throw std::runtime_error("bf rows shape");
    Mat out(rows,x.t);auto a=bf_pack(x.v);int group=bf_group(x.t);
#pragma omp parallel for schedule(static)
    for(int r=0;r<rows;r+=group)bf_group_single(w,a.data(),x.t,r,group,out.v.data(),rows,row0);
    return out;
}
// Fused KV or gate/up operations, sharing packing, OMP team and input load.
// In gate mode round each matrix output before SiLU and multiply, exactly
// as the original graph, and do not materialize the redundant up matrix.
template<int R,int B,bool Gate>
inline void bf_pair_chunk(const W&w,const W&u,const uint16_t*a,int r,int b,Mat&out,Mat*up){
    float g[R*B],v[R*B];
    bf_pair_rows<R,B>(w.ptr+(size_t)r*w.rowbytes,u.ptr+(size_t)r*u.rowbytes,
                     a+(size_t)b*w.n,w.n,w.rowbytes,g,v,R);
    for(int j=0;j<B;j++)for(int i=0;i<R;i++){
        if constexpr(Gate)out.at(b+j)[r+i]=bf_round(bf_round(silu(g[j*R+i]))*v[j*R+i]);
        else {out.at(b+j)[r+i]=g[j*R+i];up->at(b+j)[r+i]=v[j*R+i];}
    }
}
template<int R,bool Gate>
inline void bf_pair_dispatch(const W&w,const W&u,const uint16_t*a,int T,int r,Mat&out,Mat*up){
    int b=0;
    // at most sixteen vector accumulators per pair: R=2/B4 or R=4/B2.
    if constexpr(R<=2)for(;b+3<T;b+=4)bf_pair_chunk<R,4,Gate>(w,u,a,r,b,out,up);
    for(;b+1<T;b+=2)bf_pair_chunk<R,2,Gate>(w,u,a,r,b,out,up);
    if(b<T)bf_pair_chunk<R,1,Gate>(w,u,a,r,b,out,up);
}
template<bool Gate>
inline void bf_group_pair(const W&w,const W&u,const uint16_t*a,int T,int r,int group,Mat&out,Mat*up){
    if(group==4&&r+4<=out.n)bf_pair_dispatch<4,Gate>(w,u,a,T,r,out,up);
    else if(r+2<=out.n){
        bf_pair_dispatch<2,Gate>(w,u,a,T,r,out,up);
        if(group==4){if(r+4<=out.n)bf_pair_dispatch<2,Gate>(w,u,a,T,r+2,out,up);
            else if(r+2<out.n)bf_pair_dispatch<1,Gate>(w,u,a,T,r+2,out,up);}
    } else if(r<out.n)bf_pair_dispatch<1,Gate>(w,u,a,T,r,out,up);
}
template<bool Gate>
inline std::pair<Mat,Mat> bf_fused_pair(const W&w,const W&u,const Mat&x,int T){
    if(w.n!=x.n||u.n!=x.n||w.typ!=30||u.typ!=30||w.rows!=u.rows||w.rowbytes!=u.rowbytes||T<1||T>x.t)
        throw std::runtime_error("bf pair shape");
    Mat a(w.rows,T),b(Gate?0:(int)u.rows,Gate?0:T);auto packed=bf_pack(x.v);int group=bf_group(T);
#pragma omp parallel for schedule(static)
    for(int r=0;r<a.n;r+=group)bf_group_pair<Gate>(w,u,packed.data(),T,r,group,a,&b);
    return {std::move(a),std::move(b)};
}
struct DraftQKV {Mat q,k,v;};
inline DraftQKV bf_fused_qkv(const W&q,const W&k,const W&v,const Mat&x){
    if(q.n!=x.n||k.n!=x.n||v.n!=x.n||q.typ!=30||k.typ!=30||v.typ!=30||k.rows!=v.rows)
        throw std::runtime_error("bf qkv shape");
    DraftQKV d{Mat(q.rows,x.t),Mat(k.rows,1),Mat(v.rows,1)};
    auto a=bf_pack(x.v);int qt=bf_group(x.t);
#pragma omp parallel
    {
#pragma omp for schedule(static) nowait
        for(int r=0;r<d.q.n;r+=qt)bf_group_single(q,a.data(),x.t,r,qt,d.q.v.data(),d.q.n);
#pragma omp for schedule(static)
        for(int r=0;r<d.k.n;r+=4)bf_group_pair<false>(k,v,a.data(),1,r,4,d.k,&d.v);
    }
    return d;
}
// Explicit BF16 rounding of the dot then the Markov addition, without writing
// an intermediate 32801-element Mat.
inline void bf_markov_add(float*logits,const W&w,const Mat&v){
    auto a=bf_pack(v.v);int n=w.rows;
#pragma omp parallel for schedule(static)
    for(int r=0;r<n;r+=4){
        float x[4];int m=std::min(4,n-r);
        if(m==4)bf_rows<4,1>(w.ptr+(size_t)r*w.rowbytes,a.data(),w.n,w.rowbytes,x,4);
        else for(int i=0;i<m;i++)x[i]=bf_round(dot_bf(w.ptr+(size_t)(r+i)*w.rowbytes,a.data(),w.n));
        for(int i=0;i<m;i++)logits[r+i]=bf_round(logits[r+i]+x[i]);
    }
}
} // namespace ace_native
