#pragma once
// Four/two queries of one GQA head reuse each key and value vector load.
// Preserve original four FP32 accumulators, reduction tree and scalar tail
// for every dot product. Softmax retains original per-query order.
template<int B>
static inline void dot_queries(const float*w,const float*x,int n,int stride,int count,float*out){
    __m512 a[B][4];
    for(int b=0;b<B;b++)for(int j=0;j<4;j++)a[b][j]=_mm512_setzero_ps();
    int i=0;
    for(;i+63<n;i+=64){
#pragma GCC unroll 4
        for(int j=0;j<4;j++){
            auto wt=_mm512_loadu_ps(w+i+16*j);
#pragma GCC unroll 4
            for(int b=0;b<B;b++)a[b][j]=_mm512_fmadd_ps(wt,_mm512_loadu_ps(x+(size_t)b*stride+i+16*j),a[b][j]);
        }
    }
    for(int b=0;b<count;b++){
        float v=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[b][0],a[b][2]),_mm512_add_ps(a[b][1],a[b][3])));
        for(int j=i;j<n;j++)v+=w[j]*x[(size_t)b*stride+j];
        out[b]=v;
    }
}
template<int B>
static void attend_tile(float*out,int ostride,const float*q,int qstride,const float*k,const float*v,int T,int kstride,int D,int count){
    // Pad last query tile with zeros, so vector kernel can always use B rows.
    alignas(64) float queries[B*256]={};
    for(int b=0;b<count;b++)memcpy(queries+b*D,q+(size_t)b*qstride,D*4);
    thread_local V scores; scores.resize((size_t)B*T);
    float mx[B],s[B];for(int b=0;b<B;b++)mx[b]=-INFINITY;
    const float scale=1.f/sqrtf(float(D));
    for(int t=0;t<T;t++){
        dot_queries<B>(k+(size_t)t*kstride,queries,D,D,count,s);
        for(int b=0;b<count;b++){auto z=s[b]*scale;scores[(size_t)b*T+t]=z;mx[b]=std::max(mx[b],z);}
    }
    for(int b=0;b<count;b++){
        auto*p=scores.data()+(size_t)b*T; double sum=0;int i=0;
        for(;i+15<T;i+=16){
            auto e=compatible_v_expf(_mm512_sub_ps(_mm512_loadu_ps(p+i),_mm512_set1_ps(mx[b])));
            sum+=double(_mm512_reduce_add_ps(e));_mm512_storeu_ps(p+i,e);
        }
        for(;i<T;i++){p[i]=expf(p[i]-mx[b]);sum+=p[i];}
        float inv=float(1.0/sum);for(int t=0;t<T;t++)p[t]*=inv;
    }
    // Inactive dummy rows may be stale but never affect any valid dot.
    if(count<B)memset(scores.data()+(size_t)count*T,0,(size_t)(B-count)*T*4);
    for(int d=0;d<D;d++){
        dot_queries<B>(v+(size_t)d*T,scores.data(),T,T,count,s);
        for(int b=0;b<count;b++)out[(size_t)b*ostride+d]=s[b];
    }
}
