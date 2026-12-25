// Standalone native CPU ACE DiT. Does not link GGML or BLAS.
#include "mat.hpp"
#include "exact-norm.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>
#include <iomanip>
using namespace native_dit;
using std::string;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static V read(const string&p,size_t n){V v(n);std::ifstream f(p,std::ios::binary);f.read((char*)v.data(),n*4);if(!f)throw std::runtime_error("read "+p);return v;}
static void wr(const string&p,const V&v){std::ofstream f(p,std::ios::binary);f.write((char*)v.data(),v.size()*4);if(!f)throw std::runtime_error("write "+p);}
static inline float silu(float x){return x/(1.f+expf(-x));}
static inline float sigm(float x){return 1.f/(1.f+expf(-x));}
static V add(V a,const V&b){
    if(a.size()!=b.size())throw std::runtime_error("add");
#pragma omp parallel for
    for(size_t i=0;i<a.size();i++)a[i]+=b[i];
    return a;}
static void rms(float*x,const float*w,int D,bool one,float eps=1e-6f){
    float v=1.f/sqrtf(checked_square_sum(x,D,D)+eps);
    for(int i=0;i<D;i++)x[i]=(x[i]*v)*(w[i]+(one?1.f:0.f));
}
static void l2(float*x,int D){
    float v=1.f/std::max(1e-6f,sqrtf(checked_square_sum(x,D,1)));
    for(int i=0;i<D;i++)x[i]*=v;
}
static V norm(V a,const V&w,int D,bool one){
#pragma omp parallel for
    for(size_t t=0;t<a.size()/D;t++)rms(a.data()+t*D,w.data(),D,one);
    return a;
}
// Normalize directly into an output vector, avoiding a full copy of the
// residual stream before the RMS pass. Same checked square sum and FP32
// operations per element.
static V norm_from(const V&src,const V&w,int D,bool one){
    V h(src.size());
#pragma omp parallel for
    for(size_t t=0;t<src.size()/D;t++){
        const float*x=src.data()+t*D;float*y=h.data()+t*D;
        float v=1.f/sqrtf(checked_square_sum(x,D,D)+1e-6f);
        for(int j=0;j<D;j++)y[j]=(x[j]*v)*(w[j]+(one?1.f:0.f));
    }
    return h;
}
// The paired Q5 FFN consumes only Q8_K activations. Update residual, RMS
// normalize and quantize each 256-wide row block in worker-local scratch,
// with exactly the same per-element FP32 rounding as the original graph.
// Do not materialize its full FP32 normalized h tensor.
static Q8Rows residual_norm_quant(V&x,const V&mixed,const V&w,int H,int T){
    if(x.size()!=mixed.size()||x.size()!=size_t(T)*H||w.size()!=size_t(H)||H%256)
        throw std::runtime_error("fused residual norm shape");
    int nb=H/256,AT=(T+47)/48*48;Q8Rows q((size_t)AT*nb);
#pragma omp parallel for schedule(static)
    for(int t=0;t<AT;t++){
        if(t>=T){for(int b=0;b<nb;b++)memset(q.data()+(size_t)b*AT+t,0,sizeof(Q8Block));continue;}
        float*row=x.data()+(size_t)t*H;const float*delta=mixed.data()+(size_t)t*H;
        for(int j=0;j<H;j++)row[j]+=delta[j];
        float v=1.f/sqrtf(checked_square_sum(row,H,H)+1e-6f);
        alignas(64) float buf[256];
        for(int b=0;b<nb;b++){
            for(int j=0;j<256;j++){int i=b*256+j;buf[j]=(row[i]*v)*(w[i]+1.f);}
            ace_native::quant8(buf,q.data()+(size_t)b*AT+t,256);
        }
    }
    return q;
}
static void rope(float* x,int t,int D){
    constexpr int R=64;
    float fac=float(t),scale=powf(10000000.f,-2.f/R);
    for(int i=0;i<R/2;i++,fac*=scale){
        float ang=fac,cs=cosf(ang),sn=sinf(ang);float x0=x[i],x1=x[i+R/2];x[i]=x0*cs-x1*sn;x[i+R/2]=x0*sn+x1*cs;
    }
}
static inline void attend_head(float* output,const float*q,const float*k,const float*v,int nk,int kstride,int D,int active=0){
    if(!active)active=nk;
    thread_local V score;score.resize(nk);
    float mx=-INFINITY,scale=1.f/sqrtf(float(D));
    for(int t=0;t<nk;t++){
        score[t]=t<active?dot_compatible(q,k+(size_t)t*kstride,D)*scale:-INFINITY;mx=std::max(mx,score[t]);}
    double sum=0;int i=0;
    for(;i+15<nk;i+=16){auto e=compatible_v_expf(_mm512_sub_ps(_mm512_loadu_ps(score.data()+i),_mm512_set1_ps(mx)));sum+=double(_mm512_reduce_add_ps(e));_mm512_storeu_ps(score.data()+i,e);}
    for(;i<nk;i++){score[i]=expf(score[i]-mx);sum+=score[i];}
    float inv=float(1.0/sum);for(float&x:score)x*=inv;
    for(int j=0;j<D;j++)output[j]=dot_compatible(v+(size_t)j*nk,score.data(),nk);
}
#include "attn-batch.hpp"
#include "scan2.hpp"
template<int Rows>
static void scan_head_rows(const V&qkv,const V&decay,const V&beta,V&out,int T,int head,int j0){
    constexpr int G=16,D=128,W=G*D,C=3*W;
    alignas(64) float state[Rows][D]={};
    const float scale=1.f/sqrtf(D);
    for(int t=0;t<T;t++){
        const float* q=qkv.data()+(size_t)t*C+head*D;
        const float* k=q+W,*v=q+2*W;
        __m512 qq[8],kk[8];for(int i=0;i<8;i++){qq[i]=_mm512_loadu_ps(q+16*i);kk[i]=_mm512_loadu_ps(k+16*i);}
        auto df=_mm512_set1_ps(decay[(size_t)t*G+head]);float bf=beta[(size_t)t*G+head];
        for(int rj=0;rj<Rows;rj++){int j=j0+rj;
            __m512 sv[8],d[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};
#pragma GCC unroll 8
            for(int i=0;i<8;i++){sv[i]=_mm512_mul_ps(_mm512_load_ps(state[rj]+16*i),df);d[i%4]=_mm512_fmadd_ps(sv[i],kk[i],d[i%4]);}
            auto delta=_mm512_set1_ps((v[j]-_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(d[0],d[2]),_mm512_add_ps(d[1],d[3]))))*bf);
            __m512 r[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};
#pragma GCC unroll 8
            for(int i=0;i<8;i++){
                sv[i]=_mm512_fmadd_ps(kk[i],delta,sv[i]);_mm512_store_ps(state[rj]+16*i,sv[i]);r[i%4]=_mm512_fmadd_ps(sv[i],qq[i],r[i%4]);
            }
            out[(size_t)t*W+head*D+j]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(r[0],r[2]),_mm512_add_ps(r[1],r[3])))*scale;
        }
    }
}
// GDN transposed state: lane is a value channel, 128 key rows each
// containing 16 consecutive value channels. The arithmetic reduction is
// exactly the reference's four independent accumulators + horizontal
// AVX512 tree, expressed across lanes instead of horizontal shuffles.
template<bool UPDATE>
static inline __m512 gdn_lane(float* state,const float* dotkey,const float*k,int i,__m512 factor){
    __m512 p[4];
#pragma GCC unroll 4
    for(int g=0;g<4;g++){
        int j=i+16*g,j2=j+64;
        auto s0=_mm512_load_ps(state+j*16),s1=_mm512_load_ps(state+j2*16);
        if constexpr(UPDATE){
            s0=_mm512_fmadd_ps(_mm512_set1_ps(k[j]),factor,s0);
            s1=_mm512_fmadd_ps(_mm512_set1_ps(k[j2]),factor,s1);
        }else{
            s0=_mm512_mul_ps(s0,factor);s1=_mm512_mul_ps(s1,factor);
        }
        _mm512_store_ps(state+j*16,s0);_mm512_store_ps(state+j2*16,s1);
        auto a=_mm512_fmadd_ps(s0,_mm512_set1_ps(dotkey[j]),_mm512_setzero_ps());
        p[g]=_mm512_fmadd_ps(s1,_mm512_set1_ps(dotkey[j2]),a);
    }
    return _mm512_add_ps(_mm512_add_ps(p[0],p[2]),_mm512_add_ps(p[1],p[3]));
}
template<bool UPDATE>
static inline __m512 gdn_reduce(float* state,const float* dotkey,const float*k,__m512 factor){
    __m512 t[4];
#pragma GCC unroll 4
    for(int r=0;r<4;r++){
        auto a=gdn_lane<UPDATE>(state,dotkey,k,r,factor);
        auto b=gdn_lane<UPDATE>(state,dotkey,k,r+4,factor);
        auto c=gdn_lane<UPDATE>(state,dotkey,k,r+8,factor);
        auto d=gdn_lane<UPDATE>(state,dotkey,k,r+12,factor);
        t[r]=_mm512_add_ps(_mm512_add_ps(d,b),_mm512_add_ps(c,a));
    }
    return _mm512_add_ps(_mm512_add_ps(t[0],t[2]),_mm512_add_ps(t[1],t[3]));
}
static void scan_values(const V&qkv,const V&decay,const V&beta,V&out,int T,int head,int j0){
    constexpr int G=16,D=128,W=G*D,C=3*W;
    alignas(64) float state[D][16]={};
    auto scale=_mm512_set1_ps(1.f/sqrtf(D));
    for(int t=0;t<T;t++){
        const float* q=qkv.data()+(size_t)t*C+head*D,*k=q+W,*v=q+2*W;
        auto d=gdn_reduce<false>(&state[0][0],k,k,_mm512_set1_ps(decay[(size_t)t*G+head]));
        auto delta=_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v+j0),d),_mm512_set1_ps(beta[(size_t)t*G+head]));
        auto y=gdn_reduce<true>(&state[0][0],q,k,delta);
        _mm512_storeu_ps(out.data()+(size_t)t*W+head*D+j0,_mm512_mul_ps(y,scale));
    }
}
// Separate float multiply/add is required for exact convolution and
// refiner residual. For depthwise conv, vectorize over channels instead of
// crossing tap reductions or rounding with an implicit FMA.
__attribute__((optimize("fp-contract=off")))
static void conv_row(const float* input,const float* wt,float* output,int t,int C) {
    for(int c=0;c<C;c+=16){
        __m512 v=_mm512_setzero_ps();
        for(int j=0;j<4;j++){
            int k=t+j-3;
            if(k>=0)v=_mm512_add_ps(v,_mm512_mul_ps(_mm512_loadu_ps(input+(size_t)k*C+c),_mm512_loadu_ps(wt+j*C+c)));
        }
        _mm512_storeu_ps(output+c,v);
    }
}
#include "gdn-fusions.hpp"
__attribute__((optimize("fp-contract=off")))
static void add_scaled(float* x,const float* val,float scale,int D){
    __m512 s=_mm512_set1_ps(scale);
    for(int d=0;d<D;d+=16)_mm512_storeu_ps(x+d,_mm512_add_ps(_mm512_loadu_ps(x+d),_mm512_mul_ps(s,_mm512_loadu_ps(val+d))));
}
struct Model {
    ace_native::FloatPoolGuard float_pool_guard; // destroyed after other Model members
    Bank bank;
    std::unordered_map<string,std::unique_ptr<Mat>> mats;
    bool verbose;bool dbg=false;
    void dump(const char*name,const V&v){if(dbg&&getenv("DIT_DUMP"))wr(string(getenv("DIT_DUMP"))+"."+name,v);}
    V projection_out;
    V rope_cs,rope_sn;int rope_cached=0;
    void ensure_rope(int T){
        if(T<=rope_cached)return;
        rope_cs.resize((size_t)T*32);rope_sn.resize((size_t)T*32);
        const float scale=powf(10000000.f,-2.f/64.f);
        for(int t=rope_cached;t<T;t++){
            float fac=float(t);
            for(int j=0;j<32;j++,fac*=scale){
                rope_cs[(size_t)t*32+j]=cosf(fac);rope_sn[(size_t)t*32+j]=sinf(fac);
            }
        }
        rope_cached=T;
    }
    void rope_apply(float*x,int t,int D,bool cached){
        if(!cached){rope(x,t,D);return;}
        for(int j=0;j<32;j++){
            float cs=rope_cs[(size_t)t*32+j],sn=rope_sn[(size_t)t*32+j],x0=x[j],x1=x[j+32];
            x[j]=x0*cs-x1*sn;x[j+32]=x0*sn+x1*cs;
        }
    }
    struct Window {
        int T=0,P=0,L=0;
        V projection_suffix; // rows [target-placeholder, source, mask, time-mark]
        // Native model use is sequential; update just the dynamic target prefix
        // in the prepacked BF16 window on each flow evaluation.
        mutable std::vector<uint16_t> bf_suffix;
        V music_projection,text_prefix;
    };

    double mat_s=0;int calls=0;
    Model(const string&p,const string&i):bank(p,i),verbose(getenv("DIT_PROFILE")!=nullptr){}
    const W& w(const string& n){return bank[n];}
    V weights(const string& n){return vdense(w(n));}
    Mat& matrix(const string&n,int n0=0,int m0=0){
        auto it=mats.find(n);if(it==mats.end())it=mats.emplace(n,std::make_unique<Mat>(w(n),m0,n0)).first;
        return *it->second;
    }
    V linear(const string& n,const V&x,int T,int n0=0,int m0=0,const Q8Rows* shared=nullptr,const APRows* pack=nullptr){
        auto it=mats.find(n);
        if(it==mats.end())it=mats.emplace(n,std::make_unique<Mat>(w(n),m0,n0)).first;
        double st=now();V out=project(*it->second,x,T,shared,pack);double s=now()-st;mat_s+=s;calls++;
        if(verbose)fprintf(stderr,"mat %s %dx%d->%d %.6f\n",n.c_str(),T,it->second->n,it->second->m,s);
        return out;
    }
    V affine(const string&p,const V&x,int T,int n0=0,int m0=0){
        V y=linear(p+".weight",x,T,n0,m0),b=weights(p+".bias");int D=b.size();
        if(y.size()!=size_t(T)*D)throw std::runtime_error("bias shape "+p);
#pragma omp parallel for
        for(int t=0;t<T;t++)for(int j=0;j<D;j++)y[(size_t)t*D+j]+=b[j];return y;
    }
    static V rev(const V&x,int T,int H){
        V out(x.size());for(int t=0;t<T;t++)memcpy(out.data()+(size_t)(T-1-t)*H,x.data()+(size_t)t*H,H*4);return out;
    }
    V attn(const string&p,const V&h,int T,bool causal,V&query){
        constexpr int G=8,D=256,H=G*D,KH=2*D;
        auto shared=quant_rows(h,h.size()/T,T);
        APRows pack;if(tuned_env("DIT_TURN",2,0,2))pack=pack_act(shared,h.size()/T/256,T);
        const auto* pp=pack.empty()?nullptr:&pack;
        V qg=linear(p+"q_proj.weight",h,T,0,0,&shared,pp),k=linear(p+"k_proj.weight",h,T,0,0,&shared,pp),v=linear(p+"v_proj.weight",h,T,0,0,&shared,pp);
        query.resize((size_t)T*H);
        V vt(v.size());
#pragma omp parallel for
        for(int d=0;d<KH;d++)for(int t=0;t<T;t++)vt[(size_t)d*T+t]=v[(size_t)t*KH+d];
        V qn=weights(p+"q_norm.weight"),kn=weights(p+"k_norm.weight"),o((size_t)T*H);
        bool cached=tuned_env("DIT_ROPE_CACHE",0,0,1);if(cached)ensure_rope(T);
#pragma omp parallel for
        for(int t=0;t<T;t++){
            for(int g=0;g<G;g++){float*q=query.data()+(size_t)t*H+g*D;memcpy(q,qg.data()+(size_t)t*2*H+g*2*D,D*4);rms(q,qn.data(),D,true);rope_apply(q,t,D,cached);}
            for(int g=0;g<2;g++){float*q=k.data()+(size_t)t*KH+g*D;rms(q,kn.data(),D,true);rope_apply(q,t,D,cached);}
        }
        int batch=causal?1:tuned_env("DIT_ATTN_BATCH",1,1,4);
        if(batch>1&&tuned_env("DIT_ATTN_HEADGROUP",0,0,1)&&batch>=4){
            // Four query heads of each GQA key/value group at the same token
            // are independent but share key/value; use contiguous head strides.
#pragma omp parallel for collapse(2) schedule(static)
            for(int t=0;t<T;t++)for(int kv=0;kv<2;kv++){
                int g=kv*4;
                attend_tile<4>(o.data()+(size_t)t*H+g*D,D,query.data()+(size_t)t*H+g*D,D,
                    k.data()+kv*D,vt.data()+(size_t)kv*D*T,T,KH,D,4);
                for(int h=0;h<4;h++)for(int z=0;z<D;z++)
                    o[(size_t)t*H+(g+h)*D+z]*=sigm(qg[(size_t)t*2*H+(g+h)*2*D+D+z]);
            }
        }else if(batch>1){
            int B=batch<=2?2:4,tiles=(T+B-1)/B;
#pragma omp parallel for collapse(2) schedule(static)
            for(int g=0;g<G;g++)for(int tile=0;tile<tiles;tile++){
                int t=tile*B,count=std::min(B,T-t);
                if(B==4)attend_tile<4>(o.data()+(size_t)t*H+g*D,H,query.data()+(size_t)t*H+g*D,H,
                    k.data()+(g/4)*D,vt.data()+(size_t)(g/4)*D*T,T,KH,D,count);
                else attend_tile<2>(o.data()+(size_t)t*H+g*D,H,query.data()+(size_t)t*H+g*D,H,
                    k.data()+(g/4)*D,vt.data()+(size_t)(g/4)*D*T,T,KH,D,count);
                for(int b=0;b<count;b++)for(int z=0;z<D;z++)
                    o[(size_t)(t+b)*H+g*D+z]*=sigm(qg[(size_t)(t+b)*2*H+g*2*D+D+z]);
            }
        }else{
#pragma omp parallel for collapse(2) schedule(dynamic,4)
            for(int t=0;t<T;t++)for(int g=0;g<G;g++){
                float* out=o.data()+(size_t)t*H+g*D;
                attend_head(out,query.data()+(size_t)t*H+g*D,k.data()+(g/4)*D,vt.data()+(size_t)(g/4)*D*T,T,KH,D,causal?t+1:T);
                for(int z=0;z<D;z++)out[z]*=sigm(qg[(size_t)t*2*H+g*2*D+D+z]);
            }
        }
        return linear(p+"o_proj.weight",o,T);
    }
    V gdn(const string&p,const V&h,int T,int H,V&query,bool reverse=false){
        constexpr int G=16,D=128,W=G*D,C=3*W;
        bool smallf=tuned_env("DIT_BF_SMALL_FUSE",0,0,1);
        Q8Rows quant;std::vector<uint16_t> bf;
        if(smallf){auto both=quant_bf_rows(h,H,T);quant=std::move(both.first);bf=std::move(both.second);}
        else quant=quant_rows(h,H,T);
        APRows pack;if(tuned_env("DIT_TURN",2,0,2)==1)pack=pack_act(quant,H/256,T);
        const auto* pp=pack.empty()?nullptr:&pack;
        V z=linear(p+"in_proj_qkv.weight",h,T,0,0,&quant,pp);
        dump("qkv-proj",z);
        V conv=weights(p+"conv1d.weight"),qkv(z.size()),a,b;
        if(smallf){
            double st=now();Mat&ma=matrix(p+"in_proj_a.weight");Mat&mb=matrix(p+"in_proj_b.weight");
            auto r=project_bf_dual_small(ma,mb,bf,T);a=std::move(r.first);b=std::move(r.second);
            double sec=now()-st;mat_s+=sec;calls+=2;
            if(verbose)fprintf(stderr,"mat %s %dx%d->%d %.6f\n",(p+"in_proj_ab_fused").c_str(),T,H,ma.m+mb.m,sec);
        }else{a=linear(p+"in_proj_a.weight",h,T);b=linear(p+"in_proj_b.weight",h,T);}
        V dt=weights(p+"dt_bias"),A=weights(p+"A_log"),gn=weights(p+"norm.weight");
        bool fixedA=tuned_env("DIT_GDN_CONST",0,0,1);
        if(fixedA)for(float&x:A)x=expf(x);
        V convt(conv.size());for(int c=0;c<C;c++)for(int j=0;j<4;j++)convt[j*C+c]=conv[c*4+j];
        query.resize((size_t)T*W);
        V debug_conv; if(dbg)debug_conv.resize(qkv.size());
        bool fuse=reverse||tuned_env("DIT_GDN_FUSE",0,0,1);
        V ar,br;if(reverse){ar.resize(a.size());br.resize(b.size());}
#pragma omp parallel for
        for(int t=0;t<T;t++){
            int orig=reverse?T-1-t:t;
            if(fuse)conv_silu_row(z.data(),convt.data(),qkv.data()+(size_t)t*C,t,T,C,reverse);
            else {conv_row(z.data(),convt.data(),qkv.data()+(size_t)t*C,t,C);compatible_silu(qkv.data()+(size_t)t*C,C);}
            if(dbg)memcpy(debug_conv.data()+(size_t)t*C,qkv.data()+(size_t)t*C,C*4);
            memcpy(query.data()+(size_t)orig*W,qkv.data()+(size_t)t*C,W*4);
            for(int i=0;i<2*G;i++)l2(qkv.data()+(size_t)t*C+i*D,D);
            for(int g=0;g<G;g++){
                size_t p0=(size_t)t*G+g,p1=(size_t)orig*G+g;float f=a[p1]+dt[g];
                float sp=f>20.f?f:log1pf(expf(f));float da=expf(-(fixedA?A[g]:expf(A[g]))*sp),db=sigm(b[p1]);
                if(reverse){ar[p0]=da;br[p0]=db;}else{a[p0]=da;b[p0]=db;}
            }
        }
        if(reverse){a=std::move(ar);b=std::move(br);}
        if(dbg)dump("conv",debug_conv);dump("unit-qk",qkv);dump("g-exp",a);dump("beta",b);
        V out((size_t)T*W);
        const int rows=tuned_env("DIT_SCAN_ROWS",64,32,128);
        if(tuned_env("DIT_SCAN_VALUES",0,0,1)){
#pragma omp parallel for schedule(static)
            for(int j=0;j<G*8;j++)scan_values(qkv,a,b,out,T,j/8,(j%8)*16);
        }else if(tuned_env("DIT_SCAN_PAIR",0,0,1)){
            if(rows==32){
#pragma omp parallel for schedule(static)
                for(int j=0;j<G*4;j++)scan_rows2<32>(qkv,a,b,out,T,j/4,(j%4)*32);
            }else if(rows==64){
#pragma omp parallel for schedule(static)
                for(int j=0;j<G*2;j++)scan_rows2<64>(qkv,a,b,out,T,j/2,(j%2)*64);
            }else{
#pragma omp parallel for schedule(static)
                for(int j=0;j<G;j++)scan_rows2<128>(qkv,a,b,out,T,j,0);
            }
        }else if(rows==32){
#pragma omp parallel for schedule(static)
            for(int j=0;j<G*4;j++)scan_head_rows<32>(qkv,a,b,out,T,j/4,(j%4)*32);
        }else if(rows==64){
#pragma omp parallel for schedule(static)
            for(int j=0;j<G*2;j++)scan_head_rows<64>(qkv,a,b,out,T,j/2,(j%2)*64);
        }else{
#pragma omp parallel for schedule(static)
            for(int j=0;j<G;j++)scan_head_rows<128>(qkv,a,b,out,T,j,0);
        }
        dump("scan",out);
        z=linear(p+"in_proj_z.weight",h,T,0,0,&quant,pp);
        V gated;if(reverse)gated.resize(out.size());
#pragma omp parallel for
        for(int t=0;t<T;t++){
            for(int g=0;g<G;g++)rms(out.data()+(size_t)t*W+g*D,gn.data(),D,false);
            int orig=reverse?T-1-t:t;
            if(fuse)gate_silu_mul(reverse?gated.data()+(size_t)orig*W:out.data()+(size_t)t*W,
                                  out.data()+(size_t)t*W,z.data()+(size_t)orig*W,W);
            else{
                compatible_silu(z.data()+(size_t)t*W,W);
                for(int j=0;j<W;j++)out[(size_t)t*W+j]*=z[(size_t)t*W+j];
            }
        }
        if(reverse)out=std::move(gated);
        dump("gated",out);V yy=linear(p+"out_proj.weight",out,T);dump("mixed",yy);return yy;
    }
    void refine(const string&p,const V&q,V&x,int T,int start,int D){
        if(!bank.w.count(p+"refiner_key"))return;
        V k=weights(p+"refiner_key"),v=weights(p+"refiner_value");
        const float scale=weights(p+"refiner_scale")[0];
        constexpr int H=2048;
        int rows=k.size()/H;V vt(v.size());
        for(int d=0;d<H;d++)for(int r=0;r<rows;r++)vt[(size_t)d*rows+r]=v[(size_t)r*H+d];
#pragma omp parallel for collapse(2) schedule(static)
        for(int t=start;t<T;t++)for(int g=0;g<H/D;g++){
            float out[256];
            attend_head(out,q.data()+(size_t)t*H+g*D,k.data()+g*D,vt.data()+(size_t)g*D*rows,rows,H,D);
            add_scaled(x.data()+(size_t)t*H+g*D,out,scale,D);
        }
    }
    V tower(string pre,const string& fin,V x,int T,int H,bool causal,int audio_start){
        if(!causal && getenv("DIT_FORCE_INPUT"))x=read(getenv("DIT_FORCE_INPUT"),x.size());
        if(!causal && getenv("DIT_DUMP"))wr(string(getenv("DIT_DUMP"))+".input",x);
        for(int i=0;i<24;i++){
            double st=now(),mat_before=mat_s;string p=pre+"layers."+std::to_string(i)+".";
            dbg=!causal&&i==0;V h=tuned_env("DIT_NORM_FROM",0,0,1)?norm_from(x,weights(p+"input_layernorm.weight"),H,true):norm(x,weights(p+"input_layernorm.weight"),H,true),q,mixed;dump("norm1",h);
            bool full=bank.w.count(p+"self_attn.q_proj.weight");
            if(full)mixed=attn(p+"self_attn.",h,T,causal,q);
            else if(!causal && i%2){
                if(tuned_env("DIT_GDN_REVERSE",0,0,1)&&!getenv("DIT_DUMP"))mixed=gdn(p+"linear_attn.",h,T,H,q,true);
                else {mixed=rev(gdn(p+"linear_attn.",rev(h,T,H),T,H,q),T,H);q=rev(q,T,2048);}
            }
            else mixed=gdn(p+"linear_attn.",h,T,H,q);
            if(!causal)refine(p,q,mixed,T,audio_start,full?256:128);
            bool fuse_ffn=tuned_env("DIT_FFN_FUSE",0,0,1)&&tuned_env("DIT_TURN",2,0,2)&&!getenv("DIT_DUMP")
                &&w(p+"mlp.gate_proj.weight").typ==13&&w(p+"mlp.up_proj.weight").typ==13&&(w(p+"mlp.down_proj.weight").typ==14||(T>=4&&tuned_env("DIT_FFN_Q5_FUSE",0,0,1)&&w(p+"mlp.down_proj.weight").typ==13))
                &&w(p+"mlp.gate_proj.weight").rows%256==0;
            Q8Rows quant;
            if(fuse_ffn&&tuned_env("DIT_FFN_NORM_Q8",0,0,1)){
                quant=residual_norm_quant(x,mixed,weights(p+"post_attention_layernorm.weight"),H,T);
            }else{
                x=add(std::move(x),mixed);
                h=tuned_env("DIT_NORM_FROM",0,0,1)?norm_from(x,weights(p+"post_attention_layernorm.weight"),H,true):norm(x,weights(p+"post_attention_layernorm.weight"),H,true);
                dump("norm2",h);quant=quant_rows(h,H,T);
            }
            APRows pack;if(!fuse_ffn&&tuned_env("DIT_TURN",2,0,2)==1)pack=pack_act(quant,H/256,T);const auto* pp=pack.empty()?nullptr:&pack;
            V gate;
            if(fuse_ffn){
                double fst=now();
                Mat&g=matrix(p+"mlp.gate_proj.weight");Mat&u=matrix(p+"mlp.up_proj.weight");Mat&d=matrix(p+"mlp.down_proj.weight");
                auto out=fused_ffn_project(g,u,d,quant,T);double sec=now()-fst;mat_s+=sec;calls+=3;
                if(verbose)fprintf(stderr,"mat %s %dx%d->%d %.6f\n",(p+"mlp.ffn_fused").c_str(),T,H,H,sec);
                x=add(std::move(x),out);
                dbg=false;if(verbose)fprintf(stderr,"layer %s T=%d %.6f mat %.6f\n",p.c_str(),T,now()-st,mat_s-mat_before);
                continue;
            }
            if(tuned_env("DIT_PAIR",1,0,1)){
                double st=now();Mat& g=matrix(p+"mlp.gate_proj.weight");Mat& u=matrix(p+"mlp.up_proj.weight");
                gate=pair_project(g,u,quant,T);double d=now()-st;mat_s+=d;calls+=2;
                if(verbose)fprintf(stderr,"mat %s %dx%d->%d %.6f\n",(p+"mlp.gate_up_pair").c_str(),T,g.n,g.m,d);
            }else{
                gate=linear(p+"mlp.gate_proj.weight",h,T,0,0,&quant,pp);auto up=linear(p+"mlp.up_proj.weight",h,T,0,0,&quant,pp);
#pragma omp parallel for
                for(size_t j=0;j<gate.size()/16;j++){auto v=compatible_v_silu(_mm512_loadu_ps(gate.data()+16*j));_mm512_storeu_ps(gate.data()+16*j,_mm512_mul_ps(v,_mm512_loadu_ps(up.data()+16*j)));}
            }
            dump("swiglu",gate);
            x=add(std::move(x),linear(p+"mlp.down_proj.weight",gate,T));
            if(!causal && getenv("DIT_DUMP"))wr(string(getenv("DIT_DUMP"))+".L"+std::to_string(i),x);
            dbg=false;if(verbose)fprintf(stderr,"layer %s T=%d %.6f mat %.6f\n",p.c_str(),T,now()-st,mat_s-mat_before);
        }
        return norm(std::move(x),weights(fin),H,true);
    }
    V encode(const string& p,int T,const std::vector<int32_t>& ids){
        V x((size_t)T*1024);
        for(int t=0;t<T;t++)dequant_row(w(p+".embed_tokens.weight"),ids[t],x.data()+(size_t)t*1024);
        auto y=tower(p+".transformer.",p+".norm.weight",std::move(x),T,1024,true,0);
        // Clear one-shot text encoder packs; backbone remains warm across denoising evaluations.
        for(auto it=mats.begin();it!=mats.end();)if(it->first.rfind(p+".",0)==0)it=mats.erase(it);else++it;
        return y;
    }
    Window prepare_window(const V&prompt,const V&lyrics,const V&source,
                          const std::vector<int32_t>&codes,const std::vector<int32_t>&mask){
        constexpr int H=2048;
        if(source.size()%128||prompt.size()%1024||lyrics.size()%1024||
           codes.size()!=source.size()/128||mask.size()!=codes.size()||codes.empty()||prompt.empty()||lyrics.empty())
            throw std::runtime_error("invalid DiT window shape");
        Window win;
        const int T=win.T=codes.size();win.P=prompt.size()/1024;win.L=lyrics.size()/1024;
        auto sa=affine("model.src_proj",source,T);
        const auto& maskw=w("model.embeddings.mask_embed.weight");
        const auto& marks=w("model.embeddings.time_embed.weight"),music=w("model.embeddings.ace_music_token_embed.weight");
        for(int t=0;t<T;t++)if(codes[t]<0||size_t(codes[t])>=music.rows||mask[t]<0||size_t(mask[t])>=maskw.rows)
            throw std::runtime_error("code or mask index outside embedding table");
        win.projection_suffix.resize((size_t)T*H*4);
        V mus((size_t)T*music.n);
#pragma omp parallel for
        for(int t=0;t<T;t++){
            float*dst=win.projection_suffix.data()+(size_t)t*H*4;
            std::fill(dst,dst+H,0.0f);
            memcpy(dst+H,sa.data()+(size_t)t*H,H*4);dequant_row(maskw,mask[t],dst+2*H);
            dequant_row(marks,t%5?0:std::min(t/5+1,(int)marks.rows-1),dst+3*H);
            dequant_row(music,codes[t],mus.data()+(size_t)t*music.n);
        }
        if(tuned_env("DIT_CACHE_BF_WINDOW",0,0,1)){
            win.bf_suffix=bf_pack_rows(win.projection_suffix,4*H,T);
            V().swap(win.projection_suffix);
        }
        win.music_projection=linear("model.embeddings.ace_music_token_proj.weight",mus,T);
        win.text_prefix=affine("model.prompt_proj",prompt,win.P);
        V l=affine("model.lyric_proj",lyrics,win.L),null=weights("model.vocal_ref_encoder.null_token");
        win.text_prefix.insert(win.text_prefix.end(),l.begin(),l.end());win.text_prefix.insert(win.text_prefix.end(),null.begin(),null.end());
        return win;
    }
    V velocity(const V&x,const Window&win,float time){
        constexpr int H=2048;
        int T=win.T,S=win.P+win.L+2+T;
        if(x.size()!=size_t(T)*128)throw std::runtime_error("latent/window mismatch");
        V ta=affine("model.target_proj",x,T),z;
        if(!win.bf_suffix.empty()){
            double st=now();
#pragma omp parallel for schedule(static)
            for(int t=0;t<T;t++)bf_pack_row(ta.data()+(size_t)t*H,win.bf_suffix.data()+(size_t)t*4*H,H);
            Mat&mat=matrix("model.proj_in.weight",4*H,H);
            z=project_bf_packed(mat,win.bf_suffix,T);
            double sec=now()-st;mat_s+=sec;calls++;
            if(verbose)fprintf(stderr,"mat model.proj_in.cached %dx%d->%d %.6f\n",T,4*H,H,sec);
            V bias=weights("model.proj_in.bias");
#pragma omp parallel for
            for(int t=0;t<T;t++)for(int j=0;j<H;j++){
                size_t i=(size_t)t*H+j;float v=z[i]+bias[j];z[i]=v+win.music_projection[i];
            }
        }else{
            z=win.projection_suffix;
#pragma omp parallel for
            for(int t=0;t<T;t++)memcpy(z.data()+(size_t)t*H*4,ta.data()+(size_t)t*H,H*4);
            z=add(affine("model.proj_in",z,T,4*H,H),win.music_projection);
        }
        V te(256);
        for(int i=0;i<128;i++){float arg=time*expf(-logf(10000.f)*float(i)/128.f);te[i]=cosf(arg);te[128+i]=sinf(arg);}
        te=affine("model.t_embed.mlp.0",te,1);compatible_silu(te.data(),te.size());
        te=affine("model.t_embed.mlp.2",te,1);
        V seq=win.text_prefix;seq.insert(seq.end(),te.begin(),te.end());seq.insert(seq.end(),z.begin(),z.end());
        auto out=tower("model.transformer.","model.final_norm.weight",std::move(seq),S,H,false,S-T);
        V body(out.begin()+(size_t)(S-T)*H,out.end());
        // ConvTranspose1d 1x1 is [1, output, input] in the file. Upstream converts to
        // an FP32 linear of shape [input,output], not BF16 dot. Preserve that choice.
        V y((size_t)T*H),bias=weights("model.proj_out.bias");
        if(projection_out.empty()){
            V trans=weights("model.proj_out.weight");projection_out.resize((size_t)H*H);
#pragma omp parallel for
            for(int o=0;o<H;o++)for(int k=0;k<H;k++)projection_out[(size_t)o*H+k]=trans[(size_t)k*H+o];
        }
        // Ensure the unused lanes of the last four-token microtile are backed.
        body.resize((size_t)((T+3)/4*4)*H,0.0f);
#pragma omp parallel for schedule(static)
        for(int g=0;g<H/8;g++)for(int t=0;t<T;t+=4)for(int j=g*8;j<g*8+8;j++)
            dot_f32_batch<4>(projection_out.data()+(size_t)j*H,body.data()+(size_t)t*H,H,std::min(4,T-t),y.data()+(size_t)t*H+j,H,bias[j]);
        return affine("model.flow_head",y,T);
    }
};
#ifndef DIT_NO_MAIN
int main(int argc,char**argv){
    if(argc!=11){std::cerr<<"native DIT.gguf index existing.latent.f32 T P L threads repeats prefix reference-prefix-or-'-'\n";return 1;}
    try{
        int T=atoi(argv[4]),P=atoi(argv[5]),L=atoi(argv[6]),threads=atoi(argv[7]),runs=atoi(argv[8]);string pre=argv[9],ref=argv[10];
        if(T<1||P<1||L<1||runs<1||threads<1)throw std::runtime_error("invalid dims");
        omp_set_num_threads(threads);double st=now();Model m(argv[1],argv[2]);double load=now()-st;
        auto x=read(argv[3],(size_t)T*128);
        V p,l;std::vector<int32_t> ids(std::max(P,L));for(size_t i=0;i<ids.size();i++)ids[i]=100+((i*13+7)%501);
        if(ref=="-"){
            st=now();p=m.encode("prompt_encoder",P,ids);std::cerr<<"prompt "<<now()-st<<"s\n";
            st=now();l=m.encode("lyrics_encoder",L,ids);std::cerr<<"lyrics "<<now()-st<<"s\n";
            wr(pre+".prompt",p);wr(pre+".lyric",l);
        } else {p=read(ref+".prompt",(size_t)P*1024);l=read(ref+".lyric",(size_t)L*1024);}
        V src((size_t)T*128);const auto&silence=m.w("silence_latents");if(size_t(T)>silence.rows)throw std::runtime_error("fixture exceeds silence source");
        memcpy(src.data(),silence.ptr,src.size()*4);
        std::vector<int32_t> codes(T),mask(T,1);for(int i=0;i<T;i++)codes[i]=(i*31+7)%16384;
        st=now();auto win=m.prepare_window(p,l,src,codes,mask);std::cerr<<"window prep "<<now()-st<<"s\n";
        V out;float time=getenv("DIT_TIME")?std::stof(getenv("DIT_TIME")):0.55f;
        auto cpu_s=[](){rusage r{};getrusage(RUSAGE_SELF,&r);return double(r.ru_utime.tv_sec+r.ru_stime.tv_sec)+1e-6*double(r.ru_utime.tv_usec+r.ru_stime.tv_usec);};
        for(int i=0;i<runs;i++){m.mat_s=0;m.calls=0;double c=cpu_s();st=now();out=m.velocity(x,win,time);double wall=now()-st;
            std::cerr<<"native velocity "<<i<<" wall "<<wall<<"s mat "<<m.mat_s<<"s calls "<<m.calls<<" cpu "<<cpu_s()-c<<"s\n";}
        wr(pre+".vel",out);rusage u{};getrusage(RUSAGE_SELF,&u);std::cerr<<"load "<<load<<" peak_rss_kib "<<u.ru_maxrss<<"\n";
        if(ace_native::FloatWriteFirst<float>::reuse())ace_native::FloatPool<float>::instance().report();
    }catch(const std::exception&e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}
}

#endif
