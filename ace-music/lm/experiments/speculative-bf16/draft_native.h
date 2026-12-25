// ACE Music DSpark music-stage diagnostic, reimplemented for CPU.
// Checkpoint architecture: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main/drafter
// The target's existing quantized table is shared; therefore proposal q is
// approximate relative to the released BF16 drafter, not target p.
#pragma once
#include "target/native_lm.h"
#include "draft_bf16_tiled.h"
#include "draft_kernels.h"
namespace ace_native {
struct DraftLayer {
    W q,k,v,o,g,u,d;
    F32 n1,n2,qn,kn;
    F32 keys,values;
};
class Draft {
public:
    static constexpr int H=2048,D=256,NH=8,NKV=2,ROW0=248044,ROWS=32801,MASK=248077;
    NativeLM&lm;Bank&bank;W fc,w1,w2;F32 hn,fn;std::vector<DraftLayer>layers;
    int context=0;
    // All flags are independently reversible; default is the unmodified runtime.
    bool rows=getenv("DRAFT_ROW_BLOCK"),fuse_kv=getenv("DRAFT_FUSE_KV"),
         fuse_gate=getenv("DRAFT_FUSE_GATE"),fuse_elt=getenv("DRAFT_FUSE_ELT"),
         direct_markov=getenv("DRAFT_DIRECT_MARKOV"),rope_cache=getenv("DRAFT_ROPE_CACHE"),
         profile=getenv("DRAFT_PROFILE");
    enum Part {FC,KV_APP,QKV_BLOCK,ATTN,O,GATE,DOWN,HEAD,MARKOV,OTHER,NP};
    struct Stat {double seconds=0;long calls=0;};
    std::array<Stat,NP> stats{};
    void stat(Part p,double t){if(profile){stats[p].seconds+=clock_s()-t;stats[p].calls++;}}
    void print_stats(const char*phase){
        if(!profile)return;
        const char *names[NP]={"fc","kv_append","qkv_block","attn","out_proj","gate_up","down_proj","head","markov","other"};
        for(int i=0;i<NP;i++)fprintf(stderr,"draft_profile,%s,%s,%ld,%.9f\n",phase,names[i],stats[i].calls,stats[i].seconds);
    }
    void clear_stats(){stats={};}
    F32 rot_s,rot_c;int rot_first=0,rot_n=0;
    void rotations(int first,int n){
        if(!rope_cache)return;
        rot_first=first;rot_n=n;rot_s.resize((size_t)n*D/2);rot_c.resize(rot_s.size());
        for(int i=0;i<n;i++)for(int j=0;j<D/2;j++){
            rot_s[(size_t)i*D/2+j]=bf_round(sinf((first+i)*freq[j]));
            rot_c[(size_t)i*D/2+j]=bf_round(cosf((first+i)*freq[j]));
        }
    }
    std::array<float,D/2>freq;
    Draft(NativeLM&l,Bank&b):lm(l),bank(b){
        fc=b["fc.weight"];w1=b["markov_head.markov_w1.weight"];w2=b["markov_head.markov_w2.weight"];
        hn=rounded_norm(b["hidden_norm.weight"]);fn=rounded_norm(b["norm.weight"]);
        if(fc.n!=5*H||fc.rows!=H||w1.n!=256||w1.rows!=ROWS||w2.n!=256||w2.rows!=ROWS)
            throw std::runtime_error("unsupported draft geometry");
        for(int i=0;i<5;i++){
            DraftLayer x;
            std::string p="layers."+std::to_string(i)+".";
            x.q=b[p+"self_attn.q_proj.weight"];x.k=b[p+"self_attn.k_proj.weight"];
            x.v=b[p+"self_attn.v_proj.weight"];x.o=b[p+"self_attn.o_proj.weight"];
            x.g=b[p+"mlp.gate_proj.weight"];x.u=b[p+"mlp.up_proj.weight"];x.d=b[p+"mlp.down_proj.weight"];
            x.n1=rounded_norm(b[p+"input_layernorm.weight"]);x.n2=rounded_norm(b[p+"post_attention_layernorm.weight"]);
            x.qn=rounded_norm(b[p+"self_attn.q_norm.weight"]);x.kn=rounded_norm(b[p+"self_attn.k_norm.weight"]);
            layers.push_back(std::move(x));
        }
        for(int i=0;i<D/2;i++)freq[i]=powf(10000000.f,-2.f*i/D);
    }
    static F32 rounded_norm(const W&w){auto n=getenv("DRAFT_UNSHIFTED_NORM")?dense(w):oneplus(w);for(auto&v:n)v=bf_round(v);return n;}
    static void round(Mat&x){
#pragma omp parallel for schedule(static) if(x.v.size()>=131072)
        for(size_t i=0;i<x.v.size();i++)x.v[i]=bf_round(x.v[i]);
    }
    Mat linear(const W&w,const Mat&x,int row0=0,int rows=-1){static const bool tiled=getenv("DRAFT_TILE_BF16");if(this->rows&&w.typ==30)return bf_linear_rows(w,x,row0,rows);Mat y=tiled&&w.typ==30?draft_bf16_linear(w,x,row0,rows):lm.linear(w,x,row0,rows);round(y);return y;}
    void norm(Mat&x,const F32&w){
        if(!fuse_elt){lm.norm(x,w);round(x);return;}
        if(w.size()!=size_t(x.n))throw std::runtime_error("norm dims");
#pragma omp parallel for schedule(static) if(x.t>4)
        for(int i=0;i<x.t;i++){rms(x.at(i),x.n,w.data());for(int j=0;j<x.n;j++)x.at(i)[j]=bf_round(x.at(i)[j]);}
    }
    void add(Mat&x,const Mat&y){
        if(!fuse_elt){lm.residual(x,y);round(x);return;}
        if(x.v.size()!=y.v.size())throw std::runtime_error("residual size");
#pragma omp parallel for schedule(static) if(x.v.size()>=16384)
        for(size_t i=0;i<x.v.size();i++)x.v[i]=bf_round(x.v[i]+y.v[i]);
    }
    void rotate(float*x,int pos,const F32&w){
        rms(x,D,w.data());
        for(int j=0;j<D/2;j++){
            float a=bf_round(x[j]),b=bf_round(x[j+D/2]);
            bool cached=rope_cache&&pos>=rot_first&&pos<rot_first+rot_n;
            float s=cached?rot_s[(size_t)(pos-rot_first)*D/2+j]:bf_round(sinf(pos*freq[j]));
            float c=cached?rot_c[(size_t)(pos-rot_first)*D/2+j]:bf_round(cosf(pos*freq[j]));
            x[j]=bf_round(bf_round(a*c)-bf_round(b*s));
            x[j+D/2]=bf_round(bf_round(b*c)+bf_round(a*s));
        }
    }
    void truncate(int n){
        if(n<0||n>context)throw std::runtime_error("draft rollback");
        for(auto&l:layers){l.keys.resize((size_t)n*NKV*D);l.values.resize(l.keys.size());}
        context=n;
    }
    void append(const Mat&taps,int keep){
        if(keep<1||keep>taps.t||taps.n!=5*H)throw std::runtime_error("draft taps");
        Mat input(taps.n,keep);memcpy(input.v.data(),taps.v.data(),input.v.size()*4);round(input);
        double t=clock_s();Mat features=linear(fc,input);norm(features,hn);stat(FC,t);
        rotations(context,keep);
        for(auto&l:layers){
            Mat h=features;norm(h,l.n1);
            t=clock_s();Mat k,v;
            if(fuse_kv){auto p=bf_fused_pair<false>(l.k,l.v,h,keep);k=std::move(p.first);v=std::move(p.second);}
            else {k=linear(l.k,h);v=linear(l.v,h);}
            stat(KV_APP,t);
            for(int i=0;i<keep;i++)for(int kv=0;kv<NKV;kv++)rotate(k.at(i)+kv*D,context+i,l.kn);
            l.keys.insert(l.keys.end(),k.v.begin(),k.v.end());l.values.insert(l.values.end(),v.v.begin(),v.v.end());
        }context+=keep;
    }
    Mat block(int32_t anchor,int count){
        if(anchor<ROW0||anchor>=ROW0+ROWS||count<1||count>8)throw std::runtime_error("draft stage/count");
        Mat hidden(H,count);
        for(int i=0;i<count;i++)dequant_row(lm.embed,i==0?anchor:MASK,hidden.at(i));
        round(hidden);norm(hidden,hn);rotations(context,count);
        for(auto&l:layers){
            Mat h=hidden;norm(h,l.n1);
            double t=clock_s();Mat q,k,v,o(H,count);
            // Only the anchor's K/V is visible to each block query.
            if(fuse_kv){auto r=bf_fused_qkv(l.q,l.k,l.v,h);q=std::move(r.q);k=std::move(r.k);v=std::move(r.v);}
            else {q=linear(l.q,h);Mat first(H,1);memcpy(first.at(0),h.at(0),H*4);k=linear(l.k,first);v=linear(l.v,first);}
            stat(QKV_BLOCK,t);t=clock_s();
            for(int kv=0;kv<NKV;kv++)rotate(k.at(0)+kv*D,context,l.kn);
#pragma omp parallel for schedule(static)
            for(int j=0;j<count*NH;j++){
                int row=j/NH,head=j%NH,kv=head/(NH/NKV);
                float*qr=q.at(row)+head*D,*dst=o.at(row)+head*D;
                rotate(qr,context+row,l.qn);
                F32 scores(context+1);float mx=-INFINITY;
                for(int t=0;t<=context;t++){
                    const float*kk=t==context?k.at(0)+kv*D:l.keys.data()+((size_t)t*NKV+kv)*D;
                    scores[t]=dot_f(qr,kk,D)*(1.f/16.f);mx=std::max(mx,scores[t]);
                }
                float sum=0;for(auto&s:scores){s=expf(s-mx);sum+=s;}for(auto&s:scores)s/=sum;
                __m512 acc[D/16];for(auto&a:acc)a=_mm512_setzero_ps();
                for(int t=0;t<=context;t++){
                    const float*vv=t==context?v.at(0)+kv*D:l.values.data()+((size_t)t*NKV+kv)*D;
                    __m512 a=_mm512_set1_ps(scores[t]);
                    for(int x=0;x<D/16;x++)acc[x]=_mm512_fmadd_ps(a,_mm512_loadu_ps(vv+x*16),acc[x]);
                }
                for(int x=0;x<D/16;x++)_mm512_storeu_ps(dst+x*16,acc[x]);
            }
            round(o);stat(ATTN,t);t=clock_s();add(hidden,linear(l.o,o));stat(O,t);
            h=hidden;norm(h,l.n2);t=clock_s();
            Mat g;
            if(fuse_gate){auto p=bf_fused_pair<true>(l.g,l.u,h,h.t);g=std::move(p.first);}
            else {
                g=linear(l.g,h);Mat u=linear(l.u,h);
#pragma omp parallel for schedule(static) if(g.v.size()>=16384)
                for(size_t i=0;i<g.v.size();i++)g.v[i]=bf_round(bf_round(silu(g.v[i]))*u.v[i]);
            }
            stat(GATE,t);t=clock_s();add(hidden,linear(l.d,g));stat(DOWN,t);
        }
        norm(hidden,fn);
        double t=clock_s();auto out=linear(lm.embed,hidden,ROW0,ROWS);stat(HEAD,t);return out;
    }
    void markov(float*logits,int prev){
        if(prev<ROW0||prev>=ROW0+ROWS)throw std::runtime_error("draft Markov stage");
        // We retained only rows of the music-stage tables.
        Mat v(w1.n,1);dequant_row(w1,prev-ROW0,v.at(0));
        double t=clock_s();
        if(direct_markov)bf_markov_add(logits,w2,v);
        else {auto bias=linear(w2,v);for(int i=0;i<ROWS;i++)logits[i]=bf_round(logits[i]+bias.at(0)[i]);}
        stat(MARKOV,t);
    }
};
}
