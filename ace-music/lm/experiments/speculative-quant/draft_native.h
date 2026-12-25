// ACE Music DSpark music-stage diagnostic, reimplemented for CPU.
// Checkpoint architecture: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main/drafter
// The target's existing quantized table is shared; therefore proposal q is
// approximate relative to the released BF16 drafter, not target p.
#pragma once
#include "target/native_lm.h"
#include "draft_bf16_tiled.h"
#include "draft_quant.h"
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
    DraftQuantBank quant;
    int context=0;
    double last_trunk_s=0,last_head_s=0;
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
        quant.pack(fc,quant.fc_bits);quant.pack(w2,quant.markov_bits);
        for(auto&l:layers){for(auto*p:{&l.q,&l.k,&l.v,&l.o})quant.pack(*p,quant.attn_bits);for(auto*p:{&l.g,&l.u,&l.d})quant.pack(*p,quant.mlp_bits);}
    }
    static F32 rounded_norm(const W&w){auto n=getenv("DRAFT_UNSHIFTED_NORM")?dense(w):oneplus(w);for(auto&v:n)v=bf_round(v);return n;}
    static void round(Mat&x){
#pragma omp parallel for schedule(static) if(x.v.size()>=131072)
        for(size_t i=0;i<x.v.size();i++)x.v[i]=bf_round(x.v[i]);
    }
    Mat linear(const W&w,const Mat&x,int row0=0,int rows=-1){
        static const bool tiled=getenv("DRAFT_TILE_BF16");
        const DraftQW* qw=quant.find(w);
        Mat y;
        if(qw){
            if(row0||rows!=-1)throw std::runtime_error("quant full projection only");
            y=qw->matmul(x);
        }else y=tiled&&w.typ==30?draft_bf16_linear(w,x,row0,rows):lm.linear(w,x,row0,rows);
        round(y);return y;
    }
    std::vector<Mat> linear_group(const Mat&x,std::initializer_list<const W*> ws){
        std::vector<const DraftQW*> qw;bool all=quant.grouped;
        for(auto*w:ws){auto*p=quant.find(*w);qw.push_back(p);all=all&&p;}
        if(all){auto y=quant.group(x,qw);for(auto&m:y)round(m);return y;}
        std::vector<Mat> y;for(auto*w:ws)y.push_back(linear(*w,x));return y;
    }
    void norm(Mat&x,const F32&w){lm.norm(x,w);round(x);}
    void add(Mat&x,const Mat&y){lm.residual(x,y);round(x);}
    void rotate(float*x,int pos,const F32&w){
        rms(x,D,w.data());
        for(int j=0;j<D/2;j++){
            float a=bf_round(x[j]),b=bf_round(x[j+D/2]);
            float s=bf_round(sinf(pos*freq[j])),c=bf_round(cosf(pos*freq[j]));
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
        Mat features=linear(fc,input);norm(features,hn);
        for(auto&l:layers){
            Mat h=features;norm(h,l.n1);
            auto kv=linear_group(h,{&l.k,&l.v});Mat k=std::move(kv[0]),v=std::move(kv[1]);
            for(int i=0;i<keep;i++)for(int kv=0;kv<NKV;kv++)rotate(k.at(i)+kv*D,context+i,l.kn);
            l.keys.insert(l.keys.end(),k.v.begin(),k.v.end());l.values.insert(l.values.end(),v.v.begin(),v.v.end());
        }context+=keep;
    }
    Mat block(int32_t anchor,int count){
        double stage=clock_s();
        if(anchor<ROW0||anchor>=ROW0+ROWS||count<1||count>8)throw std::runtime_error("draft stage/count");
        Mat hidden(H,count);
        for(int i=0;i<count;i++)dequant_row(lm.embed,i==0?anchor:MASK,hidden.at(i));
        round(hidden);norm(hidden,hn);
        for(auto&l:layers){
            Mat h=hidden;norm(h,l.n1);
            Mat q,k,v,o(H,count);
            // Only the anchor's K/V is visible to each block query.
            if(count==1){
                auto qkv=linear_group(h,{&l.q,&l.k,&l.v});
                q=std::move(qkv[0]);k=std::move(qkv[1]);v=std::move(qkv[2]);
            }else{
                q=linear(l.q,h);
                Mat first(H,1);memcpy(first.at(0),h.at(0),H*4);
                auto kv=linear_group(first,{&l.k,&l.v});k=std::move(kv[0]);v=std::move(kv[1]);
            }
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
            round(o);add(hidden,linear(l.o,o));
            h=hidden;norm(h,l.n2);
            auto gu=linear_group(h,{&l.g,&l.u});Mat g=std::move(gu[0]),u=std::move(gu[1]);
#pragma omp parallel for schedule(static) if(g.v.size()>=16384)
            for(size_t i=0;i<g.v.size();i++)g.v[i]=bf_round(bf_round(silu(g.v[i]))*u.v[i]);
            add(hidden,linear(l.d,g));
        }
        norm(hidden,fn);
        last_trunk_s=clock_s()-stage;stage=clock_s();
        auto logits=linear(lm.embed,hidden,ROW0,ROWS);last_head_s=clock_s()-stage;return logits;
    }
    void markov(float*logits,int prev){
        if(prev<ROW0||prev>=ROW0+ROWS)throw std::runtime_error("draft Markov stage");
        // We retained only rows of the music-stage tables.
        Mat v(w1.n,1);dequant_row(w1,prev-ROW0,v.at(0));
        auto bias=linear(w2,v);
        for(int i=0;i<ROWS;i++)logits[i]=bf_round(logits[i]+bias.at(0)[i]);
    }
};
}
