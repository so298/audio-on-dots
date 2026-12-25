// CPU-only representative BF16 projection benchmarks, actual drafter weights,
// deterministic synthetic activations (no sampling/audio).
#include "draft_kernels.h"
#include "draft_bf16_tiled.h"
#include <numeric>
#include <sys/resource.h>
using namespace ace_native;
static Mat input(int n,int T){Mat x(n,T);uint32_t s=123;
    for(auto&v:x.v){s=s*1664525u+1013904223u;v=bf_round((float)((s>>16)&65535)/65535.f-0.5f);}return x;
}
static void round_mat(Mat&x){
#pragma omp parallel for schedule(static) if(x.v.size()>=131072)
    for(size_t i=0;i<x.v.size();i++)x.v[i]=bf_round(x.v[i]);
}
static Mat base(const W&w,const Mat&x){
    auto a=bf_pack(x.v);Mat o(w.rows,x.t);
#pragma omp parallel for schedule(static)
    for(int r=0;r<o.n;r++)for(int i=0;i<o.t;i++)o.at(i)[r]=dot_bf(w.ptr+(size_t)r*w.rowbytes,a.data()+(size_t)i*w.n,w.n);
    round_mat(o);return o;
}
static Mat gate_base(const W&w,const W&u,const Mat&x){
    auto g=base(w,x),v=base(u,x);
#pragma omp parallel for schedule(static) if(g.v.size()>=16384)
    for(size_t i=0;i<g.v.size();i++)g.v[i]=bf_round(bf_round(silu(g.v[i]))*v.v[i]);return g;
}
static void verify(const Mat&a,const Mat&b){
    if(a.n!=b.n||a.t!=b.t||memcmp(a.v.data(),b.v.data(),a.v.size()*4))throw std::runtime_error("BF16 mismatch");
}
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"usage: kernel-bench DRAFT IDX\n");return 2;}
 Bank b(argv[1],argv[2]);int reps=12;
 puts("shape,N,M,T,repeat,variant,seconds,bit_exact");
 auto run=[&](const char*shape,const W&w,const W*up,int T){
    Mat x=input(w.n,T),ref=up?gate_base(w,*up,x):base(w,x);
    int variants=up?2:3;
    for(int j=0;j<reps;j++)for(int k=0;k<variants;k++){
        int variant=(k+j)%variants;double st=clock_s();Mat y;
        if(variant==0)y=up?gate_base(w,*up,x):base(w,x);
        else if(up)y=bf_fused_pair<true>(w,*up,x,T).first;
        else if(variant==1){y=draft_bf16_linear(w,x);round_mat(y);}
        else y=bf_linear_rows(w,x);
        double dt=clock_s()-st;verify(ref,y);
        const char*name=variant==0?"baseline":(up?"fused":variant==1?"tiled":"rows");
        printf("%s,%d,%zu,%d,%d,%s,%.9f,1\n",shape,w.n,w.rows,T,j,name,dt);
    }
 };
 const W &g=b["layers.0.mlp.gate_proj.weight"],&u=b["layers.0.mlp.up_proj.weight"],&d=b["layers.0.mlp.down_proj.weight"],
         &q=b["layers.0.self_attn.q_proj.weight"],&mark=b["markov_head.markov_w2.weight"],&fc=b["fc.weight"];
 for(int T:{1,2,4,8}){run("gate_up",g,&u,T);run("down",d,nullptr,T);run("q",q,nullptr,T);}
 for(int T:{1,2,16})run("fc",fc,nullptr,T);
 run("markov",mark,nullptr,1);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
