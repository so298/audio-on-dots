#include "mat.hpp"
#include <chrono>
#include <random>
#include <functional>
#include <sys/resource.h>
namespace native_dit {
#include "compact-q5.hpp"
}
using namespace native_dit;using std::string;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_stime.tv_sec+(r.ru_utime.tv_usec+r.ru_stime.tv_usec)*1e-6;}
static V input(int K,int T){V x((size_t)K*T);std::mt19937 r(123);std::uniform_real_distribution<float>d(-.2,.2);for(auto&v:x)v=d(r);return x;}
static void eq(const V&a,const V&b){if(a.size()!=b.size()||memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("compact result mismatch");}
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"usage: compact-bench MODEL INDEX\n");return 2;}
 Bank bank(argv[1],argv[2]);omp_set_num_threads(8);constexpr int T=930;
 puts("tensor,variant,repeat,baseline_s,candidate_s,baseline_cpu_s,candidate_cpu_s,bit_exact");
 for(auto name:{"model.transformer.layers.0.linear_attn.in_proj_qkv.weight","model.transformer.layers.0.linear_attn.out_proj.weight","model.transformer.layers.0.mlp.gate_proj.weight"}){
  auto&w=bank[name];Mat m(w);auto x=input(w.n,T);auto a=quant_rows(x,w.n,T);auto p=cprepare(m);
  fprintf(stderr,"panel_bytes_baseline=%zu compact=%zu all_code_rows_exact\n",sizeof(KPanel),sizeof(CPanel));
  auto base=[&](){return project(m,x,T,&a);};auto ref=base();
  auto test=[&](string variant,const std::function<V()>&op){
    eq(ref,op());
    for(int r=0;r<8;r++){
       double wall[2],cp[2];for(int k=0;k<2;k++){int m=(r+k)%2;double st=now(),c=cpu();auto y=m?op():base();cp[m]=cpu()-c;wall[m]=now()-st;eq(ref,y);}
       printf("%s,%s,%d,%.9f,%.9f,%.9f,%.9f,1\n",name,variant.c_str(),r,wall[0],wall[1],cp[0],cp[1]);
    }
  };
  for(int TB:{96,192})for(int KB:{2,4})for(int GS:{2,4}){
     string opt="T"+std::to_string(TB)+"_K"+std::to_string(KB)+"_GS"+std::to_string(GS);
     test(opt+"_M8",[&](){return cproject<8>(m,p.get(),a,T,TB,KB,GS);});
  }
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
