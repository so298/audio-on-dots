#include "mat.hpp"
#include <chrono>
#include <random>
#include <functional>
#include <sys/resource.h>
namespace native_dit {
#include "group-panel.hpp"
}
using namespace native_dit;using std::string;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_stime.tv_sec+1e-6*(r.ru_utime.tv_usec+r.ru_stime.tv_usec);}
static V make(int K,int T){V x((size_t)K*T);std::mt19937 r(123);std::uniform_real_distribution<float>d(-.2,.2);for(auto&v:x)v=d(r);return x;}
static void eq(const V&a,const V&b){if(a.size()!=b.size()||memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("nonexact group kernel");}
int main(int argc,char**argv){try{
 if(argc!=4){fprintf(stderr,"usage: group-bench MODEL INDEX single|pair\n");return 2;}
 Bank bank(argv[1],argv[2]);string mode=argv[3];constexpr int T=930;omp_set_num_threads(8);
 puts("variant,repeat,baseline_s,candidate_s,baseline_cpu_s,candidate_cpu_s,bit_exact");
 auto test=[&](string name,const V&ref,const std::function<V()>&base,const std::function<V()>&opt){
    eq(ref,opt());
    for(int r=0;r<6;r++){
      double sec[2],cp[2];for(int k=0;k<2;k++){int m=(r+k)%2;double st=now(),c=cpu();auto o=m?opt():base();cp[m]=cpu()-c;sec[m]=now()-st;eq(ref,o);}
      printf("%s,%d,%.9f,%.9f,%.9f,%.9f,1\n",name.c_str(),r,sec[0],sec[1],cp[0],cp[1]);
    }
 };
 string p="model.transformer.layers.0.";
 if(mode=="single"){
   for(auto nm:{"linear_attn.in_proj_qkv.weight","linear_attn.out_proj.weight"}){
      auto&w=bank[p+nm];Mat m(w);auto x=make(w.n,T);auto a=quant_rows(x,w.n,T);auto base=[&](){return project(m,x,T,&a);};V ref=base();
      for(int TB:{96,192})for(int KB:{1,2,4}){
        string s=string(nm)+"_T"+std::to_string(TB)+"_K"+std::to_string(KB);
        test(s+"_G2M4",ref,base,[&](){return group_project<4,2,false>(m,a,T,TB,KB);});
        test(s+"_G4M2",ref,base,[&](){return group_project<2,4,false>(m,a,T,TB,KB);});
        if(KB>1){
           test(s+"_G2M4_KEEP",ref,base,[&](){return group_project<4,2,true>(m,a,T,TB,KB);});
           test(s+"_G4M2_KEEP",ref,base,[&](){return group_project<2,4,true>(m,a,T,TB,KB);});
        }
      }
   }
 }else{
   auto&wg=bank[p+"mlp.gate_proj.weight"];auto&wu=bank[p+"mlp.up_proj.weight"];Mat g(wg),u(wu);
   auto x=make(wg.n,T);auto a=quant_rows(x,wg.n,T);auto base=[&](){return pair_project(g,u,a,T);};V ref=base();
   for(int TB:{96,192})for(int KB:{1,2,4}){
      string s="pair_T"+std::to_string(TB)+"_K"+std::to_string(KB);
      test(s+"_G4M2",ref,base,[&](){return group_pair_project<2,false>(g,u,a,T,TB,KB);});
      test(s+"_G4M3",ref,base,[&](){return group_pair_project<3,false>(g,u,a,T,TB,KB);});
      if(KB>1)test(s+"_G4M2_KEEP",ref,base,[&](){return group_pair_project<2,true>(g,u,a,T,TB,KB);});
   }
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
