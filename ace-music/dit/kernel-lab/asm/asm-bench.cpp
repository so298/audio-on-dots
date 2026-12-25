#include "mat.hpp"
#include "asm-kernels.hpp"
#include <chrono>
#include <random>
#include <functional>
#include <sys/resource.h>
using namespace native_dit;using std::string;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_stime.tv_sec+(r.ru_utime.tv_usec+r.ru_stime.tv_usec)*1e-6;}
static V input(int K,int T){V x((size_t)K*T);std::mt19937 r(42);std::uniform_real_distribution<float>d(-.2,.2);for(auto&v:x)v=d(r);return x;}
static void eq(const float*a,const float*b,size_t n){
 if(memcmp(a,b,n*4)){size_t bad=0;float m=0;for(size_t i=0;i<n;i++){bad+=memcmp(a+i,b+i,4)!=0;m=std::max(m,std::abs(a[i]-b[i]));}
 fprintf(stderr,"mismatch %zu/%zu max %.9g\n",bad,n,m);throw std::runtime_error("asm mismatch");}
}
static void eq(const V&a,const V&b){if(a.size()!=b.size())throw std::runtime_error("size");eq(a.data(),b.data(),a.size());}
int main(int argc,char**argv){try{
 if(argc!=4){fprintf(stderr,"usage: asm-bench MODEL INDEX unit|pair|turn\n");return 2;}
 Bank bank(argv[1],argv[2]);omp_set_num_threads(8);constexpr int T=930;
 auto&wg=bank["model.transformer.layers.0.mlp.gate_proj.weight"];auto&wu=bank["model.transformer.layers.0.mlp.up_proj.weight"];auto&wd=bank["model.transformer.layers.0.mlp.down_proj.weight"];
 string mode=argv[3];
 Mat gate(wg),up(wu),down(wd);V h=input(wg.n,T),x=input(wd.n,T);auto a=quant_rows(h,wg.n,T);auto p=pack_act(quant_rows(x,wd.n,T),wd.n/256,T);
 if(mode=="unit"){
  gate.prepare();up.prepare();down.prepare_turn(8);
  int AT=(T+47)/48*48,K=gate.n/256,DK=down.n/256,tiles=(T+15)/16,checks=0;
  for(int g=0;g<32;g+=3)for(int t=0;t<64;t+=7)for(int KB:{1,2,4,8})for(int add:{0,1}){
   alignas(64)float g0[64],u0[64],g1[64],u1[64];for(int i=0;i<64;i++){g0[i]=g1[i]=.01f*(i-32);u0[i]=u1[i]=.02f*(i-30);}
   pair_panel<4>(gate.q.get()+(size_t)g*K,up.q.get()+(size_t)g*K,a.data()+t,KB,AT,g0,u0,add);
   pair4_asm(gate.q.get()+(size_t)g*K,up.q.get()+(size_t)g*K,a.data()+t,KB,AT,g1,u1,add);
   eq(g0,g1,64);eq(u0,u1,64);checks++;
  }
  printf("pair4 primitive cases=%d exact=1\n",checks);checks=0;
  for(int g=0;g<32;g+=3)for(int t=0;t<tiles;t+=7)for(int KB:{1,2,4,8})for(int add:{0,1}){
   alignas(64)float y0[128],y1[128];for(int i=0;i<128;i++)y0[i]=y1[i]=.02f*(i-64);
   ker_block<8,true>(&down.turn[(size_t)g*DK*8],&p[t],KB,tiles,y0,add);
   turn8_asm(&down.turn[(size_t)g*DK*8],&p[t],KB,tiles,y1,add);
   eq(y0,y1,128);checks++;
  }
  printf("turn8 primitive cases=%d exact=1\n",checks);return 0;
 }
 puts("variant,repeat,baseline_s,candidate_s,baseline_cpu_s,candidate_cpu_s,bit_exact");
 auto test=[&](string label,const V&ref,const std::function<V()>&base,const std::function<V()>&opt){
    eq(ref,opt());for(int r=0;r<8;r++){
      double wall[2],cp[2];for(int k=0;k<2;k++){int m=(r+k)%2;double st=now(),c=cpu();auto y=m?opt():base();cp[m]=cpu()-c;wall[m]=now()-st;eq(ref,y);}
      printf("%s,%d,%.9f,%.9f,%.9f,%.9f,1\n",label.c_str(),r,wall[0],wall[1],cp[0],cp[1]);
    }
 };
 if(mode=="pair"){
    auto base=[&](){return pair_project(gate,up,a,T);};auto ref=base();
    for(int TB:{96,192})for(int KB:{1,2,4,8})
        test("asm_pair4_T"+std::to_string(TB)+"_K"+std::to_string(KB),ref,base,[&](){return asm_pair_project(gate,up,a,T,TB,KB);});
 }else if(mode=="turn"){
    Mat orig(wd);auto base=[&](){return project(orig,x,T,nullptr,&p);};auto ref=base();
    for(int TB:{96,192})for(int KB:{1,2,4,8})for(int GS:{2,4}){
        test("asm_turn8_T"+std::to_string(TB)+"_K"+std::to_string(KB)+"_G"+std::to_string(GS),ref,base,
             [&](){return asm_turn_project(down,p,T,TB,KB,GS);});
    }
 }else throw std::runtime_error("mode");
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
