#define DIT_NO_MAIN
#include "native.cpp"
#include <random>
#include <ctime>
static double bench_cpu(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return double(t.tv_sec)+double(t.tv_nsec)*1e-9;}
int main(int argc,char**argv){
 if(argc!=5){fprintf(stderr,"q5ffn-bench MODEL IDX threads T\n");return 2;}
 try{
 omp_set_num_threads(atoi(argv[3]));int T=atoi(argv[4]);Model m(argv[1],argv[2]);
 std::mt19937 gen(71234);V h((size_t)T*2048);
 for(auto&x:h)x=float(int(gen()%65535)-32767)/32767.f;
 Q8Rows q=quant_rows(h,2048,T);
 printf("layer,type,T,repeat,baseline_s,candidate_s,baseline_cpu_s,candidate_cpu_s,bit_exact\n");
 for(int L:{10,0}){
   string p="model.transformer.layers."+std::to_string(L)+".mlp.";
   Mat gate(m.w(p+"gate_proj.weight")),up(m.w(p+"up_proj.weight")),down(m.w(p+"down_proj.weight"));
   auto run=[&](bool fuse){
     if(fuse)return fused_ffn_project(gate,up,down,q,T);
     V g=pair_project(gate,up,q,T);return project(down,g,T);
   };
   V orig=run(false),cand=run(true);
   if(orig.size()!=cand.size()||memcmp(orig.data(),cand.data(),orig.size()*4))throw std::runtime_error("warmup not exact");
   for(int r=0;r<7;r++){
     double wall[2],cpu[2];
     for(int i=0;i<2;i++){
       int v=(i+r)%2;double a=now(),c=bench_cpu();V y=run(v);
       wall[v]=now()-a;cpu[v]=bench_cpu()-c;
       if(memcmp(orig.data(),y.data(),orig.size()*4))throw std::runtime_error("not exact");
     }
     printf("%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,1\n",L,down.w.typ,T,r,wall[0],wall[1],cpu[0],cpu[1]);fflush(stdout);
   }
 }
 return 0;
 }catch(std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
}
