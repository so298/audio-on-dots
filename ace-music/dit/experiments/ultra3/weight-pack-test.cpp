#include "mat.hpp"
#include <chrono>
using namespace native_dit;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
#include <iomanip>
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"usage: weight-pack-test GGUF INDEX\n");return 2;}
 omp_set_num_threads(8);Bank b(argv[1],argv[2]);
 puts("tensor,layout,repeat,baseline_s,candidate_s,bit_exact");
 for(auto name:{"model.transformer.layers.0.mlp.gate_proj.weight","model.transformer.layers.0.mlp.down_proj.weight","model.transformer.layers.3.self_attn.v_proj.weight","prompt_encoder.transformer.layers.0.mlp.gate_proj.weight"}){
   auto&w=b[name];int K=w.n/256,G=(w.rows+15)/16;
   auto check=[&](bool turn,int M){
      for(int r=0;r<6;r++){
         double sec[2];std::unique_ptr<Mat> a[2];
         for(int k=0;k<2;k++){
            int mode=(r+k)%2;
            if(mode)setenv("DIT_WEIGHT_PACK","1",1);else unsetenv("DIT_WEIGHT_PACK");
            a[mode]=std::make_unique<Mat>(w);double st=now();
            if(turn)a[mode]->prepare_turn(M);else a[mode]->prepare();sec[mode]=now()-st;
         }
         if(turn){
            for(size_t i=0;i<a[0]->turn.size();i++){
              auto&x=a[0]->turn[i];auto&y=a[1]->turn[i];
              if(memcmp(x.q,y.q,sizeof(x.q))||memcmp(x.sc,y.sc,sizeof(x.sc))||memcmp(x.mn,y.mn,sizeof(x.mn))||
                 memcmp(&x.off,&y.off,4)||memcmp(&x.d,&y.d,4)||memcmp(&x.dm,&y.dm,4))throw std::runtime_error("WB mismatch");
            }
         }else if(memcmp(a[0]->q.get(),a[1]->q.get(),(size_t)K*G*sizeof(KPanel)))throw std::runtime_error("KPanel mismatch");
         printf("%s,%s,%d,%.9f,%.9f,1\n",name,turn?"turn":"panel",r,sec[0],sec[1]);
      }
   };
   check(false,16);check(true,w.typ==14?16:12);
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
