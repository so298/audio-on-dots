#include <cassert>
#define main decoder_program_main
#include "native.cpp"
#undef main
#include "wino_f4.hpp"
#include <random>
int main(int argc,char**argv){
   if(argc!=7)return 2;
   int t=atoi(argv[1]),f=atoi(argv[2]),ic=atoi(argv[3]),nc=atoi(argv[4]),phase=atoi(argv[5]),reps=atoi(argv[6]);
   int kf=phase?4:3,kt=3;std::mt19937 gen(993);std::uniform_real_distribution<float>d(-.05,.05);
   Tensor x(t,f,ic);for(auto&v:x.x)v=d(gen);
   V w((size_t)nc*kf*kt*ic),bias(nc);for(auto&v:w)v=d(gen);for(auto&v:bias)v=d(gen);
   W weights{w.data(),{ic,kf,kt,nc}};
   engine e{engine::kind::cpu,0};stream s{e};
   double start=now();Conv naive(e,s,weights,phase?nullptr:bias.data(),nullptr,t,f,phase,"unit");
   printf("direct setup=%.6f impl=%s\n",now()-start,naive.pd.impl_info_str());
   Tensor r;
   for(int i=0;i<reps;i++){start=now();r=naive.run(x);printf("direct rep=%d sec=%.6f\n",i,now()-start);}
   start=now();WinoF4 wn(weights,phase);printf("wino transform_weights=%.6f\n",now()-start);
   Tensor y;
   for(int i=0;i<reps;i++){start=now();y=wn.run(x,phase?nullptr:bias.data());printf("wino rep=%d sec=%.6f\n",i,now()-start);}
   assert(y.t==r.t&&y.f==r.f&&y.c==r.c);
   double err=0,pow=0,maxerr=0;
   for(size_t i=0;i<r.x.size();i++){double p=r.x[i],q=y.x[i],v=p-q;err+=v*v;pow+=p*p;maxerr=max(maxerr,abs(v));}
   printf("compare n=%zu snr_db=%.6f maxabs=%.9g\n",r.x.size(),10*log10(pow/err),maxerr);
}
