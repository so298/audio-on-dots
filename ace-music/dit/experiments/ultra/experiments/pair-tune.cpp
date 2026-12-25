#include "../mat.hpp"
#include <random>
#include <iostream>
using namespace native_dit;
int main(int argc,char**argv){
 if(argc!=5)return 1;
 omp_set_num_threads(atoi(argv[4]));Bank b(argv[1],argv[2]);int T=atoi(argv[3]);Mat g(b["model.transformer.layers.0.mlp.gate_proj.weight"]),u(b["model.transformer.layers.0.mlp.up_proj.weight"]);
 V x((size_t)T*g.n);std::mt19937 rng(31);std::normal_distribution<float>r;for(float&f:x)f=r(rng);
 auto aq=quant_rows(x,g.n,T);auto a=pack_act(aq,g.n/256,T);
 setenv("DIT_TURN","0",1);
 auto ref=project(g,x,T,&aq,&a),v=project(u,x,T,&aq,&a);
 for(size_t i=0;i<ref.size();i+=16)_mm512_storeu_ps(ref.data()+i,_mm512_mul_ps(compatible_v_silu(_mm512_loadu_ps(ref.data()+i)),_mm512_loadu_ps(v.data()+i)));
 double base=1e9;for(int i=0;i<5;i++){double st=omp_get_wtime();auto a=project(g,x,T,&aq),b=project(u,x,T,&aq);base=std::min(base,omp_get_wtime()-st);}
 std::cout<<"reference two proj best "<<base<<std::endl;
 for(int mt:{4,6,8})for(int kb:{1,2,4})for(int tb:{48,96,192}){
    setenv("DIT_PAIR_M",std::to_string(mt).c_str(),1);setenv("DIT_PAIR_KBLOCK",std::to_string(kb).c_str(),1);setenv("DIT_PAIR_TBLOCK",std::to_string(tb).c_str(),1);
    auto y=pair_project(g,u,aq,T);size_t diff=0;for(size_t j=0;j<y.size();j++)diff+=y[j]!=ref[j];
    std::vector<double> ts;for(int k=0;k<3;k++){double st=omp_get_wtime();y=pair_project(g,u,aq,T);ts.push_back(omp_get_wtime()-st);}
    std::sort(ts.begin(),ts.end());
    std::cout<<"m "<<mt<<" K "<<kb<<" T "<<tb<<" sec "<<ts[1]<<" diff "<<diff<<std::endl;
 }
}
