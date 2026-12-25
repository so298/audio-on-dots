#include "../mat.hpp"
#include <random>
#include <iostream>
using namespace native_dit;
int main(int argc,char**argv){
 if(argc!=6)return 1;
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]);Mat m(w);
 V x((size_t)T*m.n);std::mt19937 rng(31);std::normal_distribution<float>r;for(float&f:x)f=r(rng);
 auto aq=quant_rows(x,m.n,T);auto a=pack_act(aq,m.n/256,T);setenv("DIT_TURN","0",1);
 V ref=project(m,x,T,&aq);
 for(int turn:{0,1})for(int mt: (turn?std::vector<int>{8,12,16}:std::vector<int>{4,8,12}))for(int gs:{1,2,4})for(int tb:{48,96,192}){
    setenv("DIT_TURN",std::to_string(turn).c_str(),1);
    setenv("DIT_MTILE",std::to_string(mt).c_str(),1);setenv("DIT_TURN_M",std::to_string(mt).c_str(),1);
    setenv("DIT_GROUPS",std::to_string(gs).c_str(),1);setenv("DIT_OC_GROUPS",std::to_string(gs).c_str(),1);
    setenv("DIT_TBLOCK",std::to_string(tb).c_str(),1);setenv("DIT_TURN_TBLOCK",std::to_string(tb).c_str(),1);
    auto y=project(m,x,T,&aq,&a);size_t diff=0;for(size_t j=0;j<y.size();j++)diff+=y[j]!=ref[j];
    std::vector<double> ts;for(int k=0;k<3;k++){double st=omp_get_wtime();y=project(m,x,T,&aq,&a);ts.push_back(omp_get_wtime()-st);}
    std::sort(ts.begin(),ts.end());
    std::cout<<"turn "<<turn<<" m "<<mt<<" G "<<gs<<" T "<<tb<<" sec "<<ts[1]<<" diff "<<diff<<std::endl;
 }
}
