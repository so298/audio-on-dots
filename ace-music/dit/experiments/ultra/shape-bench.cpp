#include "mat.hpp"
#include <random>
#include <iostream>
#include <chrono>
#include <iomanip>
using namespace native_dit;
int main(int argc,char**argv){
 if(argc!=7){std::cerr<<"model index matrix T threads repeats\n";return 1;}
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]),R=atoi(argv[6]);Mat mat(w);V x((size_t)T*mat.n);std::mt19937 rng(21);std::normal_distribution<float>rnd;for(float&v:x)v=rnd(rng);
 auto a=quant_rows(x,mat.n,T);mat.prepare();std::vector<double>ts;V y=project(mat,x,T,&a);
 for(int i=0;i<R;i++){double t=omp_get_wtime();y=project(mat,x,T,&a);ts.push_back(omp_get_wtime()-t);}
 std::sort(ts.begin(),ts.end());std::cout<<"matrix "<<argv[3]<<" T "<<T<<" type "<<w.typ<<" packed_KPanel_bytes "<<sizeof(KPanel)<<" times ";
 for(auto t:ts)std::cout<<std::fixed<<std::setprecision(6)<<t<<',';std::cout<<" median "<<ts[R/2]<<" gflops "<<2.*T*mat.n*mat.m*1e-9/ts[R/2]<<std::endl;
}
