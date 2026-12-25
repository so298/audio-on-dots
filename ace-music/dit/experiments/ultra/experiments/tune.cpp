#ifndef DIT_MAT_HEADER
#define DIT_MAT_HEADER "../mat.hpp"
#endif
#include DIT_MAT_HEADER
#include <random>
#include <iostream>
#include <chrono>
#include <iomanip>
using namespace native_dit;
int main(int argc,char**argv){
 if(argc!=7){std::cerr<<"model index matrix T threads repeats\n";return 1;}
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]),R=atoi(argv[6]);Mat mat(w);V x((size_t)T*mat.n);
 std::mt19937 rng(21);std::normal_distribution<float> rnd;for(float&v:x)v=rnd(rng);
 auto a=quant_rows(x,mat.n,T);mat.prepare();V ref;
 std::cout<<"matrix "<<argv[3]<<" T="<<T<<" "<<mat.n<<"x"<<mat.m<<" type="<<w.typ<<" packed_KPanel_bytes="<<sizeof(KPanel)<<"\n";
 for(int m:{8,12,16})for(int kb:{1,2,4})for(int tb:{48,96,192}){
  setenv("DIT_MTILE",std::to_string(m).c_str(),1);setenv("DIT_KBLOCK",std::to_string(kb).c_str(),1);setenv("DIT_TBLOCK",std::to_string(tb).c_str(),1);
  V y=project(mat,x,T,&a);if(ref.empty())ref=y;
  size_t diff=0;for(size_t i=0;i<ref.size();i++)diff+=(y[i]!=ref[i]);
  std::vector<double> ts;
  for(int i=0;i<R;i++){double t=omp_get_wtime();y=project(mat,x,T,&a);ts.push_back(omp_get_wtime()-t);}
  std::sort(ts.begin(),ts.end());
  std::cout<<"M "<<m<<" K "<<kb<<" T "<<tb<<" sec "<<std::fixed<<std::setprecision(6)<<ts[R/2]<<" gflops "<<2.*T*mat.n*mat.m*1e-9/ts[R/2]<<" diff "<<diff<<std::endl;
 }
}
