#include "mat.hpp"
#include <random>
#include <iostream>
#include <chrono>
using namespace native_dit;
int main(int argc,char**argv){
 if(argc!=6){std::cerr<<"model index matrix T threads\n";return 1;}
 omp_set_num_threads(atoi(argv[5]));Bank b(argv[1],argv[2]);const W&w=b[argv[3]];int T=atoi(argv[4]);Mat mat(w);V x((size_t)T*mat.n);
 std::mt19937 rng(21);std::normal_distribution<float> rand;for(float&a:x)a=rand(rng);
 double t=omp_get_wtime();V y=project(mat,x,T);double cold=omp_get_wtime()-t;t=omp_get_wtime();y=project(mat,x,T);double warm=omp_get_wtime()-t;
 int n=mat.n,m=mat.m,K=n/256;V dw(n);double err=0,sig=0,max=0;
 for(int i=0;i<64;i++){
 int row=i*7919%m,token=i*7%T;auto* px=x.data()+(size_t)token*n;dequant_row(w,row,dw.data());double expected=0;
 if(mat.quant){
   std::vector<Q8Block>a(K);ace_native::quant8(px,a.data(),n);
   for(int k=0;k<n;k++)expected+=double(dw[k])*a[k/256].q[k%256]*a[k/256].d;
 }else if(mat.bfloat)for(int k=0;k<n;k++){uint16_t v=rn_bf(px[k]);expected+=double(dw[k])*ace_native::bf16(&v);}
 else for(int k=0;k<n;k++)expected+=double(dw[k])*px[k];
 double diff=expected-y[(size_t)token*m+row];err+=diff*diff;sig+=expected*expected;max=std::max(max,std::abs(diff));}
 std::cerr<<"mat "<<argv[3]<<" T="<<T<<" "<<n<<"x"<<m<<" type="<<w.typ<<" cold="<<cold<<" warm="<<warm<<" s SNR="<<10*log10(sig/err)<<" dB max="<<max<<"\n";
}
