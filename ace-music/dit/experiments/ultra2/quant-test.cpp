#include "quant.h"
#include <random>
#include <cstdio>
#include <chrono>
#include <omp.h>
using namespace ace_native;
int main(){
 constexpr int B=65536;
 std::vector<float>x((size_t)B*256);std::mt19937 r(123);std::uniform_real_distribution<float>u(-1,1);
 for(int b=0;b<B;b++){
  float s=std::ldexp(1.f,b%40-20);
  for(int j=0;j<256;j++)x[(size_t)b*256+j]=u(r)*s;
  if(b%17==0){x[(size_t)b*256+3]=s;x[(size_t)b*256+188]=-s;}
  if(b%113==0)memset(x.data()+(size_t)b*256,0,256*4);
 }
 std::vector<Q8Block>a(B),b(B);
 auto now=[](){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();};
 for(int rep=0;rep<8;rep++)for(int m=0;m<2;m++){
  int opt=(rep+m)%2;double st=now();
#pragma omp parallel for schedule(static)
  for(int i=0;i<B;i++)if(opt)quant8_fast(x.data()+(size_t)i*256,b.data()+i,256);else quant8_ref(x.data()+(size_t)i*256,a.data()+i,256);
  printf("quant,%d,%s,%.9f\n",rep,opt?"fast":"ref",now()-st);
 }
 int errors=0;
 for(int i=0;i<B;i++){
  if(memcmp(&a[i].d,&b[i].d,4)||memcmp(a[i].q,b[i].q,256)||memcmp(a[i].sums,b[i].sums,32)||memcmp(a[i].sum32,b[i].sum32,16))errors++;
 }
 printf("quant_blocks=%d mismatches=%d\n",B,errors);return errors?1:0;
}
