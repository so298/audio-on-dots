#include "allocator-old.h"
#include "allocator-opt.h"
#include <chrono>
#include <array>
#include <cmath>
#include <string>
#include <ctime>
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+1e-9*t.tv_nsec;}
template<class Vec> static double test(size_t n,int N){
 double total=0;
 for(int i=0;i<N;i++){
   Vec v(n); // Never read in write-first mode before filling.
   auto*p=v.data();asm volatile(""::"r"(p):"memory");
   std::fill(v.begin(),v.end(),float(i));
   asm volatile(""::"r"(p):"memory");
   total+=v[i%n];
 }
 return total;
}
int main(){
 constexpr size_t N=2*1024*1024;constexpr int iterations=32;
 using Old=std::vector<float,ace_native::FloatWriteFirst<float>>;
 using Opt=std::vector<float,ace_opt::FloatWriteFirst<float>>;
 printf("repeat,mode,wall_s,cpu_s,checksum\n");
 for(int r=0;r<8;r++)for(int j=0;j<3;j++){
   int f=(r+j)%3;double w=now(),c=cpu();double z=f==0?test<std::vector<float>>(N,iterations):f==1?test<Old>(N,iterations):test<Opt>(N,iterations);
   printf("%d,%d,%.9f,%.9f,%.0f\n",r,f,now()-w,cpu()-c,z);fflush(stdout);
   if(z!=iterations*(iterations-1)/2.)return 1;
 }
 return 0;
}
