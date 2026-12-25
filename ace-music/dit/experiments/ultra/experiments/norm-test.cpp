#include <bits/stdc++.h>
#include <immintrin.h>
#include "../exact-norm.hpp"
#include <omp.h>
int main(){
 std::mt19937 rng(74);std::uniform_real_distribution<float> f(-1,1);std::uniform_int_distribution<int> e(-40,40);
 for(int n:{128,256,1024,2048}){
  std::vector<float>x((size_t)n*32768);
  for(float&v:x)v=std::ldexp(f(rng),e(rng));
  std::vector<float>a(32768),b(a.size());
  double t=omp_get_wtime();for(int i=0;i<32768;i++)a[i]=ordered_square_sum(x.data()+(size_t)i*n,n,n);
  double ta=omp_get_wtime()-t;t=omp_get_wtime();for(int i=0;i<32768;i++)b[i]=checked_square_sum(x.data()+(size_t)i*n,n,n);double tb=omp_get_wtime()-t;
  size_t diff=0;for(int i=0;i<32768;i++)diff+=memcmp(&a[i],&b[i],4)!=0;
  std::cout<<"N "<<n<<" cases "<<a.size()<<" mismatches "<<diff<<" scalar_s "<<ta<<" SIMD_s "<<tb<<" speedup "<<ta/tb<<std::endl;
 }
}
