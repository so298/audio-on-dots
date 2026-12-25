// Synthetic attention-only exact comparison, no model or music inputs.
#include "native_lm.h"
#include <ctime>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(){
 constexpr int H=8,D=256,NKV=2;std::mt19937 rng(910);std::uniform_real_distribution<float>rand(-1,1);
 std::vector<float>q(H*D);for(auto&v:q)v=half_round(rand(rng));
 for(int N:{256,1024,4096,16384}){
   const size_t n=(size_t)N*NKV*D;F32 k(n),v(n);std::vector<uint16_t>hk(n),hv(n);
   for(size_t i=0;i<n;i++){hk[i]=_cvtss_sh(rand(rng),0);hv[i]=_cvtss_sh(rand(rng),0);k[i]=_cvtsh_ss(hk[i]);v[i]=_cvtsh_ss(hv[i]);}
   auto eval=[&](bool half,F32&out){
#pragma omp parallel for schedule(static)
      for(int h=0;h<H;h++){
        int kv=h/(H/NKV);F32 a(N);float mx=-INFINITY,*y=out.data()+h*D;float sc=1.f/sqrtf((float)D);
        std::fill(y,y+D,0.f);for(int j=0;j<N;j++){size_t off=((size_t)j*NKV+kv)*D;
          a[j]=(half?dot_cache_half(q.data()+h*D,hk.data()+off,D):dot_f(q.data()+h*D,k.data()+off,D))*sc;mx=std::max(mx,a[j]);}
        double denom=0;for(auto&w:a){w=expf(w-mx);denom+=w;}
        for(int j=0;j<N;j++){float w=half_round(a[j]/(float)denom);size_t off=((size_t)j*NKV+kv)*D;
           if(half)value_cache_half(y,hv.data()+off,D,w);
           else{const float*p=v.data()+off;
#pragma omp simd
              for(int i=0;i<D;i++)y[i]+=w*p[i];
           }
        }
      }
   };
   F32 a(H*D),b(H*D);eval(false,a);eval(true,b);
   if(memcmp(a.data(),b.data(),a.size()*4)){printf("ERROR attention parity N=%d\n",N);return 3;}
   printf("kv_attention_exact context=%d outputs=%zu kv_f32_bytes=%zu kv_f16_bytes=%zu\n",N,a.size(),n*8,n*4);fflush(stdout);
   int reps=std::max(16,262144/N);
   for(int r=0;r<8;r++){
      bool half=r%4==1||r%4==2;double t=clock_s(),c=cpu_s();for(int z=0;z<reps;z++)eval(half,b);double w=clock_s()-t,cpu=cpu_s()-c;
      printf("kv_attention_run context=%d mode=%s trial=%d reps=%d wall_s=%.9f cpu_s=%.9f per_call_wall_s=%.9f per_call_cpu_s=%.9f\n",N,half?"f16":"f32",r,reps,w,cpu,w/reps,cpu/reps);fflush(stdout);
   }
 }
}
