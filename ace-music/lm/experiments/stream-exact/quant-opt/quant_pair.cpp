// Synthetic activation-only exact Q8 test and paired short microbench.
#include "native_lm.h"
#include <ctime>
#include <limits>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static bool equal(const Q8Block&a,const Q8Block&b){return memcmp(&a.d,&b.d,4)==0&&memcmp(a.q,b.q,256)==0&&memcmp(a.sums,b.sums,32)==0;}
static void flags(int mode){quant_vec_max=(mode&1)!=0;quant_sad_sum=(mode&2)!=0;}
int main(){
 std::mt19937 rng(84);const int n=6144,N=4096;std::vector<float>x((size_t)N*n);
 std::uniform_real_distribution<float> d(-1.f,1.f);
 for(auto&v:x)v=d(rng);
 // Explicit signed ties, subnormal, zeros, infinities and NaNs. Do not
 // rely only on random finite vectors for matching rounding behavior.
 for(int i=0;i<6;i++){
    float*p=x.data()+i*n;
    for(int j=0;j<256;j++)p[j]=0;
    if(i==1){p[10]=-1.f;p[17]=1.f;}
    if(i==2){p[10]=1.f;p[17]=-1.f;}
    if(i==3){p[8]=std::numeric_limits<float>::denorm_min();p[199]=-std::numeric_limits<float>::denorm_min();}
    if(i==4){p[0]=std::numeric_limits<float>::infinity();p[1]=-std::numeric_limits<float>::infinity();}
    if(i==5){p[0]=std::numeric_limits<float>::quiet_NaN();p[99]=-1.f;p[200]=1.f;}
 }
 std::vector<Q8Block>a(n/256),b(n/256);size_t checked=0;
 for(int i=0;i<N;i++){flags(0);quant8(x.data()+(size_t)i*n,a.data(),n);
    for(int mode=1;mode<4;mode++){flags(mode);quant8(x.data()+(size_t)i*n,b.data(),n);for(int j=0;j<n/256;j++){checked++;if(!equal(a[j],b[j])){printf("ERROR parity sample=%d block=%d mode=%d\n",i,j,mode);return 3;}}}
 }
 printf("quant_exact_blocks=%zu vector_max_sad_exact=1 n=%d batch=%d\n",checked,n,N);fflush(stdout);
 std::vector<Q8Block>out((size_t)N*n/256);
 for(int r=0;r<4;r++)for(int j=0;j<4;j++){
   int mode=(r%2)?3-j:j;flags(mode);double t=clock_s(),c=cpu_s();
#pragma omp parallel for schedule(static)
   for(int i=0;i<N;i++)quant8(x.data()+(size_t)i*n,out.data()+(size_t)i*n/256,n);
   double wall=clock_s()-t,cpu=cpu_s()-c;
   printf("quant_run mode=%d trial=%d wall_s=%.9f cpu_s=%.9f elements_per_s=%.3f checksum=%d\n",mode,r,wall,cpu,(double)N*n/wall,(int)out[(size_t)N*n/256-1].q[0]);fflush(stdout);
 }
}
