#define DIT_NO_MAIN
#include "../native.cpp"
#include <random>
int main(int argc,char**argv){
 int T=argc>1?atoi(argv[1]):930,nth=argc>2?atoi(argv[2]):8;omp_set_num_threads(nth);
 V qkv((size_t)T*6144),a((size_t)T*16),b(a.size()),y((size_t)T*2048),z(y.size());
 std::mt19937 rng(35);std::uniform_real_distribution<float> r(-0.1f,0.1f),u(.5f,.99f);
 for(float&v:qkv)v=r(rng);for(float&v:a)v=u(rng);for(float&v:b)v=u(rng);
 for(int trial=0;trial<5;trial++){
    double st=omp_get_wtime();
#pragma omp parallel for schedule(static)
    for(int g=0;g<32;g++)scan_head_rows<64>(qkv,a,b,y,T,g/2,(g%2)*64);
    double old=omp_get_wtime()-st;st=omp_get_wtime();
#pragma omp parallel for schedule(static)
    for(int g=0;g<128;g++)scan_values(qkv,a,b,z,T,g/8,(g%8)*16);
    double now=omp_get_wtime()-st;size_t diff=0;float mx=0;
    for(size_t i=0;i<y.size();i++){diff+=y[i]!=z[i];mx=std::max(mx,std::abs(y[i]-z[i]));}
    std::cout<<"T "<<T<<" threads "<<nth<<" ref "<<old<<" native "<<now<<" speedup "<<old/now<<" diff "<<diff<<" max "<<mx<<std::endl;
 }
}
