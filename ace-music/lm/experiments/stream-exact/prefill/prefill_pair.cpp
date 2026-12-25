// Same packed native V1 weights, fresh cache each call; compare warm
// prefill tile4 vs tile8 without repacking or altering model arithmetic.
#include "native_lm.h"
#include <ctime>
#include <sys/resource.h>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){try{
 if(argc!=4){fprintf(stderr,"prefill-pair MODEL INDEX EXISTING_IDS\nACE Music https://acemusic.ai\n");return 2;}
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);
 std::ifstream f(argv[3],std::ios::binary);std::vector<int32_t>ids(234);f.read((char*)ids.data(),ids.size()*4);if(!f)throw std::runtime_error("fixture prefix");
 const int P=234,row0=248044,rows=32801;
 auto set=[&](bool wide){for(auto&kv:lm.packed)if(kv.second->stream)kv.second->stream->wide_hint=wide;};
 auto once=[&](bool wide,bool taps,Mat*outtap,int trial){
    set(wide);Cache c(lm.layout.size());
    double t=clock_s(),ct=cpu_s();auto pre=lm.stats;auto y=lm.forward(ids.data(),P,{&c},row0,rows,false,taps?outtap:nullptr);
    double wall=clock_s()-t,cpu=cpu_s()-ct;
    printf("prefill trial=%d mode=%s taps=%d wall_s=%.9f cpu_s=%.9f pack_s=%.9f matvec_s=%.9f checksum=%.9g\n",trial,wide?"tile8":"tile4",(int)taps,wall,cpu,lm.stats.pack-pre.pack,lm.stats.matvec-pre.matvec,(double)y.v.front()+y.v.back());fflush(stdout);
    return y;
 };
 Mat a,b;
 auto y0=once(false,true,&a,-2);auto y1=once(true,true,&b,-1);
 size_t diff=0;float mx=0;
 for(size_t i=0;i<y0.v.size();i++){diff+=memcmp(y0.v.data()+i,y1.v.data()+i,4)!=0;mx=std::max(mx,std::abs(y0.v[i]-y1.v[i]));}
 for(size_t i=0;i<a.v.size();i++){diff+=memcmp(a.v.data()+i,b.v.data()+i,4)!=0;mx=std::max(mx,std::abs(a.v[i]-b.v[i]));}
 printf("prefill_parity checked=%zu byte_mismatches=%zu max_abs=%.9g\n",a.v.size()+y0.v.size(),diff,mx);fflush(stdout);if(diff)return 3;
 a=Mat();b=Mat();y0=Mat();y1=Mat();
 once(false,false,nullptr,0);once(true,false,nullptr,1);once(true,false,nullptr,2);once(false,false,nullptr,3);
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);printf("peak_rss_kib=%ld\n",ru.ru_maxrss);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
