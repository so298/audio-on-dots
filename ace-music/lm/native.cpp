#include "native_lm.h"
#include <sys/resource.h>
using namespace ace_native;
int main(int argc,char**argv){try{
 if(argc!=9)throw std::runtime_error("native MODEL.gguf MODEL.idx IDS.i32 PREFILL ROW0 ROWS STEPS LOGITS.f32");
 auto begin=clock_s();Bank bank(argv[1],argv[2]);NativeLM lm(bank);std::ifstream f(argv[3],std::ios::binary|std::ios::ate);size_t n=f.tellg()/4;std::vector<int32_t>ids(n);f.seekg(0);f.read((char*)ids.data(),n*4);if(!f)throw std::runtime_error("ids read");
 int T=atoi(argv[4]),row0=atoi(argv[5]),rows=atoi(argv[6]),steps=atoi(argv[7]);if(T<1||steps<0||T+steps>(int)n)throw std::runtime_error("input count");
 std::ofstream out(argv[8],std::ios::binary);Cache cache(lm.layout.size());std::vector<Cache*>cc{&cache};
 double s=clock_s();Mat a=lm.forward(ids.data(),T,cc,row0,rows);out.write((char*)a.v.data(),a.v.size()*4);double pre=clock_s()-s;
 double deco=clock_s();
 for(int i=0;i<steps;i++){Mat a=lm.forward(ids.data()+T+i,1,cc,row0,rows);out.write((char*)a.v.data(),a.v.size()*4);}
 double decode=clock_s()-deco;struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 fprintf(stderr,"threads=%d prefill=%d %.6fs decode_steps=%d %.6fs (%.3f tok/s) packed=%d grouped=%d pack=%.6fs matvec=%.6fs head=%.6fs gdn=%.6fs attention=%.6fs total=%.6fs peak_rss_kib=%ld\n",omp_get_max_threads(),T,pre,steps,decode,steps/decode,lm.use_packed,lm.grouped,lm.stats.pack,lm.stats.matvec,lm.stats.head,lm.stats.gdn,lm.stats.attn,clock_s()-begin,ru.ru_maxrss);
 return out?0:1;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
