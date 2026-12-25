// Existing teacher-forced diagnostic; batch verification includes all logits,
// optional actual rollback snapshots, and hidden-state tap capture.
#include "native_lm.h"
#include <sys/resource.h>
#include <ctime>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){try{
 if(argc!=10){fprintf(stderr,"target-verify MODEL INDEX IDS PREFILL ROW0 ROWS STEPS WIDTH OUT.f32\nACE Music https://acemusic.ai\n");return 2;}
 Bank b(argv[1],argv[2]);NativeLM lm(b);int P=atoi(argv[4]),row0=atoi(argv[5]),rows=atoi(argv[6]),n=atoi(argv[7]),width=atoi(argv[8]);
 if(P<1||n<1||width<1||width>9)throw std::runtime_error("bad length");
 std::ifstream f(argv[3],std::ios::binary|std::ios::ate);size_t len=f.tellg()/4;std::vector<int32_t>ids(len);f.seekg(0);f.read((char*)ids.data(),len*4);if(!f||P+n>(int)len)throw std::runtime_error("ids");
 Cache cache(lm.layout.size());std::vector<Cache*>cc{&cache};Mat taps;VerifySnapshots snap;
 bool with_taps=getenv("VERIFY_TAPS"),with_snap=getenv("VERIFY_SNAP");
 double t=clock_s(),pc=cpu_s();auto a=lm.forward(ids.data(),P,cc,row0,rows,false,with_taps?&taps:nullptr);double prefill=clock_s()-t,prefill_cpu=cpu_s()-pc;auto pre=lm.stats;
 std::ofstream out(argv[9],std::ios::binary);out.write((char*)a.v.data(),a.v.size()*4);
 double start=clock_s(),cpu_start=cpu_s(),sum=0,sum_cpu=0;int rounds=0;
 std::string timing_path=argv[9];
 if(timing_path.size()>=4&&timing_path.substr(timing_path.size()-4)==".f32")timing_path.resize(timing_path.size()-4);
 std::ofstream timing(timing_path+".steps.csv");timing<<"offset,width,forward_seconds,forward_cpu_seconds\n";
 for(int i=0;i<n;){int T=std::min(width,n-i);double t0=clock_s(),c0=cpu_s();
    auto y=lm.forward(ids.data()+P+i,T,cc,row0,rows,true,with_taps?&taps:nullptr,with_snap?&snap:nullptr);
    double sec=clock_s()-t0,cs=cpu_s()-c0;sum+=sec;sum_cpu+=cs;out.write((char*)y.v.data(),y.v.size()*4);timing<<i<<","<<T<<","<<sec<<","<<cs<<"\n";
    i+=T;rounds++;
 }
 double wall=clock_s()-start,decode_cpu=cpu_s()-cpu_start;struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 fprintf(stderr,"teacher_forced_upper_bound=1 threads=%d prefill=%d %.6fs steps=%d width=%d rounds=%d decode=%.6fs forward_only=%.6fs throughput=%.3f tok/s taps=%d snapshots=%d peak_rss_kib=%ld prefill_cpu_s=%.6f decode_cpu_s=%.6f forward_cpu_s=%.6f pack_s=%.6f decode_matvec_s=%.6f decode_attn_s=%.6f decode_gdn_s=%.6f decode_head_s=%.6f\n",omp_get_max_threads(),P,prefill,n,width,rounds,wall,sum,n/wall,with_taps,with_snap,ru.ru_maxrss,prefill_cpu,decode_cpu,sum_cpu,pre.pack,lm.stats.matvec-pre.matvec,lm.stats.attn-pre.attn,lm.stats.gdn-pre.gdn,lm.stats.head-pre.head);
 return out?0:1;
}catch(const std::exception&e){fprintf(stderr,"error %s\n",e.what());return 1;}}
