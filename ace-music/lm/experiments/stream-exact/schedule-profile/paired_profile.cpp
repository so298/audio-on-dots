// Actual target forward A/B on two independent KV/GDN caches, ONE packed
// model instance. Change only the projection OpenMP schedule before each
// step. Existing fixture; no output/token persistence.
#include "native_lm.h"
#include <ctime>
#include <sys/resource.h>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct Sched { omp_sched_t kind;int chunk;bool runtime; };
static Sched sched(std::string s){
 if(s=="direct")return {omp_sched_static,0,false};
 if(s=="static")return {omp_sched_static,0,true};
 for(auto q:{std::pair<const char*,omp_sched_t>{"static:",omp_sched_static},{"dynamic:",omp_sched_dynamic},{"guided:",omp_sched_guided}}){
   size_t l=strlen(q.first);if(s.rfind(q.first,0)==0){int c=atoi(s.c_str()+l);if(c>=1&&c<=1024)return{q.second,c,true};}
 }
 throw std::runtime_error("schedule must direct/static or static:/dynamic:/guided: positive chunk");
}
static void apply(Sched s){runtime_projection_schedule=s.runtime;omp_set_schedule(s.kind,s.chunk);}
static size_t packed_bytes(const NativeLM&lm){
 size_t n=0;for(auto&it:lm.packed){auto&p=*it.second;n+=p.stream?p.stream->bytes():p.p5.size()*sizeof(Block5x16)+p.p6.size()*sizeof(Block6x16);}return n;
}
int main(int argc,char**argv){try{
 if(argc!=8){fprintf(stderr,"paired-replay MODEL INDEX EXISTING_IDS STEPS BASE_SCHEDULE CAND_SCHEDULE ORDER(0/1)\nACE Music https://acemusic.ai\n");return 2;}
 Sched f0=sched(argv[5]),f1=sched(argv[6]);int N=atoi(argv[4]),order=atoi(argv[7]);
 if(N<1||N>749||order<0||order>1)throw std::runtime_error("paired length/order");
 setenv("LM_STREAM","1",1);
 Bank bank(argv[1],argv[2]);NativeLM a(bank);
 Cache ca(a.layout.size()),cb(a.layout.size());
 std::ifstream file(argv[3],std::ios::binary);std::vector<int32_t>ids(234+N);file.read((char*)ids.data(),ids.size()*4);if(!file)throw std::runtime_error("fixture");
 const int P=234,row0=248044,rows=32801;
 auto pre=[&](int which){
    auto&lm=a;auto&c=which?cb:ca;apply(which?f1:f0);
    double t=clock_s(),cc=cpu_s();auto y=lm.forward(ids.data(),P,{&c},row0,rows);
    printf("prefill mode=%c wall_s=%.9f cpu_s=%.9f pack_s=%.9f packed_bytes=%zu\n",which?'B':'A',clock_s()-t,cpu_s()-cc,lm.stats.pack,packed_bytes(lm));fflush(stdout);
    return y;
 };
 Mat x0,x1;
 if(order==0){x0=pre(0);x1=pre(1);}else{x1=pre(1);x0=pre(0);}
 if(memcmp(x0.v.data(),x1.v.data(),x0.v.size()*4))throw std::runtime_error("prefill parity");
 printf("prefill_exact=1 rows=%d same_packed_model=1 A_schedule=%s B_schedule=%s\n",rows,argv[5],argv[6]);
 size_t packs0=a.packed.size();
 projection_wait_profile=true;
 puts("offset,first_mode,a_wall_s,b_wall_s,a_cpu_s,b_cpu_s,max_abs,byte_mismatches,a_regions,b_regions,a_tasks,b_tasks,a_region_wall,b_region_wall,a_work_cpu,b_work_cpu,a_idle_est,b_idle_est,a_finish_spread,b_finish_spread,a_task_span,b_task_span");
 double wa=0,wb=0,pa=0,pb=0;size_t checked=0;
 for(int j=0;j<N;j++){
    bool bf=((j%4==1)||(j%4==2))^(order!=0);
    Mat y0,y1;double ta=0,tb=0,aaa=0,bbb=0;ProjectionWaitStat a_wait,b_wait;
    auto step=[&](bool which){
        auto&lm=a;auto&c=which?cb:ca;apply(which?f1:f0);
        wait_stat=ProjectionWaitStat{};double t=clock_s(),cc=cpu_s();auto z=lm.forward(&ids[P+j],1,{&c},row0,rows);
        double wall=clock_s()-t,cpu=cpu_s()-cc;
        if(which){tb=wall;bbb=cpu;b_wait=wait_stat;y1=std::move(z);}else{ta=wall;aaa=cpu;a_wait=wait_stat;y0=std::move(z);}
    };
    if(bf){step(1);step(0);}else{step(0);step(1);}
    size_t n=y0.v.size(),diff=0;float mx=0;
    for(size_t i=0;i<n;i++){diff+=memcmp(y0.v.data()+i,y1.v.data()+i,4)!=0;mx=std::max(mx,std::abs(y0.v[i]-y1.v[i]));}
    if(a_wait.regions!=b_wait.regions||a_wait.tasks!=b_wait.tasks)throw std::runtime_error("profile parity tasks");
    printf("%d,%c,%.9f,%.9f,%.9f,%.9f,%.9g,%zu,%zu,%zu,%zu,%zu,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",j,bf?'B':'A',ta,tb,aaa,bbb,mx,diff,
       a_wait.regions,b_wait.regions,a_wait.tasks,b_wait.tasks,a_wait.region_wall,b_wait.region_wall,a_wait.work_cpu,b_wait.work_cpu,a_wait.idle_est,b_wait.idle_est,a_wait.finish_spread,b_wait.finish_spread,a_wait.worker_task_span,b_wait.worker_task_span);fflush(stdout);
    if(diff)return 3;checked+=n;wa+=ta;wb+=tb;pa+=aaa;pb+=bbb;
 }
 if(a.packed.size()!=packs0||ca.pos!=P+N||cb.pos!=P+N)throw std::runtime_error("paired cache/packing boundary");
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 printf("paired_tokens=%d checked_logits=%zu byte_mismatches=0 a_forward_s=%.9f b_forward_s=%.9f a_forward_cpu_s=%.9f b_forward_cpu_s=%.9f a_tok_s=%.6f b_tok_s=%.6f wall_speedup=%.6f cpu_speedup=%.6f peak_rss_kib=%ld\n",N,checked,wa,wb,pa,pb,N/wa,N/wb,wa/wb,pa/pb,ru.ru_maxrss);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
