// One packed target, two independent cache representations; no raw outputs saved.
#include "native_lm.h"
#include <ctime>
#include <sys/resource.h>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static size_t bytes(const Cache&c){size_t n=0;for(auto&s:c.slots)n+=4*(s.key.size()+s.value.size())+2*(s.hkey.size()+s.hvalue.size());return n;}
static size_t eq(const Mat&a,const Mat&b){
 if(a.v.size()!=b.v.size()||memcmp(a.v.data(),b.v.data(),a.v.size()*4))throw std::runtime_error("logits/taps byte parity");
 return a.v.size();
}
static size_t cache_eq(const Cache&a,const Cache&b){
 if(a.compact||!b.compact||a.pos!=b.pos||a.slots.size()!=b.slots.size())throw std::runtime_error("cache representation/pos");
 size_t tested=0;
 for(size_t i=0;i<a.slots.size();i++){
    auto&x=a.slots[i];auto&y=b.slots[i];
    if(x.delta.size()!=y.delta.size()||x.tail.size()!=y.tail.size()||
       (x.delta.size()&&memcmp(x.delta.data(),y.delta.data(),x.delta.size()*4))||
       (x.tail.size()&&memcmp(x.tail.data(),y.tail.data(),x.tail.size()*4)))throw std::runtime_error("recurrent cache parity");
    tested+=x.delta.size()+x.tail.size();
    if(x.key.size()!=y.hkey.size()||x.value.size()!=y.hvalue.size()||!x.hkey.empty()||!x.hvalue.empty()||!y.key.empty()||!y.value.empty())throw std::runtime_error("KV size");
    auto cmp=[&](const F32&v,const std::vector<uint16_t>&h){
      alignas(64) float f[16];size_t j=0;
      for(;j+15<v.size();j+=16){
         _mm512_store_ps(f,_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(h.data()+j))));
         if(memcmp(f,v.data()+j,64))throw std::runtime_error("KV half conversion parity");
      }
      for(;j<v.size();j++){float z=_cvtsh_ss(h[j]);if(memcmp(&z,v.data()+j,4))throw std::runtime_error("KV scalar parity");}
      tested+=v.size();
    };cmp(x.key,y.hkey);cmp(x.value,y.hvalue);
 }
 return tested;
}
int main(int argc,char**argv){try{
 if(argc!=8){fprintf(stderr,"paired-kv MODEL INDEX EXISTING_IDS PREFIX STEPS WIDTH ORDER\nACE Music https://acemusic.ai\n");return 2;}
 int P=atoi(argv[4]),N=atoi(argv[5]),W=atoi(argv[6]),order=atoi(argv[7]);
 if(P<1||N<1||W<1||W>5||(W>1&&N<=W)||order<0||order>1)throw std::runtime_error("range");
 std::ifstream file(argv[3],std::ios::binary);std::vector<int32_t>ids(P+N);file.read((char*)ids.data(),ids.size()*4);if(!file)throw std::runtime_error("fixture length");
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);Cache a(lm.layout.size(),false),b(lm.layout.size(),true);
 constexpr int row0=248044,rows=32801;
 auto pre=[&](bool which,Mat&taps){auto&c=which?b:a;double t=clock_s(),cc=cpu_s();auto y=lm.forward(ids.data(),P,{&c},row0,rows,false,&taps);
   printf("prefill mode=%c wall_s=%.9f cpu_s=%.9f kv_bytes=%zu\n",which?'B':'A',clock_s()-t,cpu_s()-cc,bytes(c));fflush(stdout);return y;};
 Mat at,bt,x,y;
 if(order==0){x=pre(false,at);y=pre(true,bt);}else{y=pre(true,bt);x=pre(false,at);}
 size_t tested=eq(x,y)+eq(at,bt),cache_tested=cache_eq(a,b);
 printf("kv_prefill_exact=%zu cache_values_checked=%zu prefix=%d width=%d\n",tested,cache_tested,P,W);fflush(stdout);
 // Explicit rollback diagnostic from same prefix, independent of timed trials.
 if(W>1){
    Cache aa=a,bb=b;VerifySnapshots sa,sb;Mat t1,t2;
    auto z1=lm.forward(ids.data()+P,W,{&aa},row0,rows,true,&t1,&sa),z2=lm.forward(ids.data()+P,W,{&bb},row0,rows,true,&t2,&sb);
    size_t n=eq(z1,z2)+eq(t1,t2)+cache_eq(aa,bb);
    for(int k:{1,W-1,W}){
      Cache ca=aa,cb=bb;sa.keep(ca,k);sb.keep(cb,k);n+=cache_eq(ca,cb);
      auto z=lm.forward(ids.data()+P+k,1,{&ca},row0,rows),w=lm.forward(ids.data()+P+k,1,{&cb},row0,rows);n+=eq(z,w)+cache_eq(ca,cb);
    }
    printf("kv_rollback_exact_values=%zu widths=%d retained_boundaries=3\n",n,W);fflush(stdout);
 }
 puts("offset,first_mode,a_wall_s,b_wall_s,a_cpu_s,b_cpu_s,max_abs,byte_mismatches");
 double wa=0,wb=0,pa=0,pb=0;size_t nlog=0;int r=0;
 for(int j=0;j<N;){
   bool bf=((r%4==1)||(r%4==2))^(order!=0);const int T=std::min(W,N-j);
   Mat ya,yb;double ta=0,tb=0,ca=0,cb=0;
   auto step=[&](bool which){auto&c=which?b:a;double t=clock_s(),cc=cpu_s();auto z=lm.forward(ids.data()+P+j,T,{&c},row0,rows,true);double w=clock_s()-t,p=cpu_s()-cc;
     if(which){tb=w;cb=p;yb=std::move(z);}else{ta=w;ca=p;ya=std::move(z);}};
   if(bf){step(true);step(false);}else{step(false);step(true);}
   nlog+=eq(ya,yb);wa+=ta;wb+=tb;pa+=ca;pb+=cb;
   printf("%d,%c,%.9f,%.9f,%.9f,%.9f,0,0\n",j,bf?'B':'A',ta,tb,ca,cb);fflush(stdout);j+=T;r++;
 }
 cache_tested+=cache_eq(a,b);struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 printf("paired_tokens=%d checked_logits=%zu byte_mismatches=0 a_forward_s=%.9f b_forward_s=%.9f a_forward_cpu_s=%.9f b_forward_cpu_s=%.9f a_tok_s=%.6f b_tok_s=%.6f wall_speedup=%.6f cpu_speedup=%.6f peak_rss_kib=%ld rounds=%d kv_a_bytes=%zu kv_b_bytes=%zu checked_cache_values=%zu\n",N,nlog,wa,wb,pa,pb,N/wa,N/wb,wa/wb,pa/pb,ru.ru_maxrss,r,bytes(a),bytes(b),cache_tested);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
