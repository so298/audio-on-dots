// Actual target forward A/B on two independent KV/GDN caches in the
// same process. Existing fixture only; no outputs/tokens persisted.
// Sub-second host matching, with explicit dual-packed-residency caveat.
#include "native_lm.h"
#include <ctime>
#include <sys/resource.h>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static std::map<std::string,std::string> flags(std::string s){
 std::map<std::string,std::string>r;std::istringstream in(s);std::string part;
 while(in>>part){
    size_t n=part.find('=');if(n==std::string::npos)throw std::runtime_error("flag must be KEY=value");
    auto k=part.substr(0,n),v=part.substr(n+1);
    bool ok=false;
    for(auto flag:{"LM_STREAM_MASK5","LM_STREAM_MASK6","LM_STREAM_CORR5","LM_STREAM_CORR6","LM_STREAM_PREP_SUMS","LM_STREAM_SIGNED_LO","LM_STREAM_Q5_GROUP","LM_STREAM_Q6_GROUP","LM_STREAM_PREFETCH","LM_STREAM_PREFETCH_STRIDE","LM_STREAM_PREFETCH_T0"})
        if(k==flag)ok=true;
    if(!ok||v.empty())throw std::runtime_error("unsupported paired per-pack flag");
    r[k]=v;
 }
 return r;
}
static void apply(const std::map<std::string,std::string>&f){
 for(auto n:{"LM_STREAM_MASK5","LM_STREAM_MASK6","LM_STREAM_CORR5","LM_STREAM_CORR6","LM_STREAM_PREP_SUMS","LM_STREAM_Q5_GROUP","LM_STREAM_Q6_GROUP","LM_STREAM_PREFETCH","LM_STREAM_PREFETCH_STRIDE","LM_STREAM_PREFETCH_T0"})unsetenv(n);
 for(auto&v:f)if(v.first!="LM_STREAM_SIGNED_LO")setenv(v.first.c_str(),v.second.c_str(),1);
}
static bool hascorr(const std::map<std::string,std::string>&f){return f.count("LM_STREAM_CORR5")||f.count("LM_STREAM_CORR6");}
static size_t packed_bytes(const NativeLM&lm){
 size_t n=0;for(auto&it:lm.packed){auto&p=*it.second;n+=p.stream?p.stream->bytes():p.p5.size()*sizeof(Block5x16)+p.p6.size()*sizeof(Block6x16);}return n;
}
int main(int argc,char**argv){try{
 if(argc!=8){fprintf(stderr,"paired-replay MODEL INDEX EXISTING_IDS STEPS BASE_FLAGS CAND_FLAGS ORDER(0/1)\nACE Music https://acemusic.ai\n");return 2;}
 auto f0=flags(argv[5]),f1=flags(argv[6]);int N=atoi(argv[4]),order=atoi(argv[7]);
 if(N<1||N>749||order<0||order>1)throw std::runtime_error("paired length/order");
 bool s0=f0.count("LM_STREAM_SIGNED_LO"),s1=f1.count("LM_STREAM_SIGNED_LO");
 if(hascorr(f0)&&hascorr(f1)&&s0!=s1)throw std::runtime_error("paired correction encodings must agree");
 if((hascorr(f0)&&s0)||(hascorr(f1)&&s1))setenv("LM_STREAM_SIGNED_LO","1",1);else unsetenv("LM_STREAM_SIGNED_LO");
 if(hascorr(f0)||hascorr(f1))setenv("LM_PREP_CORR_ALL","1",1);else unsetenv("LM_PREP_CORR_ALL");
 setenv("LM_STREAM","1",1);
 Bank bank(argv[1],argv[2]);NativeLM a(bank),b(bank);
 Cache ca(a.layout.size()),cb(b.layout.size());
 std::ifstream file(argv[3],std::ios::binary);std::vector<int32_t>ids(234+N);file.read((char*)ids.data(),ids.size()*4);if(!file)throw std::runtime_error("fixture");
 const int P=234,row0=248044,rows=32801;
 auto pre=[&](int which){
    auto&lm=which?b:a;auto&c=which?cb:ca;apply(which?f1:f0);
    double t=clock_s(),cc=cpu_s();auto y=lm.forward(ids.data(),P,{&c},row0,rows);
    printf("prefill mode=%c wall_s=%.9f cpu_s=%.9f pack_s=%.9f packed_bytes=%zu\n",which?'B':'A',clock_s()-t,cpu_s()-cc,lm.stats.pack,packed_bytes(lm));fflush(stdout);
    return y;
 };
 Mat x0,x1;
 if(order==0){x0=pre(0);x1=pre(1);}else{x1=pre(1);x0=pre(0);}
 if(x0.v.size()!=x1.v.size()||memcmp(x0.v.data(),x1.v.data(),x0.v.size()*4))throw std::runtime_error("prefill parity");
 printf("prefill_exact=1 rows=%d A_flags=%zu B_flags=%zu\n",rows,f0.size(),f1.size());
 size_t packs0=a.packed.size(),packs1=b.packed.size();
 auto check_flags=[](const NativeLM&lm,const std::map<std::string,std::string>&f){
    for(auto&it:lm.packed){auto&st=it.second->stream;if(!st)throw std::runtime_error("missing stream packing");
        if(st->mask5!=(f.count("LM_STREAM_MASK5")!=0)||st->mask6!=(f.count("LM_STREAM_MASK6")!=0)||
           st->corr5!=(f.count("LM_STREAM_CORR5")!=0)||st->corr6!=(f.count("LM_STREAM_CORR6")!=0))
            throw std::runtime_error("paired per-pack mode mismatch");
    }
 };
 check_flags(a,f0);check_flags(b,f1);
 puts("offset,first_mode,a_wall_s,b_wall_s,a_cpu_s,b_cpu_s,max_abs,byte_mismatches");
 double wa=0,wb=0,pa=0,pb=0;size_t checked=0;
 for(int j=0;j<N;j++){
    bool bf=((j%4==1)||(j%4==2))^(order!=0);
    Mat y0,y1;double ta=0,tb=0,aaa=0,bbb=0;
    auto step=[&](bool which){
        auto&lm=which?b:a;auto&c=which?cb:ca;
        double t=clock_s(),cc=cpu_s();auto z=lm.forward(&ids[P+j],1,{&c},row0,rows);
        double wall=clock_s()-t,cpu=cpu_s()-cc;
        if(which){tb=wall;bbb=cpu;y1=std::move(z);}else{ta=wall;aaa=cpu;y0=std::move(z);}
    };
    if(bf){step(1);step(0);}else{step(0);step(1);}
    size_t n=y0.v.size(),diff=0;float mx=0;
    for(size_t i=0;i<n;i++){diff+=memcmp(y0.v.data()+i,y1.v.data()+i,4)!=0;mx=std::max(mx,std::abs(y0.v[i]-y1.v[i]));}
    printf("%d,%c,%.9f,%.9f,%.9f,%.9f,%.9g,%zu\n",j,bf?'B':'A',ta,tb,aaa,bbb,mx,diff);fflush(stdout);
    if(diff)return 3;checked+=n;wa+=ta;wb+=tb;pa+=aaa;pb+=bbb;
 }
 if(a.packed.size()!=packs0||b.packed.size()!=packs1||ca.pos!=P+N||cb.pos!=P+N)throw std::runtime_error("paired cache/packing boundary");
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 printf("paired_tokens=%d checked_logits=%zu byte_mismatches=0 a_forward_s=%.9f b_forward_s=%.9f a_forward_cpu_s=%.9f b_forward_cpu_s=%.9f a_tok_s=%.6f b_tok_s=%.6f wall_speedup=%.6f cpu_speedup=%.6f peak_rss_kib=%ld\n",N,checked,wa,wb,pa,pb,N/wa,N/wb,wa/wb,pa/pb,ru.ru_maxrss);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
