// Teacher-forced fixed-context target verifier profile, not music sampling.
// No raw tensor outputs, only FNV checks, stage timings and exact rollback tests.
#include "target/native_lm.h"
#include <sys/resource.h>
using namespace ace_native;
static uint64_t hash_float(uint64_t h,const float*x,size_t n){
    for(size_t i=0;i<n;i++){uint32_t u;memcpy(&u,x+i,4);h=(h^u)*1099511628211ULL;}return h;
}
static float maxerr(const float*a,const float*b,size_t n){float e=0;for(size_t i=0;i<n;i++)e=std::max(e,std::abs(a[i]-b[i]));return e;}
int main(int argc,char**argv){try{
 if(argc!=7){fprintf(stderr,"usage: target-profile MODEL IDX IDS PREFILL WIDTH ROUNDS\n");return 2;}
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);
 std::ifstream f(argv[3],std::ios::binary|std::ios::ate);size_t len=f.tellg()/4;std::vector<int32_t>ids(len);f.seekg(0);f.read((char*)ids.data(),len*4);if(!f)throw std::runtime_error("ids");
 int P=atoi(argv[4]),W=atoi(argv[5]),R=atoi(argv[6]),stride=16;
 if(P<1||W<1||W>8||R<1||size_t(P+R*stride+W)>len)throw std::runtime_error("range");
 constexpr int ROW0=248044,ROWS=32801;
 Cache base(lm.layout.size());Mat taps;VerifySnapshots snap;
 double t=clock_s();lm.forward(ids.data(),P,{&base},ROW0,ROWS,false,&taps);fprintf(stderr,"target_prefill_s=%.6f width=%d rounds=%d\n",clock_s()-t,W,R);
 puts("offset,width,keep,verify_s,trunk_matvec_s,head_s,gdn_s,attention_s,other_s,rollback_s,copy_s,advance_s");
 uint64_t vh=14695981039346656037ULL,ch=vh;
 for(int r=0;r<R;r++){
    int pos=P+r*stride,keep=r%W+1;
    t=clock_s();Cache trial=base;double copy=clock_s()-t;
    Stats before=lm.stats;
    t=clock_s();Mat tap;auto z=lm.forward(ids.data()+pos,W,{&trial},ROW0,ROWS,true,&tap,&snap);double verify=clock_s()-t;
    Stats after=lm.stats;
    double mat=after.matvec-before.matvec,head=after.head-before.head,gdn=after.gdn-before.gdn,attn=after.attn-before.attn;
    vh=hash_float(vh,z.v.data(),z.v.size());vh=hash_float(vh,tap.v.data(),tap.v.size());
    t=clock_s();snap.keep(trial,keep);double rollback=clock_s()-t;
    // Hash the full retained state, and check next-logit exactness against
    // sequential evaluation on each possible kept prefix on earliest contexts.
    for(const auto&sl:trial.slots){
        ch=hash_float(ch,sl.delta.data(),sl.delta.size());ch=hash_float(ch,sl.tail.data(),sl.tail.size());
        ch=hash_float(ch,sl.key.data(),sl.key.size());ch=hash_float(ch,sl.value.data(),sl.value.size());
    }
    if(r<W){
        Cache seq=base,cut=trial;float le=0,te=0;
        for(int j=0;j<keep;j++){Mat st;auto y=lm.forward(ids.data()+pos+j,1,{&seq},ROW0,ROWS,true,&st);
          le=std::max(le,maxerr(y.at(0),z.at(j),ROWS));te=std::max(te,maxerr(st.at(0),tap.at(j),5*2048));}
        auto a=lm.forward(ids.data()+pos+keep,1,{&cut},ROW0,ROWS),b=lm.forward(ids.data()+pos+keep,1,{&seq},ROW0,ROWS);
        float e=maxerr(a.at(0),b.at(0),ROWS);
        fprintf(stderr,"rollback_check keep=%d/%d logit_abs=%.9g tap_abs=%.9g next_abs=%.9g\n",keep,W,le,te,e);
        if(le||te||e)throw std::runtime_error("nonexact rollback");
    }
    t=clock_s();lm.forward(ids.data()+pos,stride,{&base},ROW0,ROWS,false);double advance=clock_s()-t;
    printf("%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",pos-P,W,keep,verify,mat-head,head,gdn,attn,verify-mat-gdn-attn,rollback,copy,advance);fflush(stdout);
 }
 fprintf(stderr,"verification_trace_fnv64=%016llx retained_cache_trace_fnv64=%016llx\n",(unsigned long long)vh,(unsigned long long)ch);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
