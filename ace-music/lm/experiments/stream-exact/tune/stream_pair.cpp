// Paired whole-model projection stream, real released weights; synthetic
// activation values only. No checkpoint modifications or audio generation.
#include "native_lm.h"
#include <sys/resource.h>
#include <ctime>
#include <tuple>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct Pair {W w;int rows,off;std::unique_ptr<Packed> old,newp;};
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"stream-pair MODEL INDEX\nACE Music https://acemusic.ai\n");return 2;}
 bool cmpcorr=getenv("LM_COMPARE_CORR5")!=nullptr,cmpcorr6=getenv("LM_COMPARE_CORR6")!=nullptr,cmpprep=getenv("LM_COMPARE_PREP5")!=nullptr,cmpsign=getenv("LM_COMPARE_SIGNED_LO")!=nullptr,cmpmask=getenv("LM_COMPARE_MASK")!=nullptr,cmppf=getenv("LM_COMPARE_PREFETCH")!=nullptr;
 if((int)cmpcorr+(int)cmpcorr6+(int)cmpprep+(int)cmpsign+(int)cmpmask+(int)cmppf>1)throw std::runtime_error("one correction comparison per process");
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);
 std::map<std::pair<const uint8_t*,int>,std::unique_ptr<Pair>> uniq;
 std::vector<Pair*>items;size_t raw=0,oldbytes=0,newbytes=0;double packold=0,packnew=0;
 auto add=[&](const W&w,int off=0,int rows=-1){
    if(w.typ!=13&&w.typ!=14)return;
    if(rows<0)rows=w.rows-off;
    auto&v=uniq[{w.ptr+(size_t)off*w.rowbytes,rows}];
    if(!v){
        v=std::make_unique<Pair>();v->w=w;v->rows=rows;v->off=off;
        if(cmpcorr){setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_CORR5");}else if(cmpcorr6){setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_CORR6");}else if(cmpprep){setenv("LM_STREAM","1",1);setenv("LM_STREAM_CORR5","1",1);unsetenv("LM_STREAM_PREP_SUMS");}else if(cmpsign){setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_SIGNED_LO");}else if(cmpmask){setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_MASK5");unsetenv("LM_STREAM_MASK6");}else if(cmppf){setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_PREFETCH");}else unsetenv("LM_STREAM");
        double t=clock_s();v->old=std::make_unique<Packed>(w,off,rows);packold+=clock_s()-t;
        setenv("LM_STREAM","1",1);if(cmpcorr)setenv("LM_STREAM_CORR5","1",1);if(cmpcorr6)setenv("LM_STREAM_CORR6","1",1);if(cmpprep)setenv("LM_STREAM_PREP_SUMS","1",1);if(cmpsign)setenv("LM_STREAM_SIGNED_LO","1",1);if(cmpmask){if(getenv("LM_TEST_MASK5"))setenv("LM_STREAM_MASK5","1",1);if(getenv("LM_TEST_MASK6"))setenv("LM_STREAM_MASK6","1",1);}if(cmppf)setenv("LM_STREAM_PREFETCH",getenv("LM_TEST_PREFETCH")?getenv("LM_TEST_PREFETCH"):"2",1);
        t=clock_s();v->newp=std::make_unique<Packed>(w,off,rows);packnew+=clock_s()-t;unsetenv("LM_STREAM");
        oldbytes+=v->old->stream?v->old->stream->bytes():v->old->p5.size()*sizeof(Block5x16)+v->old->p6.size()*sizeof(Block6x16);
        newbytes+=v->newp->stream->bytes();
    }
    items.push_back(v.get());raw+=(size_t)rows*w.rowbytes;
 };
 for(int i=0;i<(int)lm.layout.size();i++){
    if(i==8)add(lm.loop_proj);
    auto&l=lm.layers[lm.layout[i]];
    if(l.att){add(l.q);add(l.k);add(l.v);add(l.o);}
    else{add(l.qkv);add(l.z);add(l.gout);}
    add(l.gate);add(l.up);add(l.down);
 }
 add(lm.embed,248044,32801);
 printf("cmpcorr5=%d cmpcorr6=%d cmpprep5=%d cmpsigned=%d\n",(int)cmpcorr,(int)cmpcorr6,(int)cmpprep,(int)cmpsign);
 printf("unique_matrices=%zu streamed_matrices=%zu raw_model_bytes_per_step=%zu old_unique_packed_bytes=%zu new_unique_packed_bytes=%zu pack_old_s=%.6f pack_new_s=%.6f\n",uniq.size(),items.size(),raw,oldbytes,newbytes,packold,packnew);fflush(stdout);
 std::map<std::tuple<int,int,bool>,std::vector<Q8Block>> activations;
 auto get=[&](int n,int T,bool sign)->const Q8Block*{
    auto&v=activations[{n,T,sign}];if(v.empty()){
        v.resize((size_t)n/256*T);std::vector<float>f(n);
        for(int t=0;t<T;t++){for(int k=0;k<n;k++)f[k]=sinf(k*.2156f+t*.1234f)+.2f*cosf(k*.041f+t*.17f);quant8(f.data(),v.data()+(size_t)t*n/256,n);}
        for(auto&b:v)prep_corr_sums(b,true,true,sign);
    }return v.data();
 };
 for(int T:{1,2,3,5}){
    std::vector<float> a((size_t)32801*T),b(a.size());float mx=0;size_t mismatches=0,checked=0;
    // Verify each distinct projection including partial final 16-row tile.
    for(auto&it:uniq){auto&i=*it.second;auto*q0=get(i.w.n,T,i.old->stream&&i.old->stream->signedlo);auto*q1=get(i.w.n,T,i.newp->stream->signedlo);i.old->matmul(q0,T,i.rows,a.data());i.newp->matmul(q1,T,i.rows,b.data());
       size_t n=(size_t)i.rows*T;checked+=n;
       for(size_t k=0;k<n;k++){if(memcmp(a.data()+k,b.data()+k,4))mismatches++;mx=std::max(mx,std::abs(a[k]-b[k]));}
    }
    printf("parity width=%d checked=%zu byte_mismatches=%zu max_abs=%.9g\n",T,checked,mismatches,mx);fflush(stdout);
    if(mismatches)return 3;
    // Alternating old/new/new/old for each T, actual visit order; reuse
    // output and activations to isolate projection stream rather than allocation.
    auto pass=[&](bool stream,int trial){
        double t=clock_s(),c=cpu_s();double checksum=0;
        for(auto*pi:items){auto&i=*pi;auto*p=stream?i.newp.get():i.old.get();auto*q=get(i.w.n,T,p->stream&&p->stream->signedlo);p->matmul(q,T,i.rows,a.data());checksum+=a[0]+a[(size_t)i.rows*T-1];}
        double wall=clock_s()-t,cpu=cpu_s()-c;
        printf("stream width=%d trial=%d mode=%s wall_s=%.9f cpu_s=%.9f useful_weight_GB_s=%.3f checksum=%.9g\n",T,trial,stream?(cmpcorr?"corr5":cmpcorr6?"corr6":cmpprep?"corr5-prepacked":cmpsign?"signed-lo":cmpmask?"mask-interleaved":cmppf?"prefetch":"interleaved"):(cmpprep?"corr5-unpacked":cmpsign?"offset-lo":((cmpcorr||cmpcorr6||cmpmask||cmppf)?"base-stream":"legacy")),wall,cpu,raw/1e9/wall,checksum);fflush(stdout);
    };
    for(int r=0;r<2;r++){pass(false,r*4);pass(true,r*4+1);pass(true,r*4+2);pass(false,r*4+3);}
 }
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);printf("peak_rss_kib=%ld\n",ru.ru_maxrss);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
