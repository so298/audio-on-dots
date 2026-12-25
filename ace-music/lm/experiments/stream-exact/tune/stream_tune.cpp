// Same-memory whole-model tuning of exact packed group/column schedules and
// software prefetch; no dual model pack or saved raw activations.
#include "native_lm.h"
#include <ctime>
#include <sys/resource.h>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct Weight{W w;int rows;std::unique_ptr<Packed> p;};
struct Mode{const char*name;int q5=0,q6=0,head6=0;bool split=false;int pf=0,pfstride=0;bool pft0=false;};
static void tune_weight(Weight&i,const Mode&m){
 auto&p=*i.p->stream;p.q5_group_hint=m.q5;p.q6_group_hint=(m.head6&&i.w.typ==14&&i.rows>=20000)?m.head6:m.q6;
 p.pf=m.pf;p.pfstride=m.pfstride;p.pft0=m.pft0;
}
template<int B>static inline void tile(StreamPacked&p,int j,const Q8Block*a,float*y,int rows,int valid){p.dispatch<B>(j,a,y,rows,valid);}
static void evaluate(Weight&i,const Q8Block*a,int T,float*y,bool split){
 auto&p=*i.p->stream;int rows=i.rows;
#pragma omp parallel for schedule(static)
 for(int j=0;j<p.nt;j++){
    int valid=std::min(16,rows-j*16);float*z=y+j*16;
    if(T==1)tile<1>(p,j,a,z,rows,valid);
    else if(T==2)tile<2>(p,j,a,z,rows,valid);
    else if(T==3){if(split){tile<2>(p,j,a,z,rows,valid);tile<1>(p,j,a+(size_t)2*p.nb,z+(size_t)2*rows,rows,valid);}else tile<3>(p,j,a,z,rows,valid);}
    else if(T==5){if(split){tile<4>(p,j,a,z,rows,valid);tile<1>(p,j,a+(size_t)4*p.nb,z+(size_t)4*rows,rows,valid);}else tile<5>(p,j,a,z,rows,valid);}
    else if(T==8){if(split){tile<4>(p,j,a,z,rows,valid);tile<4>(p,j,a+(size_t)4*p.nb,z+(size_t)4*rows,rows,valid);}else tile<8>(p,j,a,z,rows,valid);}
    else throw std::runtime_error("unsupported width");
 }
}
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"stream-tune MODEL INDEX\nACE Music https://acemusic.ai\n");return 2;}
 bool pf=getenv("LM_TUNE_PREFETCH")!=nullptr;
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);setenv("LM_STREAM","1",1);
 std::map<std::pair<const uint8_t*,int>,std::unique_ptr<Weight>> uniq;std::vector<Weight*>items;
 size_t raw=0,packed=0;double t0=clock_s();
 auto add=[&](const W&w,int off=0,int rows=-1){
    if(w.typ!=13&&w.typ!=14)return;if(rows<0)rows=w.rows-off;
    auto&v=uniq[{w.ptr+(size_t)off*w.rowbytes,rows}];
    if(!v){v=std::make_unique<Weight>();v->w=w;v->rows=rows;v->p=std::make_unique<Packed>(w,off,rows);packed+=v->p->stream->bytes();}
    items.push_back(v.get());raw+=(size_t)rows*w.rowbytes;
 };
 for(int vi=0;vi<(int)lm.layout.size();vi++){
    if(vi==8)add(lm.loop_proj);auto&l=lm.layers[lm.layout[vi]];
    if(l.att){add(l.q);add(l.k);add(l.v);add(l.o);}
    else{add(l.qkv);add(l.z);add(l.gout);}
    add(l.gate);add(l.up);add(l.down);
 }add(lm.embed,248044,32801);
 printf("tune_prefetch=%d unique_matrices=%zu streamed_matrices=%zu raw_bytes=%zu packed_bytes=%zu pack_s=%.6f\n",(int)pf,uniq.size(),items.size(),raw,packed,clock_s()-t0);fflush(stdout);
 std::vector<int>widths=pf?std::vector<int>{1}:std::vector<int>{1,2,3,5,8};
 for(int T:widths){
    std::vector<Mode>modes;
    if(pf){
        modes={{"default"},{"pf1-s512",0,0,0,false,1,512,false},{"pf2-s512",0,0,0,false,2,512,false},{"pf4-s512",0,0,0,false,4,512,false},{"pf2-s256",0,0,0,false,2,256,false},{"pf2-s512-T0",0,0,0,false,2,512,true}};
    }else if(T==1)modes={{"default"},{"q5-g2",2},{"q5-g4",4},{"q6-g2",0,2},{"head-g2",0,0,2},{"q5g2-headg2",2,0,2}};
    else if(T==2)modes={{"default"},{"q5-g2",2},{"q6-g2",0,2},{"head-g2",0,0,2}};
    else if(T==3)modes={{"default"},{"q5-g2",2},{"q6-g2",0,2},{"split",0,0,0,true}};
    else modes={{"default"},{"split",0,0,0,true}};
    std::map<int,std::vector<Q8Block>>aq;
    auto get=[&](Weight&i){auto&v=aq[i.w.n];if(v.empty()){int n=i.w.n;v.resize((size_t)T*n/256);std::vector<float>x(n);for(int j=0;j<T;j++){for(int k=0;k<n;k++)x[k]=sinf(k*.2156f+j*.1234f)+.2f*cosf(k*.041f+j*.17f);quant8(x.data(),v.data()+(size_t)j*n/256,n);}}return v.data();};
    std::vector<float>a((size_t)32801*T),b(a.size());
    size_t checked=0,diff=0;float mx=0;
    // Every alternate mode tested on every distinct matrix before timing.
    for(auto&it:uniq){auto&i=*it.second;auto*q=get(i);tune_weight(i,modes[0]);evaluate(i,q,T,a.data(),modes[0].split);
     for(size_t j=1;j<modes.size();j++){tune_weight(i,modes[j]);evaluate(i,q,T,b.data(),modes[j].split);
      size_t n=(size_t)i.rows*T;checked+=n;for(size_t k=0;k<n;k++){diff+=memcmp(a.data()+k,b.data()+k,4)!=0;mx=std::max(mx,std::abs(a[k]-b[k]));}}
    }
    printf("tune_parity width=%d checked=%zu byte_mismatches=%zu max_abs=%.9g\n",T,checked,diff,mx);fflush(stdout);if(diff)return 3;
    // Same packed addresses for all modes; reverse order every second pass.
    for(int trial=0;trial<4;trial++)for(int mi=0;mi<(int)modes.size();mi++){
      int j=trial%2?(int)modes.size()-1-mi:mi;auto&m=modes[j];double t=clock_s(),c=cpu_s(),chk=0;
      for(auto*pi:items){tune_weight(*pi,m);evaluate(*pi,get(*pi),T,a.data(),m.split);chk+=a[0]+a[(size_t)pi->rows*T-1];}
      double wall=clock_s()-t,cpu=cpu_s()-c;
      printf("tune_run width=%d trial=%d mode=%s wall_s=%.9f cpu_s=%.9f useful_weight_GB_s=%.3f checksum=%.9g\n",T,trial,m.name,wall,cpu,raw/1e9/wall,chk);fflush(stdout);
    }
 }
 struct rusage u{};getrusage(RUSAGE_SELF,&u);printf("peak_rss_kib=%ld\n",u.ru_maxrss);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
