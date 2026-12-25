// One packed representation in memory. Compare actual matrix kernels with
// a simple load/checksum stream using the same model projection order.
#include "native_lm.h"
#include <sys/resource.h>
#include <ctime>
using namespace ace_native;
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct Item{Packed*p;int n,rows;};
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"stream-scan MODEL INDEX\nACE Music https://acemusic.ai\n");return 2;}
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);
 std::map<std::pair<const uint8_t*,int>,std::unique_ptr<Packed>>u;
 std::vector<Item>items;size_t raw=0,physical=0,unique=0;
 auto span=[](Packed&p)->std::pair<const uint8_t*,size_t>{
    if(p.stream){
        if(p.typ==13)return{reinterpret_cast<const uint8_t*>(p.stream->p5.data()),p.stream->p5.size()*sizeof(StreamBlock5)};
        return{reinterpret_cast<const uint8_t*>(p.stream->p6.data()),p.stream->p6.size()*sizeof(StreamBlock6)};
    }
    if(p.typ==13)return{reinterpret_cast<const uint8_t*>(p.p5.data()),p.p5.size()*sizeof(Block5x16)};
    return{reinterpret_cast<const uint8_t*>(p.p6.data()),p.p6.size()*sizeof(Block6x16)};
 };
 double start=clock_s();
 auto add=[&](const W&w,int off=0,int rows=-1){
    if(w.typ!=13&&w.typ!=14)return;if(rows<0)rows=w.rows-off;
    auto&p=u[{w.ptr+(size_t)off*w.rowbytes,rows}];
    if(!p){p=std::make_unique<Packed>(w,off,rows);unique+=span(*p).second;}
    items.push_back({p.get(),w.n,rows});raw+=(size_t)rows*w.rowbytes;physical+=span(*p).second;
 };
 for(int i=0;i<(int)lm.layout.size();i++){
    if(i==8)add(lm.loop_proj);auto&l=lm.layers[lm.layout[i]];
    if(l.att){add(l.q);add(l.k);add(l.v);add(l.o);}
    else{add(l.qkv);add(l.z);add(l.gout);}add(l.gate);add(l.up);add(l.down);
 }add(lm.embed,248044,32801);
 printf("stream_layout=%s unique_bytes=%zu physical_bytes_per_pass=%zu raw_bytes_per_pass=%zu pack_s=%.6f matrices=%zu\n",getenv("LM_STREAM")?"interleaved":"legacy",unique,physical,raw,clock_s()-start,items.size());
 std::vector<float>x(6144),y(32801);for(int i=0;i<(int)x.size();i++)x[i]=sinf(i*.17f)+.2f*cosf(i*.026f);
 std::vector<Q8Block>q(x.size()/256);quant8(x.data(),q.data(),x.size());
 auto kernel=[&](int trial){
    double t=clock_s(),c=cpu_s(),chk=0;
    for(auto&i:items){i.p->matmul(q.data(),1,i.rows,y.data());chk+=y[0]+y[i.rows-1];}
    double wall=clock_s()-t,cpu=cpu_s()-c;
    printf("step trial=%d mode=kernel wall_s=%.9f cpu_s=%.9f raw_GB_s=%.3f physical_GB_s=%.3f checksum=%.9g\n",trial,wall,cpu,raw/1e9/wall,physical/1e9/wall,chk);fflush(stdout);
 };
 auto scan=[&](int trial){
    double t=clock_s(),c=cpu_s();uint64_t sum=0;
    for(auto&i:items){auto[p,len]=span(*i.p);
#pragma omp parallel reduction(+ : sum)
        {
            size_t n=len/64;int id=omp_get_thread_num(),nth=omp_get_num_threads();size_t a=n*id/nth,b=n*(id+1)/nth;
            __m512i z[4]={};size_t j=a;
            for(;j+3<b;j+=4)for(int k=0;k<4;k++)z[k]=_mm512_add_epi64(z[k],_mm512_load_si512(p+(j+k)*64));
            for(;j<b;j++)z[0]=_mm512_add_epi64(z[0],_mm512_load_si512(p+j*64));
            sum+=(uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(z[0],z[1]),_mm512_add_epi64(z[2],z[3])));
        }
    }
    double wall=clock_s()-t,cpu=cpu_s()-c;
    printf("step trial=%d mode=scan wall_s=%.9f cpu_s=%.9f physical_GB_s=%.3f checksum=%llu\n",trial,wall,cpu,physical/1e9/wall,(unsigned long long)sum);fflush(stdout);
 };
 for(int i=0;i<2;i++){kernel(4*i);scan(4*i+1);scan(4*i+2);kernel(4*i+3);}
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);printf("peak_rss_kib=%ld\n",ru.ru_maxrss);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
