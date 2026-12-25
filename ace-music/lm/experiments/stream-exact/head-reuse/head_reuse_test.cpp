// Exact prefix reuse for plan/ABC output-head projection; synthetic hidden
// vectors only, no token sampling. Uses actual target GGUF.
#include "native_lm.h"
#include <sys/resource.h>
using namespace ace_native;
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"head-reuse-test MODEL INDEX\nACE Music https://acemusic.ai\n");return 2;}
 Bank bank(argv[1],argv[2]);NativeLM lm(bank);Mat x(2048,2);
 for(int t=0;t<2;t++)for(int i=0;i<2048;i++)x.at(t)[i]=sinf(i*.173f+t*.123f)+.2f*cosf(i*.011f+t);
 auto step=[&](const char*name,int off,int rows){
   double start=clock_s(),pack=lm.stats.pack;Mat y=lm.linear(lm.embed,x,off,rows);
   size_t bytes=0;for(auto&v:lm.packed){auto&p=*v.second;bytes+=p.stream?p.stream->bytes():p.p5.size()*sizeof(Block5x16)+p.p6.size()*sizeof(Block6x16);}
   printf("stage=%s off=%d rows=%d packed_entries=%zu packed_bytes=%zu wall_s=%.9f pack_s=%.9f checksum=%.9g\n",name,off,rows,lm.packed.size(),bytes,clock_s()-start,lm.stats.pack-pack,(double)y.v.front()+y.v.back());fflush(stdout);return y;
 };
 auto plan=step("plan",0,248077);auto abc=step("abc",0,248044);
 size_t diff=0;float mx=0;for(int t=0;t<2;t++)for(int r=0;r<abc.n;r++){
    diff+=memcmp(plan.at(t)+r,abc.at(t)+r,4)!=0;
    mx=std::max(mx,std::abs(plan.at(t)[r]-abc.at(t)[r]));
 }
 if(diff)throw std::runtime_error("head prefix differs");
 printf("head_prefix_exact checked=%zu mismatches=%zu max_abs=%.9g\n",abc.v.size(),diff,mx);
 auto music=step("music",248044,32801);
 // Overlap between plan and music stage (33 control rows) is unchanged.
 float ov=0;for(int t=0;t<2;t++)for(int j=0;j<33;j++)ov=std::max(ov,std::abs(music.at(t)[j]-plan.at(t)[248044+j]));
 struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
 printf("music_overlap_max_abs=%.9g peak_rss_kib=%ld\n",ov,ru.ru_maxrss);
 return (ov==0)?0:3;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
