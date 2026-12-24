// Independently executable fixture/verification harness using *unmodified* upstream runtime.
// Does not invoke a sampler, music LM, or audio decoder. One velocity evaluation only.
#include "dit.h"
#include <fstream>
#include <chrono>
#include <iostream>
#include <sys/resource.h>
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void wr(std::string p,const std::vector<float>& v){std::ofstream f(p,std::ios::binary);f.write((char*)v.data(),v.size()*4);if(!f)throw std::runtime_error("write");}
static std::vector<float> read(std::string p,size_t n){std::vector<float> v(n);std::ifstream f(p,std::ios::binary);f.read((char*)v.data(),n*4);if(!f)throw std::runtime_error("latent read");return v;}
int main(int argc,char**argv){
 if(argc!=9){std::cerr<<"reference DIT.gguf existing.latent.f32 T P L threads repeats prefix\n";return 1;}
 int T=atoi(argv[3]),P=atoi(argv[4]),L=atoi(argv[5]),nth=atoi(argv[6]),runs=atoi(argv[7]);std::string pre=argv[8];
 setenv("AM_CPU_THREADS",argv[6],1);
 if(!backend_set_device("CPU"))return 1;
 DiT m{};double st=now();if(!dit_load(&m,argv[1]))return 2;
 std::cerr<<"load "<<now()-st<<"s\n";
 std::vector<int32_t> ids(std::max(P,L));
 for(int i=0;i<(int)ids.size();++i)ids[i]=100+((i*13+7)%501);
 std::vector<float> prompt(P*m.prompt.cfg.hidden_size),lyric(L*m.lyric.cfg.hidden_size);
 dit_encode_prompt(&m,ids.data(),P,prompt.data());dit_encode_lyric(&m,ids.data(),L,lyric.data());wr(pre+".prompt",prompt);wr(pre+".lyric",lyric);
 std::vector<int32_t> codes(T),mask(T,1);for(int i=0;i<T;i++) codes[i]=(i*31+7)%16384;
 auto x=read(argv[2],T*128);std::vector<float> out(x.size());
 if(!dit_set_window(&m,prompt.data(),P,lyric.data(),L,m.silence,codes.data(),mask.data(),T))return 3;
 for(int r=0;r<runs;r++){st=now();dit_velocity(&m,x.data(),getenv("DIT_TIME")?std::stof(getenv("DIT_TIME")):0.55f,out.data());std::cerr<<"reference velocity "<<r<<" wall "<<now()-st<<"s\n";}
 wr(pre+".vel",out);
 rusage u{};getrusage(RUSAGE_SELF,&u);std::cerr<<"peak_rss_kib "<<u.ru_maxrss<<"\n";dit_free(&m);
}
