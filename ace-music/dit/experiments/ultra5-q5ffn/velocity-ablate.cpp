// Same existing diagnostic velocity fixture. Reuses one model and warmed
// native weight packs across alternating graph settings. Dynamic flags only;
// no free sampling/audio, no tensor output files. Exact full velocity memcmp.
#define DIT_NO_MAIN
#include "native.cpp"
#include <ctime>
#include <sstream>
static double cpu_now(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return double(t.tv_sec)+double(t.tv_nsec)*1e-9;}
static const char* dynamic_flags[]={"DIT_DIRECT_QPACK","DIT_FFN_FUSE","DIT_FFN_TBLOCK","DIT_ATTN_BATCH","DIT_ATTN_HEADGROUP","DIT_SCAN_PAIR","DIT_SCAN_ROWS","DIT_CACHE_BF_WINDOW","DIT_ROPE_CACHE","DIT_GDN_CONST","DIT_GDN_FUSE","DIT_GDN_REVERSE","DIT_PANEL_ACC","DIT_PAIR_ACC","DIT_PAIR_KBLOCK","DIT_PAIR_M","DIT_MTILE","DIT_KBLOCK","DIT_TBLOCK","DIT_OC_GROUPS","DIT_PAIR_TBLOCK","DIT_TURN_ACC","DIT_TURN_KBLOCK","DIT_TURN_TBLOCK","DIT_GROUPS","DIT_BF_SMALL_FUSE","DIT_BF_SPLIT","DIT_NORM_FROM","DIT_FFN_NORM_Q8","DIT_FFN_Q5_FUSE"};
static void config(const string&opts){
    for(auto k:dynamic_flags)unsetenv(k);
    std::istringstream ss(opts);string one;
    while(std::getline(ss,one,',')){
        if(one.empty()||one=="-")continue;
        auto p=one.find('=');if(p==string::npos)throw std::runtime_error("expected KEY=VALUE");
        auto key=one.substr(0,p),value=one.substr(p+1);
        if(std::find_if(std::begin(dynamic_flags),std::end(dynamic_flags),[&](const char*k){return key==k;})==std::end(dynamic_flags))throw std::runtime_error("not dynamic / layout-fixed flag "+key);
        setenv(key.c_str(),value.c_str(),1);
    }
}
static void eq(const V&a,const V&b){
 if(a.size()!=b.size()||memcmp(a.data(),b.data(),a.size()*4)){
   size_t bad=0;float max=0;for(size_t i=0;i<std::min(a.size(),b.size());i++){bad+=memcmp(&a[i],&b[i],4)!=0;max=std::max(max,std::abs(a[i]-b[i]));}
   fprintf(stderr,"mismatch %zu/%zu max %.9g\n",bad,a.size(),max);throw std::runtime_error("velocity mismatch");
 }
}
int main(int argc,char**argv){try{
 if(argc!=7){fprintf(stderr,"usage: velocity-ablate model index existing.latent.f32 BASE_FLAGS CAND_FLAGS PAIRS\n");return 2;}
 constexpr int T=750,P=166,L=12;
 omp_set_num_threads(8);setenv("DIT_TURN","2",1);setenv("DIT_PAIR","1",1);setenv("DIT_SCAN_VALUES","0",1);
 // Fixed Q6 M16 for both configurations; different tile geometry must be
 // compared in separate-process runs to avoid changing resident packing.
 setenv("DIT_TURN_M","16",1);unsetenv("DIT_DUMP");unsetenv("DIT_FORCE_INPUT");unsetenv("DIT_PROFILE");
 string opts[2]={argv[4],argv[5]};int pairs=atoi(argv[6]);if(pairs<1||pairs>16)throw std::runtime_error("pairs");
 config(opts[0]);Model m(argv[1],argv[2]);auto x=read(argv[3],(size_t)T*128);
 std::vector<int32_t>ids(P);for(size_t i=0;i<ids.size();i++)ids[i]=100+((i*13+7)%501);
 auto p=m.encode("prompt_encoder",P,ids),l=m.encode("lyrics_encoder",L,ids);
 V src((size_t)T*128);const auto&silence=m.w("silence_latents");
 if(size_t(T)>silence.rows)throw std::runtime_error("source size");memcpy(src.data(),silence.ptr,src.size()*4);
 std::vector<int32_t>codes(T),mask(T,1);for(int i=0;i<T;i++)codes[i]=(i*31+7)%16384;
 Model::Window win[2];for(int k=0;k<2;k++){config(opts[k]);win[k]=m.prepare_window(p,l,src,codes,mask);}
 config(opts[0]);double st=now();V ref=m.velocity(x,win[0],.55f);fprintf(stderr,"cold baseline %.6f\n",now()-st);
 config(opts[1]);st=now();V y=m.velocity(x,win[1],.55f);eq(ref,y);fprintf(stderr,"candidate warmup %.6f exact\n",now()-st);
 puts("repeat,mode,wall_s,cpu_s,mat_wall_s,calls,bit_exact");
 for(int r=0;r<pairs;r++)for(int j=0;j<2;j++){
    int mode=(r+j)%2;config(opts[mode]);m.mat_s=0;m.calls=0;
    double w=now(),c=cpu_now();auto result=m.velocity(x,win[mode],.55f);c=cpu_now()-c;w=now()-w;
    eq(ref,result);printf("%d,%s,%.9f,%.9f,%.9f,%d,1\n",r,mode?"candidate":"baseline",w,c,m.mat_s,m.calls);fflush(stdout);
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
