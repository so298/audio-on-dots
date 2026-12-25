#include "dit-ultra-bridge.h"
#define DIT_NO_MAIN
#include "native/native.cpp"
#include <omp.h>
#include <chrono>
struct AceNativeDiT {
    Model model;
    Model::Window window;
    int threads;
    AceNativeDiT(const char *p,const char *i,int n):model(p,i),threads(n){}
};
static double elapsed(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
}
AceNativeDiT *ace_ultra_create(const char *p,const char *i,int n) {
    try { return new AceNativeDiT(p,i,n); }
    catch(const std::exception&e){fprintf(stderr,"[DiT Ultra] load: %s\n",e.what());return nullptr;}
}
void ace_ultra_destroy(AceNativeDiT*m){delete m;}
bool ace_ultra_encode(AceNativeDiT*m,bool lyric,const int32_t*ids,int n,float*out) {
    try {
        if(n<=0||!ids||!out)return false;
        omp_set_dynamic(0);omp_set_num_threads(m->threads);
        auto t=std::chrono::steady_clock::now();
        auto v=m->model.encode(lyric?"lyrics_encoder":"prompt_encoder",n,std::vector<int32_t>(ids,ids+n));
        if(v.size()!=size_t(n)*1024)return false;
        memcpy(out,v.data(),v.size()*sizeof(float));
        fprintf(stderr,"[DiT Ultra] Encoded %d tokens in %.0f ms\n",n,elapsed(t));
        return true;
    }catch(const std::exception&e){fprintf(stderr,"[DiT Ultra] encode: %s\n",e.what());return false;}
}
bool ace_ultra_window(AceNativeDiT*m,const float*p,int P,const float*l,int L,const float*s,
                      const int32_t*codes,const int32_t*mask,int T){
    try{
        if(P<=0||L<=0||T<=0||!p||!l||!s||!codes||!mask)return false;
        omp_set_dynamic(0);omp_set_num_threads(m->threads);
        auto t=std::chrono::steady_clock::now();
        m->window=m->model.prepare_window(V(p,p+size_t(P)*1024),V(l,l+size_t(L)*1024),V(s,s+size_t(T)*128),
            std::vector<int32_t>(codes,codes+T),std::vector<int32_t>(mask,mask+T));
        fprintf(stderr,"[DiT Ultra] Prepared T=%d P=%d L=%d in %.0f ms\n",T,P,L,elapsed(t));
        return true;
    }catch(const std::exception&e){fprintf(stderr,"[DiT Ultra] window: %s\n",e.what());return false;}
}
bool ace_ultra_velocity(AceNativeDiT*m,const float*x,float time,float*out){
    try{
        size_t n=size_t(m->window.T)*128;
        if(!n||!x||!out)return false;
        omp_set_dynamic(0);omp_set_num_threads(m->threads);
        auto t=std::chrono::steady_clock::now();
        auto v=m->model.velocity(V(x,x+n),m->window,time);
        if(v.size()!=n)return false;
        memcpy(out,v.data(),n*sizeof(float));
        fprintf(stderr,"[DiT Ultra] Velocity time=%.9g %.0f ms\n",time,elapsed(t));
        return true;
    }catch(const std::exception&e){fprintf(stderr,"[DiT Ultra] velocity: %s\n",e.what());return false;}
}
