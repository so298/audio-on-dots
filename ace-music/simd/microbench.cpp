// Standalone C++17 correctness and real-layer-shape benchmark. No model or audio needed.
// g++ -O3 -march=native -fopenmp -std=c++17 microbench.cpp -o microbench
#include <vector>
#include <iostream>
#include <random>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <omp.h>
enum ggml_type{GGML_TYPE_F32,GGML_TYPE_F16};
struct ggml_tensor {int64_t ne[4];size_t nb[4]; int op_params[6]; void* data; ggml_type type;};
struct ggml_compute_params{int ith,nth;void* threadpool;void* wdata;size_t wsize;};
static void ggml_barrier(void*){
#pragma omp barrier
}
#include "ace-simd-conv.hpp"
struct Shapes{int w,h,ic,oc,kw,kh;};
static void test(Shapes s,const char* mode,int nth,int repeats){
    int w=s.w,h=s.h,C=s.ic,O=s.oc,kw=s.kw,kh=s.kh,N=w*h,K=kw*kh*C,P=kw/2,Q=kh/2;
    int ow=w+2*P-kw+1,oh=h+2*Q-kh+1;
    std::vector<float> a(size_t(N)*C),weight(size_t(K)*O),y(size_t(ow)*oh*O);std::vector<char> scratch(16*1024*1024);
    std::mt19937 prng(7);std::uniform_real_distribution<float> u(-0.1f,0.1f);
    for(auto& v:a)v=u(prng);for(auto&v:weight)v=u(prng);
    auto tensor=[](int w,int h,int c,void*d){return ggml_tensor{{w,h,c,1},{4,size_t(w)*4,size_t(w)*h*4,size_t(w)*h*c*4},{1,1,0,0,1,1},d,GGML_TYPE_F32};};
    auto x=tensor(w,h,C,a.data()),k=tensor(kw,kh,C,weight.data()),out=tensor(ow,oh,O,y.data());k.ne[3]=O;out.op_params[2]=P;out.op_params[3]=Q;
    setenv("ACE_SIMD",mode,1);
    for(int r=0;r<repeats;r++){
        double t=omp_get_wtime(); int nused=0;
#pragma omp parallel num_threads(nth) reduction(+:nused)
        {
            ggml_compute_params par{omp_get_thread_num(),omp_get_num_threads(),nullptr,scratch.data(),scratch.size()};
            if(ace_simd_conv(&par,&k,&x,&out))nused++;
        }
        if(nused!=nth)throw std::runtime_error("SIMD path not active");
        double sec=omp_get_wtime()-t;
        // deterministic point checks include edges, final pixel/channel and interior, tolerance to FP32 reference.
        double err=0,signal=0,mx=0;std::vector<size_t> points={0,size_t(ow-1),size_t(ow),y.size()-1};
        for(int i=0;i<192;i++)points.push_back((i*7919ull+size_t(i)*i*421)%y.size());
        for(size_t addr:points){
            int c=addr/(ow*oh),yy=addr/ow%oh,xx=addr%ow;double total=0;
            for(int ic=0;ic<C;ic++)for(int ky=0;ky<kh;ky++)for(int kx=0;kx<kw;kx++){
                int sx=xx+kx-P,sy=yy+ky-Q;if(sx<0||sx>=w||sy<0||sy>=h)continue;
                total+=(double)a[sx+w*(sy+h*ic)]*weight[(size_t)c*K+(ic*kh+ky)*kw+kx];}
            double er=total-y[addr];err+=er*er;signal+=total*total;mx=std::max(mx,std::abs(er));
        }
        double snr=10*log10(signal/err);
        printf("mode=%s t=%d %dx%dx%d->%d K=%dx%d sec=%.5f gflop/s=%.2f sampled_snr_db=%.3f maxabs=%g\n",mode,nth,w,h,C,O,kw,kh,sec,2.*ow*oh*O*K*1e-9/sec,snr,mx);
        if(!(snr>(strcmp(mode,"f32")==0 || (O==2 && !getenv("ACE_GENERIC_HEAD")) ? 90.:35.)))throw std::runtime_error("sampled error above threshold");
    }
}
int main(int argc,char**argv){int nth=argc>1?atoi(argv[1]):1;int rep=argc>2?atoi(argv[2]):2;const char*mode=argc>3?argv[3]:"f32";
    if(argc==10){test({atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7]),atoi(argv[8]),atoi(argv[9])},mode,nth,rep);return 0;}
    test({37,13,13,19,3,3},mode,nth,rep);test({37,11,13,19,3,2},mode,nth,rep);test({17,21,19,2,7,7},mode,nth,rep);test({135,3,3,2,7,7},mode,nth,rep);
}
