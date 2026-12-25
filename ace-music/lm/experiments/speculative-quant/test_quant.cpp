// Integer VNNI / group scale / row-padding correctness on synthetic data.
#include "draft_quant.h"
using namespace ace_native;
int main(){try{
    std::mt19937 rng(2026);std::normal_distribution<float>n(0,1);
    int K=512,R=259;F32 original((size_t)K*R);
    for(auto&x:original)x=n(rng);
    auto bf=bf_pack(original);
    W w;w.ptr=(const uint8_t*)bf.data();w.typ=30;w.n=K;w.rows=R;w.rowbytes=K*2;
    float worst=0;
    for(int bits:{8,4})for(int g:{32,64,128,256}){
        DraftQW qw(w,bits,g);float mx=0;double se=0,sig=0;
        for(int T:{1,2,4,5,8,9}){
            Mat x(K,T);for(auto&v:x.v)v=bf_round(n(rng));
            DraftAQ a(x,g);Mat y=qw.matmul(x);
            for(int t=0;t<T;t++)for(int r=0;r<R;r++){
                float expect=0;
                for(int b=0;b<K/g;b++){
                    int v=0;for(int k=0;k<g;k++)v+=qw.weight(r,b,k)*a.at(t,b)[k];
                    expect=fmaf((float)v,qw.scale(r,b)*a.scale(t,b),expect);
                }
                mx=std::max(mx,std::abs(expect-y.at(t)[r]));
                double exact=0;
                for(int k=0;k<K;k++)exact+=bf16(bf.data()+(size_t)r*K+k)*x.at(t)[k];
                double diff=y.at(t)[r]-exact;se+=diff*diff;sig+=exact*exact;
            }
        }
        printf("bits=%d group=%d rows=%d in=%d max_integer_formula_abs=%.9g relative_rms=%.9g packed_bytes=%zu\n",bits,g,R,K,mx,sqrt(se/sig),qw.bytes());
        worst=std::max(worst,mx);
    }
    return worst==0?0:1;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 2;}}
