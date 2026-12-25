#define DIT_NO_MAIN
#include "native.cpp"
#include <random>
#include <functional>
#include <iomanip>
#include <utility>
static V synth(int n,int T,unsigned seed){
    V x((size_t)n*T);std::mt19937 r(seed);std::uniform_real_distribution<float>d(-0.25f,0.25f);
    for(float&v:x)v=d(r);return x;
}
static void clear_tuning(){
    for(auto k:{"DIT_DIRECT_QPACK","DIT_FFN_FUSE","DIT_PAIR_ACC","DIT_PANEL_ACC","DIT_TURN_ACC","DIT_TURN_KBLOCK","DIT_PAIR_M","DIT_PAIR_KBLOCK","DIT_PAIR_TBLOCK","DIT_FFN_TBLOCK","DIT_MTILE","DIT_KBLOCK","DIT_TBLOCK","DIT_OC_GROUPS","DIT_TURN_M","DIT_TURN_TBLOCK","DIT_GROUPS"})unsetenv(k);
    setenv("DIT_TURN","2",1);setenv("DIT_PAIR","1",1);
}
using Tune=std::vector<std::pair<const char*,const char*>>;
static void tuning(const Tune&v){clear_tuning();for(auto[k,x]:v)setenv(k,x,1);}
static void eq(const V&a,const V&b){
    if(a.size()!=b.size()||memcmp(a.data(),b.data(),a.size()*4)){
        size_t n=std::min(a.size(),b.size()),bad=0;float m=0;
        for(size_t i=0;i<n;i++){bad+=memcmp(&a[i],&b[i],4)!=0;m=std::max(m,std::abs(a[i]-b[i]));}
        fprintf(stderr,"ERROR mismatch %zu/%zu max %.8g\n",bad,n,m);throw std::runtime_error("nonexact");
    }
}
static void pair_bench(const string&name,int reps,const V&ref,const std::function<V()>&base,const std::function<V()>&opt){
    eq(ref,base());eq(ref,opt());
    for(int r=0;r<reps;r++){
        double sec[2];
        for(int k=0;k<2;k++){int mode=(r+k)%2;double st=now();auto out=mode?opt():base();sec[mode]=now()-st;eq(ref,out);}
        printf("%s,%d,%.9f,%.9f,1\n",name.c_str(),r,sec[0],sec[1]);fflush(stdout);
    }
}
int main(int argc,char**argv){try{
    if(argc<2){fprintf(stderr,"usage: local-bench pack|ffn|gemm|scan|attn [MODEL INDEX]\n");return 2;}
    omp_set_num_threads(8);string mode=argv[1];constexpr int T=930,H=2048;
    puts("variant,repeat,baseline_s,candidate_s,bit_exact");
    if(mode=="pack"){
        V x=synth(6144,T,17);auto ref=pack_act(quant_rows(x,6144,T),24,T);
        for(int r=0;r<12;r++){
            double sec[2];
            for(int k=0;k<2;k++){int m=(r+k)%2;double st=now();auto a=m?quant_pack_direct(x,6144,T):pack_act(quant_rows(x,6144,T),24,T);sec[m]=now()-st;
              if(a.size()!=ref.size()||memcmp(a.data(),ref.data(),a.size()*sizeof(AP16)))throw std::runtime_error("pack nonexact");}
            printf("direct_qpack,%d,%.9f,%.9f,1\n",r,sec[0],sec[1]);
        }return 0;
    }
    if(mode=="scan"){
        V qkv=synth(6144,T,35),a=synth(16,T,34),b=synth(16,T,33);
        for(float&v:a)v=0.75f+v;for(float&v:b)v=0.75f+v;
        auto run=[&](int type,int rows){
            V y((size_t)T*H);
            if(type==0){
#pragma omp parallel for schedule(static)
                for(int j=0;j<32;j++)scan_head_rows<64>(qkv,a,b,y,T,j/2,(j%2)*64);
            }else if(rows==32){
#pragma omp parallel for schedule(static)
                for(int j=0;j<64;j++)scan_rows2<32>(qkv,a,b,y,T,j/4,(j%4)*32);
            }else if(rows==64){
#pragma omp parallel for schedule(static)
                for(int j=0;j<32;j++)scan_rows2<64>(qkv,a,b,y,T,j/2,(j%2)*64);
            }else{
#pragma omp parallel for schedule(static)
                for(int j=0;j<16;j++)scan_rows2<128>(qkv,a,b,y,T,j,0);
            }return y;
        };
        auto base=[&](){return run(0,64);};auto ref=base();
        for(int rows:{32,64,128})pair_bench("scan_pair_"+std::to_string(rows),8,ref,base,[&](){return run(1,rows);});
        return 0;
    }
    if(mode=="attn"){
        V q=synth(H,T,18),k=synth(512,T,19),v=synth(T,512,20);
        auto run=[&](int B){
            V y((size_t)T*H);
            if(B==1){
#pragma omp parallel for collapse(2) schedule(dynamic,4)
                for(int t=0;t<T;t++)for(int g=0;g<8;g++)attend_head(y.data()+(size_t)t*H+g*256,q.data()+(size_t)t*H+g*256,k.data()+(g/4)*256,v.data()+(size_t)(g/4)*256*T,T,512,256,T);
            }else{
                int tiles=(T+B-1)/B;
#pragma omp parallel for collapse(2) schedule(static)
                for(int g=0;g<8;g++)for(int tile=0;tile<tiles;tile++){
                    int t=tile*B,count=std::min(B,T-t);
                    if(B==4)attend_tile<4>(y.data()+(size_t)t*H+g*256,H,q.data()+(size_t)t*H+g*256,H,k.data()+(g/4)*256,v.data()+(size_t)(g/4)*256*T,T,512,256,count);
                    else attend_tile<2>(y.data()+(size_t)t*H+g*256,H,q.data()+(size_t)t*H+g*256,H,k.data()+(g/4)*256,v.data()+(size_t)(g/4)*256*T,T,512,256,count);
                }
            }return y;
        };
        auto base=[&](){return run(1);};auto ref=base();
        for(int B:{2,4})pair_bench("attn_batch_"+std::to_string(B),6,ref,base,[&](){return run(B);});
        return 0;
    }
    if(argc!=4)throw std::runtime_error("model/index required");
    Model m(argv[2],argv[3]);string p="model.transformer.layers.0.";
    if(mode=="ffn"){
        auto wg=m.w(p+"mlp.gate_proj.weight"),wu=m.w(p+"mlp.up_proj.weight"),wd=m.w(p+"mlp.down_proj.weight");
        V h=synth(H,T,21);auto a=quant_rows(h,H,T);
        Mat g(wg),u(wu),d(wd);
        auto baseline=[&](){clear_tuning();auto gate=pair_project(g,u,a,T);return project(d,gate,T);};V ref=baseline();
        auto check=[&](string name,Tune tune,bool fuse){
            Mat gg(wg),uu(wu),dd(wd);
            auto candidate=[&](){tuning(tune);if(fuse)return fused_ffn_project(gg,uu,dd,a,T);auto gate=pair_project(gg,uu,a,T);return project(dd,gate,T);};
            pair_bench(name,5,ref,baseline,candidate);
        };
        check("ffn_direct_qpack",{{"DIT_DIRECT_QPACK","1"}},false);
        check("ffn_fuse_tb48",{{"DIT_FFN_TBLOCK","48"}},true);
        check("ffn_fuse_tb96",{{"DIT_FFN_TBLOCK","96"}},true);
        check("ffn_fuse_tb192",{{"DIT_FFN_TBLOCK","192"}},true);
        check("ffn_fuse_acc_k2",{{"DIT_PAIR_ACC","1"},{"DIT_PAIR_KBLOCK","2"},{"DIT_FFN_TBLOCK","96"}},true);
        check("ffn_fuse_acc_k4",{{"DIT_PAIR_ACC","1"},{"DIT_PAIR_KBLOCK","4"},{"DIT_FFN_TBLOCK","96"}},true);
        check("ffn_pair_acc_k4",{{"DIT_PAIR_ACC","1"},{"DIT_PAIR_KBLOCK","4"}},false);
        return 0;
    }
    if(mode=="gemm"){
        for(auto suffix:{"linear_attn.in_proj_qkv.weight","mlp.down_proj.weight"}){
            auto w=m.w(p+suffix);int N=w.n;V x=synth(N,T,22);auto a=quant_rows(x,N,T);auto packed=pack_act(a,N/256,T);
            Mat mm(w);auto baseline=[&](){clear_tuning();return project(mm,x,T,&a,&packed);};
            auto ref=baseline();
            auto check=[&](string name,Tune tune){
                Mat nn(w);
                auto candidate=[&](){tuning(tune);return project(nn,x,T,&a,&packed);};
                pair_bench(name,5,ref,baseline,candidate);
            };
            if(w.typ==13){
                for(auto M:{"4","6","8"})for(auto KB:{"2","4","8"})
                    check(string("panel_acc_M")+M+"_KB"+KB,{{"DIT_PANEL_ACC","1"},{"DIT_MTILE",M},{"DIT_KBLOCK",KB}});
            }else{
                for(auto M:{"8","12"})for(auto KB:{"2","4","8"})
                    check(string("turn_acc_M")+M+"_KB"+KB,{{"DIT_TURN_ACC","1"},{"DIT_TURN_M",M},{"DIT_TURN_KBLOCK",KB}});
            }
        }return 0;
    }
    throw std::runtime_error("unknown mode");
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
