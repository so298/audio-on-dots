// Per-real-projection exact kernel screen. Distinguish warm matrix-kernel
// behavior from the whole-model memory-stream / native LM measurements.
#include "packed.h"
#include <chrono>
#include <ctime>
using namespace ace_native;
static double wall_s(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu_s(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
template<int B> inline void tile(Packed&p,int t,const Q8Block*a,float*y,int rows,int valid){
    if(p.stream)p.stream->dispatch<B>(t,a,y,rows,valid);
    else p.mul_tile<B>(t,a,y,rows,valid);
}
static void evaluate(Packed&p,const Q8Block*a,int T,int rows,float*y,bool split){
#pragma omp parallel for schedule(static)
    for(int t=0;t<p.nt;t++){
        int valid=std::min(rows-t*16,16);float*z=y+t*16;
        if(T==1)tile<1>(p,t,a,z,rows,valid);
        else if(T==2)tile<2>(p,t,a,z,rows,valid);
        else if(T==3){
            if(split){tile<2>(p,t,a,z,rows,valid);tile<1>(p,t,a+(size_t)2*p.nb,z+(size_t)2*rows,rows,valid);}
            else tile<3>(p,t,a,z,rows,valid);
        }else if(T==5){
            if(split){tile<4>(p,t,a,z,rows,valid);tile<1>(p,t,a+(size_t)4*p.nb,z+(size_t)4*rows,rows,valid);}
            else tile<5>(p,t,a,z,rows,valid);
        }else throw std::runtime_error("shape width");
    }
}
int main(int argc,char**argv){try{
 if(argc!=3){fprintf(stderr,"shape-pair MODEL INDEX\nACE Music https://acemusic.ai\n");return 2;}
 Bank bank(argv[1],argv[2]);const std::string p="model.language_model.";
 struct Shape{std::string name,key;int off,rows;};
 std::vector<Shape>shapes{
    {"gate",p+"layers.0.mlp.gate_proj.weight",0,-1},
    {"down",p+"layers.0.mlp.down_proj.weight",0,-1},
    {"qkv",p+"layers.0.linear_attn.in_proj_qkv.weight",0,-1},
    {"head",p+"embed_tokens.weight",248044,32801}
 };
 bool v5=getenv("LM_SHAPE_CORR5"),v6=getenv("LM_SHAPE_CORR6");
 for(auto&s:shapes){
    W w=bank[s.key];int rows=s.rows<0?w.rows:s.rows;
    unsetenv("LM_STREAM");Packed p0(w,s.off,rows);
    // Keep original stream layout and optional correction variant separate,
    // so the candidate is compared to its exact same-shape predecessor.
    setenv("LM_STREAM","1",1);unsetenv("LM_STREAM_CORR5");unsetenv("LM_STREAM_CORR6");
    Packed p1(w,s.off,rows);
    std::unique_ptr<Packed> pc;
    if(v5||v6){
        if(v5)setenv("LM_STREAM_CORR5","1",1);
        if(v6)setenv("LM_STREAM_CORR6","1",1);
        setenv("LM_STREAM_PREP_SUMS","1",1);
        pc=std::make_unique<Packed>(w,s.off,rows);
    }
    unsetenv("LM_STREAM");
    printf("shape=%s typ=%d in=%d out=%d\n",s.name.c_str(),w.typ,w.n,rows);fflush(stdout);
    for(int T:{1,2,3,5}){
        std::vector<Q8Block>a((size_t)T*w.n/256);std::vector<float>f(w.n),ref((size_t)rows*T),y(ref.size());
        for(int t=0;t<T;t++){for(int k=0;k<w.n;k++)f[k]=sinf(.0211f*k+.171f*t)+.27f*cosf(.074f*k+.07f*t);
            quant8(f.data(),a.data()+(size_t)t*w.n/256,w.n);}
        // Independent preparation in the original Q8 padding; baseline
        // legacy and plain stream never consume these extra values.
        for(auto&b:a)prep_corr_sums(b,true,true);
        evaluate(p0,a.data(),T,rows,ref.data(),false);
        struct Mode {const char*name;Packed*p;bool split;int g5,g6;};
        std::vector<Mode>modes{{"legacy",&p0,false,0,0},{"stream",&p1,false,0,0}};
        if(w.typ==13&&T<=3){modes.push_back({"stream-g2",&p1,false,2,0});if(T==1)modes.push_back({"stream-g4",&p1,false,4,0});}
        if(w.typ==14&&T<=3)modes.push_back({"stream-g2",&p1,false,0,2});
        if(T==3||T==5){modes.push_back({"legacy-split",&p0,true,0,0});modes.push_back({"stream-split",&p1,true,0,0});}
        if(pc)modes.push_back({"corr-prepared",pc.get(),false,0,0});
        auto set=[&](const Mode&m){if(m.p->stream){m.p->stream->q5_group_hint=m.g5;m.p->stream->q6_group_hint=m.g6;}};
        for(auto&m:modes){
            set(m);evaluate(*m.p,a.data(),T,rows,y.data(),m.split);
            size_t diff=0;float mx=0;for(size_t i=0;i<y.size();i++){diff+=memcmp(ref.data()+i,y.data()+i,4)!=0;mx=std::max(mx,std::abs(ref[i]-y[i]));}
            printf("shape_parity shape=%s width=%d mode=%s mismatches=%zu max_abs=%.9g\n",s.name.c_str(),T,m.name,diff,mx);
            if(diff)return 3;
        }
        // Matched, alternating order to reduce VM/scheduling drift.
        // Repetitions use a warmed single actual matrix, not DRAM model stream.
        double t=wall_s();for(int i=0;i<5;i++)evaluate(p0,a.data(),T,rows,y.data(),false);
        double one=(wall_s()-t)/5;int reps=std::max(12,std::min(128,(int)(.025/std::max(one,1e-5))));
        for(int rep=0;rep<4;rep++){
            for(int jj=0;jj<(int)modes.size();jj++){
                int j=(rep%2)?(int)modes.size()-1-jj:jj;auto&m=modes[j];set(m);
                double st=wall_s(),cs=cpu_s();float checksum=0;
                for(int k=0;k<reps;k++){evaluate(*m.p,a.data(),T,rows,y.data(),m.split);checksum+=y[0]+y.back();}
                double sec=wall_s()-st,cpu=cpu_s()-cs;
                printf("shape_run shape=%s width=%d trial=%d mode=%s reps=%d wall_s=%.9f cpu_s=%.9f per_call_wall_s=%.9f per_call_cpu_s=%.9f checksum=%.9g\n",s.name.c_str(),T,rep,m.name,reps,sec,cpu,sec/reps,cpu/reps,checksum);fflush(stdout);
            }
        }
    }
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
