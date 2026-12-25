// Real proposal + verification + rejection/commit on held-out fixture contexts.
// No free-running music generation; sampled tokens are private transient state.
#include "draft_native.h"
#include <sys/resource.h>
#include <iomanip>
using namespace ace_native;
constexpr int ROW0=Draft::ROW0,ROWS=Draft::ROWS,FIRST=248077,EOS=248044,IM_END=248046;
using Prob=std::vector<double>;
static bool allowed(int id){return id>=FIRST||id==EOS||id==IM_END;}
static Prob probs(const float*x,const std::vector<int>&history,float temperature=1.f){
    std::vector<std::pair<float,int>>a;a.reserve(ROWS);
    for(int i=0;i<ROWS;i++)if(allowed(i+ROW0))a.emplace_back(x[i],i);
    // ACE release music recipe: temp=1, top_k=100, top_p=.95,
    // frequency-scaled repetition penalty 1.2 over last 50 stage tokens.
    std::map<int,int> counts;
    for(size_t i=history.size()>50?history.size()-50:0;i<history.size();i++)if(allowed(history[i]))counts[history[i]-ROW0]++;
    for(auto&v:a){auto it=counts.find(v.second);if(it!=counts.end()){
        float alpha=(float)pow(1.2,(double)it->second);v.first=v.first<0?v.first*alpha:v.first/alpha;
    }}
    float mx=-INFINITY;for(auto& v:a){v.first/=temperature;mx=std::max(mx,v.first);}
    double sum=0;for(auto v:a)sum+=exp((double)(v.first-mx));
    const int k=std::min(100,(int)a.size());
    std::partial_sort(a.begin(),a.begin()+k,a.end(),[](const auto&x,const auto&y){return x.first>y.first||(x.first==y.first&&x.second<y.second);});
    Prob p(ROWS);double before=0,total=0;
    for(int j=0;j<k;j++){
        if(j&&before>=.95)break;
        double v=exp((double)(a[j].first-mx));
        p[a[j].second]=v;before+=v/sum;total+=v;
    }
    if(!(total>0))throw std::runtime_error("bad probability");
    for(auto&v:p)v/=total;
    return p;
}
static int argmax(const Prob&p){return std::max_element(p.begin(),p.end())-p.begin();}
static double uniform(std::mt19937_64&rng){return std::generate_canonical<double,53>(rng);}
static int draw(const Prob&p,std::mt19937_64&rng){
    double u=uniform(rng),sum=0;int last=-1;
    for(int i=0;i<(int)p.size();i++)if(p[i]>0){last=i;sum+=p[i];if(u<sum)return i;}
    if(last<0)throw std::runtime_error("zero mass");return last;
}
static int correction(const Prob&p,const Prob&q,std::mt19937_64&rng){
    Prob r(p.size());double sum=0;
    for(size_t i=0;i<p.size();i++)sum+=(r[i]=std::max(p[i]-q[i],0.));
    if(!(sum>0))throw std::runtime_error("empty correction at rejection");
    for(auto&v:r)v/=sum;return draw(r,rng);
}
static double process_cpu_s(){struct timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float maxerr(const float*a,const float*b,size_t n){float e=0;for(size_t i=0;i<n;i++)e=std::max(e,std::abs(a[i]-b[i]));return e;}
static void law_test(){
    // Exhaustive finite example: probability of output i equals
    // min(p_i,q_i)+(sum positive residual)*normalized residual_i.
    const Prob p{.13,.27,.49,.11},q{.55,.01,.44,0.};
    double m=0,rej=0,res=0;
    for(size_t i=0;i<p.size();i++){rej+=q[i]-std::min(p[i],q[i]);res+=std::max(0.,p[i]-q[i]);}
    for(size_t i=0;i<p.size();i++)m=std::max(m,std::abs(p[i]-(std::min(p[i],q[i])+rej*std::max(0.,p[i]-q[i])/res)));
    if(m>1e-15)throw std::runtime_error("rejection law");
    fprintf(stderr,"rejection_law_max_abs=%.17g\n",m);
}
int main(int argc,char**argv){try{
    if(argc!=12){fprintf(stderr,"usage: draft-audit TARGET INDEX DRAFT INDEX IDS PREFILL COUNT ROUNDS STRIDE seed MODE\nMODE=greedy|sample\nACE Music https://acemusic.ai\n");return 2;}
    law_test();
    Bank bank(argv[1],argv[2]),db(argv[3],argv[4]);NativeLM lm(bank);
    double packstart=clock_s();Draft draft(lm,db);
    fprintf(stderr,"draft_quant_bits=%d group=%d markov_bits=%d fc_bits=%d attn_bits=%d mlp_bits=%d grouped=%d packed_bytes=%zu draft_pack_s=%.6f draft_init_s=%.6f\n",
        draft.quant.bits,draft.quant.g,draft.quant.markov_bits,draft.quant.fc_bits,draft.quant.attn_bits,draft.quant.mlp_bits,draft.quant.grouped,draft.quant.packed_bytes,draft.quant.pack_seconds,clock_s()-packstart);
    std::ifstream f(argv[5],std::ios::binary|std::ios::ate);size_t len=f.tellg()/4;std::vector<int32_t>ids(len);f.seekg(0);f.read((char*)ids.data(),len*4);if(!f)throw std::runtime_error("fixture");
    int P=atoi(argv[6]),K=atoi(argv[7]),rounds=atoi(argv[8]),stride=atoi(argv[9]);
    std::mt19937_64 rng(strtoull(argv[10],nullptr,10));std::string mode=argv[11];
    bool greedy=mode=="greedy";
    const char* temp=getenv("DRAFT_TEMP");float qtemp=temp?atof(temp):1.f;
    if(qtemp<.2f||qtemp>3.f)throw std::runtime_error("draft proposal temperature range");
    const bool scan=getenv("DRAFT_TEMP_SCAN");
    const std::array<float,7> temps{.65f,.8f,.9f,1.f,1.1f,1.25f,1.5f};
    std::array<double,7> sumoverlap{};
    fprintf(stderr,"draft_temperature=%.6g temp_scan=%d\n",qtemp,(int)scan);
    if(!greedy&&mode!="sample")throw std::runtime_error("mode");
    if(P<1||K<1||K>8||rounds<1||stride<1||(size_t)(P+rounds*stride)>len)throw std::runtime_error("range");
    Cache base(lm.layout.size());Mat taps;VerifySnapshots snap;
    double t=clock_s();lm.forward(ids.data(),P,{&base},ROW0,ROWS,false,&taps);
    double prefill=clock_s()-t;t=clock_s();draft.append(taps,P);double prefill_draft=clock_s()-t;
    fprintf(stderr,"mode=%s target_prefill_s=%.6f draft_prefill_s=%.6f count=%d rounds=%d stride=%d threads=%d\n",mode.c_str(),prefill,prefill_draft,K,rounds,stride,omp_get_max_threads());
    puts("offset,proposed,accepted,emitted,proposal_s,block_s,trunk_s,head_s,markov_and_draw_s,verification_s,sample_s,rollback_s,append_s,copy_s,fixture_update_s,proposal_cpu_s,verification_cpu_s,append_cpu_s,round_cpu_s,prob_overlap_first,greedy_first_match");
    int all_a=0;double all_s=0,all_copy=0,all_update=0,first_overlap=0;int first_match=0;bool checked_rejection=false;
    for(int r=0;r<rounds;r++){
        int pos=P+r*stride;int anchor=ids[pos];
        if(draft.context!=pos||base.pos!=pos)throw std::runtime_error("context mismatch");
        std::vector<int>hist(ids.begin()+std::max(P,pos-49),ids.begin()+pos+1);
        double cpu=process_cpu_s();t=clock_s();auto block=draft.block(anchor,K);double block_s=clock_s()-t;
        std::vector<Prob>qs;std::vector<int32_t>verify{anchor};int prev=anchor;
        for(int j=0;j<K;j++){
            draft.markov(block.at(j),prev);qs.push_back(probs(block.at(j),hist,qtemp));
            int row=greedy?argmax(qs.back()):draw(qs.back(),rng);
            prev=row+ROW0;verify.push_back(prev);hist.push_back(prev);
        }
        double proposal=clock_s()-t,proposal_cpu=process_cpu_s()-cpu;t=clock_s();Cache trial=base;double copy=clock_s()-t;
        cpu=process_cpu_s();t=clock_s();Mat ataps;auto target=lm.forward(verify.data(),K+1,{&trial},ROW0,ROWS,true,&ataps,&snap);
        double verification=clock_s()-t,verification_cpu=process_cpu_s()-cpu;cpu=process_cpu_s();t=clock_s();
        hist.assign(ids.begin()+std::max(P,pos-49),ids.begin()+pos+1);
        int accepted=0,next=-1;double overlap=0;bool match=false;Prob target_first;
        for(int j=0;j<=K;j++){
            Prob p=probs(target.at(j),hist);
            if(j==0){for(int i=0;i<ROWS;i++)overlap+=std::min(p[i],qs[0][i]);match=argmax(p)==argmax(qs[0]);if(scan)target_first=p;}
            if(j==K){next=greedy?argmax(p):draw(p,rng);break;}
            int proposal=verify[j+1]-ROW0;
            bool accept=greedy?proposal==argmax(p):uniform(rng)<std::min(1.,p[proposal]/qs[j][proposal]);
            if(!accept){next=greedy?argmax(p):correction(p,qs[j],rng);break;}
            accepted++;hist.push_back(verify[j+1]);
        }
        if(next<0)throw std::runtime_error("no next token");
        double sample=clock_s()-t,sample_cpu=process_cpu_s()-cpu;
        // Diagnostic only, outside timed stages: q varies, target p fixed.
        if(scan){
            auto firsthist=std::vector<int>(ids.begin()+std::max(P,pos-49),ids.begin()+pos+1);
            for(size_t a=0;a<temps.size();a++){
                auto q=probs(block.at(0),firsthist,temps[a]);double ov=0;
                for(int i=0;i<ROWS;i++)ov+=std::min(target_first[i],q[i]);sumoverlap[a]+=ov;
            }
        }
        bool do_check=getenv("AUDIT_CHECK")&&(r==0||(!checked_rejection&&accepted<K));
        if(do_check&&accepted<K)checked_rejection=true;
        if(do_check){
            Cache seq=base;float le=0,te=0;
            for(int j=0;j<=K;j++){
                Mat st;auto z=lm.forward(&verify[j],1,{&seq},ROW0,ROWS,true,&st);
                le=std::max(le,maxerr(z.at(0),target.at(j),ROWS));
                te=std::max(te,maxerr(st.at(0),ataps.at(j),5*2048));
            }
            fprintf(stderr,"actual_branch_batch_max_logit_abs=%.9g max_tap_abs=%.9g\n",le,te);if(le!=0||te!=0)throw std::runtime_error("target batch parity");
        }
        cpu=process_cpu_s();t=clock_s();snap.keep(trial,accepted+1);double rollback=clock_s()-t,rollback_cpu=process_cpu_s()-cpu;
        if(do_check){
            Cache seq=base,cut=trial;
            for(int j=0;j<=accepted;j++)lm.forward(&verify[j],1,{&seq},ROW0,ROWS);
            int32_t tok=next+ROW0;auto a=lm.forward(&tok,1,{&cut},ROW0,ROWS),b=lm.forward(&tok,1,{&seq},ROW0,ROWS);
            float err=maxerr(a.at(0),b.at(0),ROWS);fprintf(stderr,"actual_branch_rejection_next_logit_max_abs=%.9g accepted=%d\n",err,accepted);if(err!=0)throw std::runtime_error("rollback parity");
        }
        cpu=process_cpu_s();t=clock_s();draft.append(ataps,accepted+1);double append=clock_s()-t,append_cpu=process_cpu_s()-cpu;
        // Verify rollback cache positions; restore the draft and advance ONLY
        // through the existing fixture. No generated sequence is emitted.
        if(trial.pos!=pos+accepted+1||draft.context!=trial.pos)throw std::runtime_error("commit mismatch");
        draft.truncate(pos);
        t=clock_s();lm.forward(ids.data()+pos,stride,{&base},ROW0,ROWS,false,&taps);draft.append(taps,stride);
        double update=clock_s()-t;
        printf("%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%d\n",pos-P,K,accepted,accepted+1,proposal,block_s,draft.last_trunk_s,draft.last_head_s,proposal-block_s,verification,sample,rollback,append,copy,update,proposal_cpu,verification_cpu,append_cpu,proposal_cpu+verification_cpu+sample_cpu+rollback_cpu+append_cpu,overlap,match);fflush(stdout);
        all_a+=accepted;all_s+=proposal+verification+sample+rollback+append;all_copy+=copy;all_update+=update;first_overlap+=overlap;first_match+=match;
    }
    if(scan)for(size_t a=0;a<temps.size();a++)fprintf(stderr,"temp_scan qtemp=%.3f first_overlap=%.9f\n",temps[a],sumoverlap[a]/rounds);
    struct rusage ru{};getrusage(RUSAGE_SELF,&ru);
    fprintf(stderr,"actual_heldout_proposals=1 mode=%s proposed=%d accepted=%d emitted_equiv=%d first_overlap=%.6f first_greedy_matches=%d effective_tok_s=%.6f actual_round_compute_s=%.6f extra_audit_copy_s=%.6f fixture_update_s=%.6f peak_rss_kib=%ld\n",mode.c_str(),K*rounds,all_a,all_a+rounds,first_overlap/rounds,first_match,(all_a+rounds)/all_s,all_s,all_copy,all_update,ru.ru_maxrss);
    return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}}
