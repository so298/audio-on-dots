#include "pipeline.h"
#include <fstream>
#include <stdexcept>
int main(int argc,char**argv){
    if(argc!=4){
        fprintf(stderr,"usage: dit-replay model.gguf existing-replay.json latent.f32\n");
        return 2;
    }
    try{
        Timer total;
        AceRequest r{};
        if(!request_parse(&r,argv[2])||r.music_tokens.empty()||r.streaming||
           r.lm_batch_size!=1||r.synth_batch_size!=1||!r.source_tokens.empty()){
            fprintf(stderr,"Replay requires pre-existing codes, one song/variation, whole mode.\n");return 2;
        }
        AcePipeline p{};
        // Deliberately no LM loaded; reject conditions that would require rewriting the plan.
        LMJob job;
        DiTSampler sampler;
        int steps;
        if(!pipeline_validate(&p,r,&sampler,&steps)||!pipeline_job(r,&job))return 2;
        LMPlan given;
        given.bpm=job.bpm;given.keyscale=job.keyscale;given.timesignature=job.timesignature;given.language=job.language;
        std::string forced;
        if(!job.plan.empty()&&lm_plan_force(job.plan,given,&forced)){
            fprintf(stderr,"Replay needs fixed original conditions; no language-model rewrites.\n");return 2;
        }
        std::vector<LMSong> songs;
        if(!pipeline_songs(&p,r,job,LMStagesWatch{},&songs)||songs.size()!=1)return 2;
        Timer load;
        p.store=store_create(EVICT_NEVER);p.dit_path=argv[1];
        DiT*dit=require_dit(&p);
        if(!dit){store_free(p.store);return 3;}
        const auto*tok=store_bpe(p.store,p.dit_path.c_str());
        if(!tok){store_free(p.store);return 3;}
        fprintf(stderr,"[Replay] Load/tokenizer %.0f ms; T=%zu steps=%d sampler=%s seed=%llu\n",
            load.ms(),songs[0].codes.size(),steps,r.sampler.c_str(),(unsigned long long)r.seed);
        RenderConditions c;
        Timer encode;
        if(!render_conditions(dit,tok,songs[0].condition,&c)){store_free(p.store);return 4;}
        fprintf(stderr,"[Replay] Encode %.0f ms P=%d L=%d\n",encode.ms(),c.P,c.L);
        RenderStream s;
        RenderParams params{(uint64_t)r.seed,steps,sampler,r.redo};
        Timer solve;
        if(!render_whole(dit,c,songs[0].codes.data(),(int)songs[0].codes.size(),params,&s)){
            store_free(p.store);return 5;
        }
        fprintf(stderr,"[Replay] Solve %.0f ms; latent elements=%zu\n",solve.ms(),s.latent.size());
        std::ofstream f(argv[3],std::ios::binary);f.write((const char*)s.latent.data(),s.latent.size()*sizeof(float));f.close();
        fprintf(stderr,"[Replay] Total before free %.0f ms\n",total.ms());
        store_release(p.store,dit);store_free(p.store);
        return f?0:6;
    }catch(const std::exception&e){fprintf(stderr,"[Replay] failed: %s\n",e.what());return 7;}
}
