// Isolate the real model-driven text -> plan -> acoustic-code path, not teacher forcing.
// Reference is only accessed AFTER both generations have finished; no waveform is made.
#include "pipeline.h"
#include <cstdio>
int main(int argc, char** a) {
  if (argc != 6) {
    fprintf(stderr,"usage: lm-only lm.gguf dit.gguf decoder.gguf text-request.json prior-native-replay.json\n");
    return 2;
  }
  AceRequest r{};
  if (!backend_set_device("CPU") || !request_parse(&r,a[4]) || !r.music_tokens.empty() || !r.plan.empty()
      || !r.source_tokens.empty() || !r.score.empty() || r.abc || r.streaming || !r.music || r.lm_batch_size!=1 || r.synth_batch_size!=1) return 2;
  r.duration=30; r.lm_seed=42; r.seed=42; r.steps=15; request_resolve_seed(&r);
  AcePipeline p{}; AcePipelineParams params{}; params.max_batch=1;
  p.store=store_create(EVICT_STRICT);
  DiTSampler sampler; int steps=0; LMJob job; std::vector<LMSong> songs;
  bool ok=pipeline_configure(&p,a[1],a[2],a[3],params) && pipeline_validate(&p,r,&sampler,&steps)
    && pipeline_job(r,&job) && pipeline_songs(&p,r,job,LMStagesWatch{},&songs)
    && songs.size()==1 && songs[0].error.empty() && !songs[0].codes.empty();
  store_free(p.store);
  if (!ok) return 3;
  AceRequest ref{}; std::vector<int> expected;
  if (!request_parse(&ref,a[5]) || !pipeline_parse_tokens(ref.music_tokens,LM_MUSIC_CODES,&expected)) return 4;
  bool plan=(lm_plan_body(songs[0].plan)==ref.plan), ids=(expected==songs[0].codes);
  fprintf(stderr,"[Actual LM] sampled_codes=%zu reference_codes=%zu exact_plan=%d exact_codes=%d\n",
          songs[0].codes.size(),expected.size(),int(plan),int(ids));
  return plan && ids ? 0 : 5;
}
