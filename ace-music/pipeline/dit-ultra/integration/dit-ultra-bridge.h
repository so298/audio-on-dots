#pragma once
// Optional standalone CPU DiT adapter. The GGML-side model and sampler own
// all request semantics. This header deliberately exposes no GGML internals.
#include <cstdint>
struct AceNativeDiT;
AceNativeDiT * ace_ultra_create(const char *model, const char *index, int threads);
void ace_ultra_destroy(AceNativeDiT *m);
bool ace_ultra_encode(AceNativeDiT *m,bool lyric,const int32_t *ids,int n,float *hidden);
bool ace_ultra_window(AceNativeDiT *m,const float *prompt,int P,const float *lyric,int L,
                      const float *source,const int32_t *codes,const int32_t *mask,int T);
bool ace_ultra_velocity(AceNativeDiT *m,const float *x,float time,float *out);
