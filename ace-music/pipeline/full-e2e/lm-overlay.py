#!/usr/bin/env python3
"""Optional portable orchestration only. Pinned x86 CPU + checked ACE GGUF sidecar; no audio-conditioned LM.
Called by build.py for a disposable copy; generic solver build is retained.
"""
from pathlib import Path
import sys,shutil
s=Path(sys.argv[1])/'src'
here=Path(__file__).resolve().parent
for filename in ('lm-bridge.cpp','lm-bridge.h'): shutil.copyfile(here/filename,s/filename)
def patch(name,a,b):
 p=s/name;t=p.read_text();assert t.count(a)==1,(name,a);p.write_text(t.replace(a,b))
name='lm.h'
patch(name,'#include "yyjson.h"','#include "yyjson.h"\n#include "lm-bridge.h"')
patch(name,'struct LMCache {','struct LMCache {\n    std::shared_ptr<E2ECache> native;')
patch(name,'struct LM {','struct LM {\n    std::shared_ptr<E2ELM> native;\n    size_t native_weight_bytes = 0;')
def inside(name,anchor,body):patch(name,anchor,anchor+'\n'+body)
inside(name,'static bool lm_load(LM * m, const char * path) {',r'''    if(const char *i=getenv("AM_NATIVE_LM_INDEX")) {
        if(!g_backend_device || strcmp(g_backend_device,"CPU") || !__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512bf16")) return false;
        try {
            m->native.reset(ace_e2e_lm_new(path,i,backend_cpu_n_threads(),m->layout,m->native_weight_bytes),ace_e2e_lm_free);
            m->prelude=8;m->core=8;m->depth=2;
            fprintf(stderr,"[LM-native] experimental separated CPU bridge; %d workers\n",backend_cpu_n_threads());
            return true;
        } catch(const std::exception&e) {fprintf(stderr,"[LM-native] init failed: %s\n",e.what());return false;}
    }''')
inside(name,'static bool lm_cache_alloc(const LM * m, LMCache * c, int n_sets, int max_seq) {',r'''    if(m->native) {
        try { *c={};c->n_sets=n_sets;c->max_seq=max_seq;c->pos.assign(n_sets,0);
            c->native.reset(ace_e2e_cache_new(m->native.get(),n_sets),ace_e2e_cache_free);return true; }
        catch(const std::exception&e){fprintf(stderr,"[LM-native] cache alloc failed: %s\n",e.what());return false;}
    }''')
inside(name,'static void lm_cache_reset(LMCache * c, int set) {','    if(c->native){ace_e2e_cache_reset(c->native.get(),set);c->pos.at(set)=0;return;}')
inside(name,'static void lm_cache_copy(LMCache * c, int src, int dst) {','    if(c->native){ace_e2e_cache_copy(c->native.get(),src,dst);c->pos.at(dst)=c->pos.at(src);return;}')
inside(name,'lm_eval(LM * m, LMCache * cache, const int32_t * ids, int T, int N, int set0, int row0, int rows, float * logits) {',r'''    if(m->native) {
        try {
            if(!cache->native || T<1 || N<1 || set0<0 || set0+N>cache->n_sets) return false;
            for(int i=0;i<N;i++) if(cache->pos[set0+i]+T>cache->max_seq) return false;
            if(!ace_e2e_lm_eval(m->native.get(),cache->native.get(),ids,T,N,set0,row0,rows,logits))return false;
            for(int i=0;i<N;i++)cache->pos[set0+i]+=T;
            return true;
        } catch(const std::exception&e){fprintf(stderr,"[LM-native] eval failed: %s\n",e.what());return false;}
    }''')
inside(name,'static void lm_free(LM * m) {','    if(m->native){m->native.reset();return;}')
patch('model-store.cpp','install_entry(s, k, m, bytes_of(m->wctx), "LM", del_lm);','install_entry(s, k, m, m->native ? (size_t)(m->native_weight_bytes * 2.5) : bytes_of(m->wctx), "LM", del_lm);')
inside('audio-tokenizer.h','                          std::vector<int> *   codes) {',r'''    if(lm->native){fprintf(stderr,"[LM-native] audio-conditioned input is unsupported; unset AM_NATIVE_LM_INDEX\n");return false;}''')
