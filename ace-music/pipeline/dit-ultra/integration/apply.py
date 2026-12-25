#!/usr/bin/env python3
"""Apply small optional CPU DiT adapter to a disposable acemusic.cpp checkout.
Usage: python apply.py /path/to/copied/acemusic-cpp
The checkout must match pinned source; replaces exact snippets, never touches LM/VAE.
"""
import shutil,sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
src=root/'src'
assert (src/'dit.h').is_file()
def edit(p,replacements):
    p=Path(p);s=p.read_text()
    for a,b in replacements:
        if s.count(a)!=1: raise RuntimeError(f'{p}: expected one match {a[:80]!r}, got {s.count(a)}')
        s=s.replace(a,b,1)
    p.write_text(s)
load='''#ifdef ACE_DIT_ULTRA
    m->native = nullptr;
    if (const char *index = std::getenv("AM_DIT_NATIVE_INDEX")) {
        // Explicit opt-in. AVX512-VNNI/BF16 code is compiled for the local x86 host.
        // Reject a stale sidecar or unsupported model geometry before touching native state.
        bool selected_cpu = !g_backend_device || !strcmp(g_backend_device, "CPU");
        bool supported_cpu = false;
#if defined(__x86_64__) && defined(__GNUC__)
        __builtin_cpu_init();
        supported_cpu = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
                        __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bf16");
#endif
        if (selected_cpu && supported_cpu && ace_ultra_index_ok(gf, index)) {
            m->native = ace_ultra_create(path,index,backend_cpu_n_threads());
        }
        if (m->native) {
            m->target_w = ggml_get_tensor(gf.meta, "model.target_proj.weight");
            m->silence = (const float *) gf_get_data(gf, "silence_latents");
            m->silence_rows = (int) ggml_get_tensor(gf.meta, "silence_latents")->ne[1];
            if (!langid_load(&m->langid, gf)) {
                ace_ultra_destroy(m->native);
                m->native = nullptr;
                gf_close(&m->gf);
                return false;
            }
            m->graph_ctx = nullptr;
            m->graph_T = 0;
            fprintf(stderr,"[DiT Ultra] Native CPU backend, %d workers; original GGUF quantities, F32 activations.\\n",
                    backend_cpu_n_threads());
            return true;
        }
        fprintf(stderr,"[DiT Ultra] Unsupported configuration/index or device; falling back to GGML.\\n");
    }
#endif

'''
edit(src/'dit.h',[
('#include "yyjson.h"','#include "yyjson.h"\n#ifdef ACE_DIT_ULTRA\n#include "dit-ultra-bridge.h"\n#include "dit-ultra-index.h"\n#endif'),
('struct DiT {','struct DiT {\n#ifdef ACE_DIT_ULTRA\n    AceNativeDiT *native = nullptr;\n#endif'),
('    BackendPair bp = backend_init("DiT", BACKEND_LANE_AUDIO);',load+'    BackendPair bp = backend_init("DiT", BACKEND_LANE_AUDIO);'),
('    return dit_encode_text(m, m->prompt, "prompt_encoder.embed_tokens.weight", ids, n, hidden);',
 '#ifdef ACE_DIT_ULTRA\n    if (m->native) return ace_ultra_encode(m->native,false,ids,n,hidden);\n#endif\n    return dit_encode_text(m, m->prompt, "prompt_encoder.embed_tokens.weight", ids, n, hidden);'),
('    return dit_encode_text(m, m->lyric, "lyrics_encoder.embed_tokens.weight", ids, n, hidden);',
 '#ifdef ACE_DIT_ULTRA\n    if (m->native) return ace_ultra_encode(m->native,true,ids,n,hidden);\n#endif\n    return dit_encode_text(m, m->lyric, "lyrics_encoder.embed_tokens.weight", ids, n, hidden);'),
('    const int S = P + L + 2 + T;\n    if (m->graph_T', '#ifdef ACE_DIT_ULTRA\n    if (m->native) return ace_ultra_window(m->native,prompt,P,lyric,L,source,codes,mask,T);\n#endif\n    const int S = P + L + 2 + T;\n    if (m->graph_T'),
('static void dit_velocity(DiT * m, const float * value, float time, float * velocity) {',
 'static bool dit_velocity(DiT * m, const float * value, float time, float * velocity) {\n#ifdef ACE_DIT_ULTRA\n    if (m->native) return ace_ultra_velocity(m->native,value,time,velocity);\n#endif'),
('    ggml_backend_tensor_get(m->graph_velocity, velocity, 0, ggml_nbytes(m->graph_velocity));\n}',
 '    ggml_backend_tensor_get(m->graph_velocity, velocity, 0, ggml_nbytes(m->graph_velocity));\n    return true;\n}'),
('static void dit_free(DiT * m) {','static void dit_free(DiT * m) {\n#ifdef ACE_DIT_ULTRA\n    if (m->native) {\n        ace_ultra_destroy(m->native);\n        m->native = nullptr;\n        gf_close(&m->gf);\n        return;\n    }\n#endif')])
# Preserve every arithmetic operation and time grid; only add boolean failure propagation.
edit(src/'dit-sample.h',[
('        dit_velocity(m, value.data(), b, out);','        return dit_velocity(m, value.data(), b, out);'),
('        predict(x0, eps, time, history[0].data());','        if (!predict(x0, eps, time, history[0].data())) return false;'),
('            predict(midpoint[0], midpoint[1], time - step / 2, increment.data());',
 '            if (!predict(midpoint[0], midpoint[1], time - step / 2, increment.data())) return false;')])
for p in ('dit-ultra-bridge.h','dit-ultra-bridge.cpp','dit-ultra-index.h','expected-config.hpp'):
    shutil.copyfile(here/p,src/p)
shutil.copytree(here/'native',src/'native',dirs_exist_ok=True)
if (root/'CMakeLists.txt').exists():
    edit(root/'CMakeLists.txt', [('link_ggml_backends(am-server)', '''link_ggml_backends(am-server)

# Optional local x86-64 AVX512-VNNI/BF16 native DiT overlay
option(ACE_DIT_ULTRA "Build the optional native CPU DiT backend" OFF)
if(ACE_DIT_ULTRA)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(FATAL_ERROR "ACE_DIT_ULTRA currently requires Linux x86-64 and GCC")
    endif()
    find_package(OpenMP REQUIRED)
    add_library(ace-dit-ultra STATIC src/dit-ultra-bridge.cpp)
    target_compile_options(ace-dit-ultra PRIVATE -O3 -march=native)
    target_link_libraries(ace-dit-ultra PUBLIC OpenMP::OpenMP_CXX)
    foreach(target am-synth am-server)
        target_compile_definitions(${target} PRIVATE ACE_DIT_ULTRA)
        target_link_libraries(${target} PRIVATE ace-dit-ultra)
    endforeach()
endif()''')])
print(f'Adapter installed in {root}; original checkout unchanged if this is a disposable copy.')
