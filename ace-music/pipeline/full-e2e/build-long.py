#!/usr/bin/env python3
"""Add timing-only window/partition probes to frozen sources of the verified 30s paths.
Build under the cooperative benchmark lock. No private fixtures or model data copied.
Input APP_TREE must already have been built by build.py with the ultra2 kernel source.
VAE_EXACT and VAE_F4 must be the unchanged verified arena-v2 and F4 cap2048 source trees.
DNNL_INCLUDE and DNNL_LIB are optional paths for the usual native-fast compilation.
"""
import argparse, os, re, shutil, subprocess as sp, hashlib, json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for n in ('app_tree','up','vae_exact','vae_f4','work'):p.add_argument(n,type=lambda x:Path(x).resolve())
p.add_argument('--app-only',action='store_true',help='build only windowed latent app, no decoder copies; optional strict DiT replay guard')
a=p.parse_args()
w=a.work
w.mkdir(parents=True,exist_ok=False)
cc=os.environ.get('CXX','g++')
def run(v, **kw):return sp.run(list(map(str,v)),check=True,**kw)
def patch(f, old,new):
 s=f.read_text();assert s.count(old)==1, f.name
 f.write_text(s.replace(old,new))
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def tree_hashes(d):
 return {str(f.relative_to(d)):sha(f) for f in sorted(d.rglob('*')) if f.is_file() and f.suffix in {'.h','.hpp','.cpp'}}
out=w/'app';out.mkdir()
for d in ('tools','src'):shutil.copytree(a.app_tree/d,out/d)
shutil.copyfile(a.app_tree/'bridge.o',out/'bridge.o')
src=out/'src';cli=out/'tools/am-synth.cpp'
shutil.copyfile(Path(__file__).with_name('guest-stage.h'),src/'guest-stage.h')
# Explicit experimental CLI only; original non-streaming mode remains unchanged.
patch(cli,'    bool              low_vram     = false;','    bool              low_vram     = false;\n    bool windowed_latents = false;')
patch(cli,'        } else if (!strcmp(argv[i], "--latent-only")) {','''        } else if (!strcmp(argv[i], "--windowed-latents")) {
            windowed_latents = true;
        } else if (!strcmp(argv[i], "--latent-only")) {''')
patch(cli,'    if (params.latent_only && (!low_vram || !latent_path || !r.music || r.streaming || source_path || params.dump_dir)) {','''    if (windowed_latents && !params.latent_only) {
        fprintf(stderr, "windowed-latents requires latent-only\\n");
        return 1;
    }
    if (windowed_latents) {
        r.streaming = true;
        fprintf(stderr, "[Long] strict-offload windowed latents, external tiled decoder\\n");
    }
    if (params.latent_only && (!low_vram || !latent_path || !r.music || (r.streaming && !windowed_latents) || source_path || params.dump_dir)) {''')
# Pipeline guard previously rejected streaming even without a live sink. This
# narrow CLI forces low-vram/offload, and the no-sink/no-continuation restrictions stay.
patch(src/'pipeline.h','if (p->params.latent_only && (resident || r.streaming || continued || sink || p->dumper.enabled))',
      'if (p->params.latent_only && (resident || continued || sink || p->dumper.enabled))')
if a.app_only:
    # Refuse a plan that would cause the replay-specific branch to call the LM.
    # The replay runner already requires complete pre-existing local plan/codes.
    patch(src/'pipeline.h','if (!job.plan.empty() && lm_plan_force(job.plan, given, &forced)) {',
          '''if (!job.plan.empty() && lm_plan_force(job.plan, given, &forced)) {
            if (getenv("AM_DIT_REPLAY_ONLY")) {
                fprintf(stderr, "DiT-only replay would require rewriting the plan; refused\\n");
                return false;
            }''')

# The base solver is untouched; log existing window bounds, exact redo count,
# wall timer and CPU time. RSS is the cumulative process high-water mark.
f=src/'render.h';f.write_text('#include <sys/resource.h>\n#include "guest-stage.h"\n'+f.read_text())
patch(f,'    Timer        timer;\n    const int    C       = (int) dit->target_w->ne[0];','''    Timer        timer;
    const auto guest0=ace_guest_snap(); struct rusage ru0{}, ru1{};
    getrusage(RUSAGE_SELF,&ru0);
    const int    C       = (int) dit->target_w->ne[0];''')
patch(f,'    s->waiting.push_back(std::move(window));\n    return true;','''    getrusage(RUSAGE_SELF,&ru1);const auto guest1=ace_guest_snap();
    const double cpu=(ru1.ru_utime.tv_sec-ru0.ru_utime.tv_sec)+(ru1.ru_utime.tv_usec-ru0.ru_utime.tv_usec)*1e-6
                   +(ru1.ru_stime.tv_sec-ru0.ru_stime.tv_sec)+(ru1.ru_stime.tv_usec-ru0.ru_stime.tv_usec)*1e-6;
    fprintf(stderr,"[Long window] start=%d end=%d overlap=%d redo=%d wall_s=%.6f cpu_s=%.6f cumulative_peak_rss_kib=%ld guest_ticks=%llu steal_ticks=%llu\\n",start,end,overlap,redo,timer.ms()/1000.,cpu,ru1.ru_maxrss,guest1.total-guest0.total,guest1.steal-guest0.steal);
    s->waiting.push_back(std::move(window));
    return true;''')
build=a.up/'build'; defs=['-DACE_DIT_ULTRA','-DGGML_BACKEND_SHARED','-DGGML_MAX_NAME=128','-DGGML_SHARED','-DGGML_USE_CPU','-D_FORTIFY_SOURCE=2']
includes=[src,a.up,build,a.up/'vendor/yyjson',a.up/'ggml/include']
run([cc,'-O3','-DNDEBUG','-std=gnu++17',*defs,*['-I'+str(i) for i in includes],out/'tools/am-synth.cpp',src/'request.cpp',src/'model-store.cpp',out/'bridge.o',build/'libyyjson.a','-L'+str(build),'-Wl,-rpath,'+str(build),'-lggml','-lggml-cpu','-lggml-base','-lgomp','-pthread','-o',out/'am-synth'])
if a.app_only:
 (w/'build-info.json').write_text(json.dumps({'original_app_binary_sha256':sha(a.app_tree/'am-synth'),'bridge_object_sha256':sha(out/'bridge.o'),'app_sources':tree_hashes(out),'instrumented_app_sha256':sha(out/'am-synth'),'compiler':sp.check_output([cc,'-dumpfullversion'],text=True).strip(),'instrumentation':'window-only replay guard and timing, original solver unchanged'},indent=2)+'\n')
 raise SystemExit(0)
for label,source in [('exact',a.vae_exact),('f4',a.vae_f4)]:
 d=w/label;d.mkdir()
 for f in source.iterdir():
  if f.name=='vendor':shutil.copytree(f,d/f.name)
  elif f.is_file() and (f.suffix in {'.hpp','.h','.cpp'} or f.name=='Makefile'):shutil.copyfile(f,d/f.name)
 f=d/'native.cpp'
 shutil.copyfile(Path(__file__).with_name('guest-stage.h'),d/'guest-stage.h')
 f.write_text('#include "guest-stage.h"\n'+f.read_text())
 # Timing/logging only; keep exact previously verified convolution and ownership computations.
 patch(f,'        Tensor w(chunk, 1, x.c);','''        auto guest0=ace_guest_snap();double tick=now();struct rusage ru0{},ru1{};
        getrusage(RUSAGE_SELF,&ru0);
        Tensor w(chunk, 1, x.c);''')
 patch(f,'        owned = stable;\n    }\n    return pcm;','''        getrusage(RUSAGE_SELF,&ru1);const auto guest1=ace_guest_snap();
        const double cpu=(ru1.ru_utime.tv_sec-ru0.ru_utime.tv_sec)+(ru1.ru_utime.tv_usec-ru0.ru_utime.tv_usec)*1e-6
                       +(ru1.ru_stime.tv_sec-ru0.ru_stime.tv_sec)+(ru1.ru_stime.tv_usec-ru0.ru_stime.tv_usec)*1e-6;
        fprintf(stderr,"[Long partition] start=%d end=%d owned_start=%d owned_end=%d wall_s=%.6f cpu_s=%.6f cumulative_peak_rss_kib=%ld guest_ticks=%llu steal_ticks=%llu\\n",start,end,owned,stable,now()-tick,cpu,ru1.ru_maxrss,guest1.total-guest0.total,guest1.steal-guest0.steal);
        owned = stable;
    }
    return pcm;''')
 # Single-partition case for early EOS <= chunk; same decode computation.
 patch(f,'    if (x.t <= chunk)\n        return dec.decode(x);','''    if (x.t <= chunk) {
        const auto guest0=ace_guest_snap();double tick=now(); struct rusage ru0{},ru1{};
        getrusage(RUSAGE_SELF,&ru0);
        auto result=dec.decode(x);getrusage(RUSAGE_SELF,&ru1);
        const auto guest1=ace_guest_snap();
        const double cpu=(ru1.ru_utime.tv_sec-ru0.ru_utime.tv_sec)+(ru1.ru_utime.tv_usec-ru0.ru_utime.tv_usec)*1e-6
                       +(ru1.ru_stime.tv_sec-ru0.ru_stime.tv_sec)+(ru1.ru_stime.tv_usec-ru0.ru_stime.tv_usec)*1e-6;
        fprintf(stderr,"[Long partition] start=0 end=%d owned_start=0 owned_end=%d wall_s=%.6f cpu_s=%.6f cumulative_peak_rss_kib=%ld guest_ticks=%llu steal_ticks=%llu\\n",x.t,x.t,now()-tick,cpu,ru1.ru_maxrss,guest1.total-guest0.total,guest1.steal-guest0.steal);
        return result;
    }''')
 env=dict(os.environ)
 run(['make','native-fast'],cwd=d,env=env)
manifest={'original_app_binary_sha256':sha(a.app_tree/'am-synth'),'bridge_object_sha256':sha(out/'bridge.o'),'app_sources':tree_hashes(out),'instrumented_binaries':{k:sha(w/q) for k,q in [('app','app/am-synth'),('exact','exact/native-fast'),('f4','f4/native-fast')]},'vae_sources':{k:tree_hashes(w/k) for k in ('exact','f4')},'compiler':sp.check_output([cc,'-dumpfullversion'],text=True).strip(),'instrumentation':'timing+getrusage only; DiT windowed path enabled only via explicit flag; per-window RSS cumulative'}
(w/'build-info.json').write_text(json.dumps(manifest,indent=2)+'\n')
