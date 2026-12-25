#!/usr/bin/env python3
"""Build am-synth for a 30s differential experiment; never edit the upstream checkout.
Requires the pinned CPU build plus libyyjson, source recipe and pre-built GGML CPU shared libraries.
python build.py UPSTREAM_CHECKOUT AUDIO_ON_DOTS_CHECKOUT NEW_DISPOSABLE_DIRECTORY
"""
import argparse, hashlib, json, os, re, subprocess as sp, sys, pathlib, shutil, tarfile, io
from pathlib import Path
cli=argparse.ArgumentParser(description=__doc__)
for arg in ('up','repo','work'): cli.add_argument(arg,type=lambda p:Path(p).resolve())
cli.add_argument('--dit-kernel-dir',type=Path,help='exact-verified candidate source headers/native.cpp only, never sparse binaries or data')
cli.add_argument('--lm-kernel-dir',type=Path,help='experimental native LM; compile a separate TU, use matched GGUF+sidecar ONLY')
args=cli.parse_args()
up,repo,w=args.up,args.repo,args.work
pin='53bc029db12cd8568658e71c077afa3a62274df2'
assert sp.check_output(['git','-C',up,'rev-parse','HEAD'],text=True).strip()==pin
assert sp.check_output(['git','-C',up/'ggml','rev-parse','HEAD'],text=True).strip()=='9b044a1dabb929ba14444fab3fdff5ddebe067ee'
w.mkdir(parents=True,exist_ok=True)
if any(w.iterdir()): raise SystemExit('build dir must be empty')
data=sp.check_output(['git','-C',up,'archive','HEAD','src','tools/am-synth.cpp','CMakeLists.txt'])
with tarfile.open(fileobj=io.BytesIO(data)) as tf: tf.extractall(w,filter='data')
src=w/'src'
# Bounded worker count matches the archived original run.
def patch(path,old,new):
    s=path.read_text();assert s.count(old)==1,(path,old)
    path.write_text(s.replace(old,new))
patch(src/'backend.h','static int backend_cpu_n_threads(void) {','''static int backend_cpu_n_threads(void) {
    if (const char *v = std::getenv("AM_CPU_THREADS")) {
        const int n = std::atoi(v);
        if (n > 0 && n <= 64) return n;
    }''')
recipe=repo/'ace-music/pipeline'
sp.run(['patch','--batch','--fuzz=0','-p1','-i',str(recipe/'latent-only.patch')],cwd=w,check=True)
sp.run([sys.executable,recipe/'dit-ultra/integration/apply.py',w],check=True)
# Allow a verified alternative graph from the same family without changing app/solver arithmetic.
if args.dit_kernel_dir:
    root_kernel=args.dit_kernel_dir.resolve()
    # Select transitive quoted includes of native.cpp (not unrelated experiment headers).
    paths=[root_kernel/'native.cpp'];seen=set()
    while paths:
        f=paths.pop()
        if f in seen:continue
        if f.parent!=root_kernel or f.resolve().parent!=root_kernel or not f.is_file():raise RuntimeError('missing or out-of-tree native source')
        seen.add(f);shutil.copyfile(f,src/'native'/f.name)
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"',f.read_text(),flags=re.M):
            if name!=Path(name).name:raise RuntimeError('unexpected include path')
            paths.append(root_kernel/name)
# Clock-only instrumentation inside the original stage timing region. No per-token probes.
shutil.copyfile(Path(__file__).with_name('guest-stage.h'),src/'guest-stage.h')
for name,anchor,fmt,stage in [
    ('generate.h','    Timer              timer;','    fprintf(stderr, "[LM] %s: %zu tokens over','label'),
    ('dit-sample.h','    Timer        timer;','    fprintf(stderr, "[DiT] Generated: T=','"DiT"')]:
    path=src/name
    s='#include <time.h>\n#include "guest-stage.h"\n'+path.read_text();path.write_text(s)
    patch(path,anchor,anchor+'\n    auto ace_guest0=ace_guest_snap(); timespec ace_probe0{},ace_probe1{}; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ace_probe0);')
    patch(path,fmt,'''    clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ace_probe1);
    ace_guest_delta('''+stage+''',ace_guest0);
    fprintf(stderr,"[E2E stage] %s wall_s=%.6f cpu_s=%.6f\\n",'''+stage+''', timer.ms()/1000., double(ace_probe1.tv_sec-ace_probe0.tv_sec)+double(ace_probe1.tv_nsec-ace_probe0.tv_nsec)/1e9);
'''+fmt)
sp.run([sys.executable,Path(__file__).with_name('lm-instrument.py'),w],check=True)
if args.lm_kernel_dir: sp.run([sys.executable,Path(__file__).with_name('lm-overlay.py'),w],check=True)
build=up/'build'; cc=os.environ.get('CXX','g++')
def run(args): sp.run(list(map(str,[cc]+args)),check=True)
obj=w/'bridge.o'
run(['-O3','-march=native','-std=gnu++17','-fopenmp','-c',src/'dit-ultra-bridge.cpp','-o',obj])
# With a new verified exact native graph ONLY replace copied native sources before compile.
objects=[obj]
if args.lm_kernel_dir:
    lm_obj=w/'lm-bridge.o'
    run(['-O3','-march=native','-std=gnu++17','-fopenmp','-I'+str(args.lm_kernel_dir.resolve()),'-c',src/'lm-bridge.cpp','-o',lm_obj])
    objects.append(lm_obj)
defs=['-DACE_DIT_ULTRA','-DGGML_BACKEND_SHARED','-DGGML_MAX_NAME=128','-DGGML_SHARED','-DGGML_USE_CPU','-D_FORTIFY_SOURCE=2']
includes=[src,up,build,up/'vendor/yyjson',up/'ggml/include']
run(['-O3','-DNDEBUG','-std=gnu++17',*defs,*['-I'+str(i) for i in includes],w/'tools/am-synth.cpp',src/'request.cpp',src/'model-store.cpp',*objects,build/'libyyjson.a','-L'+str(build),'-Wl,-rpath,'+str(build),'-lggml','-lggml-cpu','-lggml-base','-lgomp','-pthread','-o',w/'am-synth'])

files=sorted(x for x in (src/'native').glob('*') if x.is_file() and x.suffix in {'.cpp','.h','.hpp'})
(w/'build-info.json').write_text(json.dumps({'upstream':pin,'compiler':sp.check_output([cc,'-dumpfullversion'],text=True).strip(),'app':'-O3 -DNDEBUG -std=gnu++17 (no -march=native)','bridge':'-O3 -march=native -std=gnu++17 -fopenmp','lm_sources':({x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(args.lm_kernel_dir.glob('*.h'))} if args.lm_kernel_dir else None),'graph_sources':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}},indent=2)+'\n')
