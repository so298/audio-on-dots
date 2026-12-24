"""Run one real-latent decode. Requires caller's decoder GGUF, latent and built runtime."""
import argparse, os, subprocess, resource, time, pathlib, json
p=argparse.ArgumentParser()
for a,d in [('tree','../acemusic-cpp'),('latent','../acemusic-cpp/specialized-8s-4steps-64-16.wav.latent.f32'),('model','../acemusic-cpp/models/ACE-Music-V1-Flash-decoder-F32.gguf'),('out','result.wav')]:p.add_argument('--'+a,default=d)
p.add_argument('--mode',choices=['f32','bf16','baseline'],required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--tile',type=int,default=200)
a=p.parse_args(); h=pathlib.Path(__file__).parent.resolve();env=os.environ.copy();env.update(LD_LIBRARY_PATH=os.pathsep.join(x for x in (str(h/'build'),env.get('LD_LIBRARY_PATH')) if x),ACE_PROFILE='1',AM_CPU_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',ACE_SIMD=a.mode)
cmd=[str(pathlib.Path(a.tree,'build/neural-codec')),'--decoder',a.model,'--decode','-i',a.latent,'--device','CPU','--vae-chunk',str(a.tile),'--format','wav16','-o',a.out]
t=time.monotonic();r=subprocess.run(cmd,env=env);print(json.dumps(dict(status=r.returncode,wall_s=time.monotonic()-t,rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),flush=True);raise SystemExit(r.returncode)
