#!/usr/bin/env python3
"""One actual free-generation LM-only run; pass this script to the shared VM monitor.
No fixture data is fed to the sampler. The C++ harness opens the replay only after generation.
"""
import argparse,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser()
for n in ('app','repo','upstream','native_index','reference'):p.add_argument(n,type=Path)
p.add_argument('mode',choices=['on','off','static','dynamic8'],help='on/off contrasts stream layout; static/dynamic8 keep stream ON and contrast projection scheduling (patched build only)');a=p.parse_args()
up=a.upstream.resolve();repo=a.repo.resolve();models=up/'models'
lm=models/'ACE-Music-V1-Flash-lm-Q5_K_M.gguf'
request=repo/'ace-music/benchmarks/smoke-request.json'
if request.read_bytes()!=(up/'smoke-request.json').read_bytes():raise SystemExit('request does not match fixture')
if subprocess.check_output([os.sys.executable,repo/'ace-music/lm/inspect.py',lm])!=a.native_index.read_bytes(): raise SystemExit('model index mismatch')
env={k:v for k,v in os.environ.items() if not k.startswith(('LM_','AM_','OMP_','NATIVE_','DIT_'))}
env.update(OMP_NUM_THREADS='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',AM_CPU_THREADS='8',AM_NATIVE_LM_INDEX=str(a.native_index.resolve()),LM_GROUPED='1',LM_PACKED='1',LM_NOZERO='1',LM_TILE='8',LM_TILE2='1')
if a.mode in ('on','static','dynamic8'):env['LM_STREAM']='1'
if a.mode=='dynamic8':env.update(LM_PROJECTION_SCHEDULE='1',OMP_SCHEDULE='dynamic,8')
cmd=[a.app.resolve(),lm,models/'ACE-Music-V1-Flash-dit-Q5_K_M.gguf',models/'ACE-Music-V1-Flash-decoder-F32.gguf',request,a.reference.resolve()]
os.execve(str(cmd[0]),list(map(str,cmd)),env)
