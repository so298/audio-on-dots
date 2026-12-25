#!/usr/bin/env python3
"""Matched LM replay scaling on existing authorized token IDs. No sampling/audio."""
import argparse,os,subprocess,sys,pathlib
p=argparse.ArgumentParser()
p.add_argument('--stage',choices=['screen','long','policy','one'],default='screen')
p.add_argument('--model',required=True);p.add_argument('--index',required=True);p.add_argument('--fixture',required=True)
p.add_argument('--native',required=True);p.add_argument('--ref',required=True)
p.add_argument('--cpus',default='0-7');p.add_argument('--out',default='runs')
p.add_argument('--best-native',type=int,default=4);p.add_argument('--best-ref',type=int,default=4)
p.add_argument('--engine',choices=['native','ref'],default='native');p.add_argument('--threads',type=int,default=8);p.add_argument('--steps',type=int,default=128);p.add_argument('--label',default='manual')
a=p.parse_args()
here=pathlib.Path(__file__).resolve().parent
out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
# Explicit interleaved order followed by its reverse. Current VM cpuset is 0..8;
# every run (including 4/6 threads) receives the same 0..7 CPU affinity, unbound
# workers within that set. Monitor acquires the shared lock itself, once/run.
if a.stage=='screen':
 pattern=[('native',4),('ref',8),('native',6),('ref',4),('native',8),('ref',6)]
 schedule=[(e,n,f'screen-r{r}-{e}-{n}',128) for r, pat in [(1,pattern),(2,list(reversed(pattern)))] for e,n in pat]
elif a.stage=='long':
 # For each engine compare its screen-best vs its own 8-thread baseline,
 # interleave engines and reverse the order. If best is already 8, no duplicate.
 pattern=[('native',a.best_native),('ref',8),('native',8),('ref',a.best_ref)]
 pattern=list(dict.fromkeys(pattern))
 schedule=[(e,n,f'long-r{r}-{e}-{n}',749) for r, pat in [(1,pattern),(2,list(reversed(pattern)))] for e,n in pat]
elif a.stage=='policy':
 schedule=[('native',8,'policy-r1-native-8-default',128),('native',8,'policy-r1-native-8-passive',128),('native',8,'policy-r2-native-8-passive',128),('native',8,'policy-r2-native-8-default',128)]
else:schedule=[(a.engine,a.threads,a.label,a.steps)]
for engine,n,label,steps in schedule:
 prefix=out/label
 if prefix.with_suffix('.json').exists():print('already complete',label,flush=True);continue
 env=os.environ.copy()
 for key in ('LM_POOL','LM_BITS','LM_MASK','LM_DIRECT','LM_DIRECT_EXACT','LM_WIDE_ROWS','LM_U8','LM_HUGE','LM_VEC_ELEM','LM_VEC_QUANT','LM_FUSED_GDN','LM_POOL_PIN','LM_PREFETCH','OMP_PLACES','GOMP_CPU_AFFINITY','GOMP_SPINCOUNT','OMP_WAIT_POLICY'):
  env.pop(key,None)
 if label.endswith('-passive'):env['OMP_WAIT_POLICY']='PASSIVE'
 env.update(AM_CPU_THREADS=str(n),OMP_NUM_THREADS=str(n),OMP_DYNAMIC='FALSE',OMP_PROC_BIND='false',OPENBLAS_NUM_THREADS='1',LM_PACKED='1',LM_GROUPED='1',LM_NOZERO='1',LM_TILE='8')
 core=[str(pathlib.Path(a.native if engine=='native' else a.ref).resolve()),str(pathlib.Path(a.model).resolve())]
 if engine=='native':core.append(str(pathlib.Path(a.index).resolve()))
 core += [str(pathlib.Path(a.fixture).resolve()),'234','248044','32801',str(steps),str(prefix)+'.f32']
 cmd=['taskset','-c',a.cpus,sys.executable,str(here/'monitor.py'),label,str(prefix),'--',*core]
 result=subprocess.run(cmd,env=env)
 if result.returncode:sys.exit(result.returncode)
