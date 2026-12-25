#!/usr/bin/env python3
"""Actual 4-window DiT-only replay, with prior local generated plan+codes.
No LM sampling, no VAE, no audio. Compare all final latent floats privately.
Use strict5 SIMD-pack configuration; Q5 FFN fuse and experimental knobs off.
"""
import argparse,collections,hashlib,json,math,os,re,resource,subprocess,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
for n in ('app','up','index','reference_private','baseline_result','private','results'):p.add_argument(n,type=lambda v:Path(v).resolve())
a=p.parse_args();ref=a.reference_private;o=a.private
assert not a.results.exists()
src=ref/'unused.json';latent=ref/'song.latent'
b=json.loads(a.baseline_result.read_text());j=json.loads(src.read_text())
n=b['output_duration']['generated_codes']
assert j.get('plan') and len(j.get('music_tokens','').split(','))==n and n==2231
assert not j.get('source_tokens') and j.get('seed')==42 and j.get('steps')==15
assert latent.stat().st_size==n*512 and hashlib.sha256(latent.read_bytes()).hexdigest()==(ref/'latent.sha256').read_text().strip()
o.mkdir(mode=0o700,exist_ok=False)
m=a.up/'models'
env={k:v for k,v in os.environ.items() if not k.startswith(('LM_','AM_','OMP_','NATIVE_','DIT_','PROFILE_'))}
env.update(OMP_NUM_THREADS='8',AM_CPU_THREADS='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',AM_DIT_NATIVE_INDEX=str(a.index),AM_DIT_REPLAY_ONLY='1')
flags='DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1 DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1'.split()
env.update(dict(v.split('=') for v in flags))
cmd=[a.app,'--lm',m/'ACE-Music-V1-Flash-lm-Q5_K_M.gguf','--dit',m/'ACE-Music-V1-Flash-dit-Q5_K_M.gguf','--decoder',m/'ACE-Music-V1-Flash-decoder-F32.gguf','--device','CPU','--request',src,'--low-vram','--latent-only','--windowed-latents','--latent',o/'solver.latent','--out',o/'unused.wav']
def snap():
 row=list(map(int,open('/proc/stat').readline().split()[1:9]));return row[7],sum(row)
s0=snap();t0=time.monotonic()
with (o/'solver.log').open('w') as log,subprocess.Popen(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,env=env) as child:
 pid,status,u=os.wait4(child.pid,0);assert pid==child.pid
 rc=child.returncode=os.waitstatus_to_exitcode(status)
 assert rc==0, f'DiT-only replay exit={rc}'
wall=time.monotonic()-t0;s1=snap();log=(o/'solver.log').read_text()
assert '[Long] strict-offload windowed latents' in log and '[DiT Ultra] Native CPU backend' in log
assert '[E2E stage] Music' not in log and '[E2E stage] Plan' not in log and '[Store] Load LM:' not in log and '[Store] Load Decoder:' not in log
assert not (o/'unused.wav').exists()
r=json.loads((o/'unused.json').read_text())
plan_exact=j['plan']==r['plan'];codes_exact=j['music_tokens']==r['music_tokens']
base=np.fromfile(latent,dtype='<f4');cur=np.fromfile(o/'solver.latent',dtype='<f4')
assert base.shape==cur.shape==(n*128,) and np.isfinite(cur).all()
bit=bool(np.array_equal(base.view(np.uint32),cur.view(np.uint32)))
rows=[]
for q in re.findall(r'\[Long window\] start=(\d+) end=(\d+) overlap=(\d+) redo=(\d+) wall_s=([\d.]+) cpu_s=([\d.]+) cumulative_peak_rss_kib=(\d+) guest_ticks=(\d+) steal_ticks=(\d+)',log):
 st,en,O,R,wt,ct,rss,ticks,steal=q
 rows.append(dict(start=int(st),end=int(en),overlap=int(O),redo=int(R),wall_s=float(wt),cpu_s=float(ct),cumulative_peak_rss_kib=int(rss),guest_steal_pct=100*int(steal)/int(ticks)))
shapes=re.findall(r'\[DiT Ultra\] Prepared T=(\d+) P=(\d+) L=(\d+)',log)
evals=re.findall(r'\[DiT\] Generated: T=(\d+), (\d+) evaluations, (\d+) ms',log)
stage=re.findall(r'\[E2E stage\] DiT wall_s=([\d.]+) cpu_s=([\d.]+)',log)
assert len(rows)==len(shapes)==len(evals)==len(stage)==len(b['dit_windows'])==4
for q,(t,p,l),(st,ev,ms),(w,c),old in zip(rows,shapes,evals,stage,b['dit_windows']):
 q.update(frames=q['end']-q['start'],prompt_tokens=int(p),lyric_tokens=int(l),padded_frames=int(t),evals=int(ev),solver_wall_s=float(w),solver_cpu_s=float(c))
 assert int(st)==q['frames'] and all(q[k]==old[k] for k in ('start','end','overlap','redo','frames','prompt_tokens','lyric_tokens','padded_frames','evals'))
encode=int(re.search(r'\[Render\] Conditions: prompt \d+ tokens, lyric \d+ tokens, (\d+) ms',log)[1])/1000.
d={'type':'strict5 exact SIMD weight-pack DiT-only actual solver replay, same 2231 existing codes/plan',
   'condition':{'audio_frames':n,'actual_audio_equivalent_s':n/25,'steps_per_window':15,'workers':8,'flags':flags,'Q5_FFN_FUSE':'off','seed':42,'app_binary_sha256':hashlib.sha256(a.app.read_bytes()).hexdigest(),'window_mode':'768/256 upstream windowed latent; no PCM'},
   'process':{'wall_s':wall,'cpu_s':u.ru_utime+u.ru_stime,'system_cpu_s':u.ru_stime,'peak_rss_kib':u.ru_maxrss,'minor_faults':u.ru_minflt,'major_faults':u.ru_majflt,'guest_steal_pct':100*(s1[0]-s0[0])/(s1[1]-s0[1])},
   'solver':{'wall_s':sum(x['solver_wall_s'] for x in rows),'cpu_s':sum(x['solver_cpu_s'] for x in rows),'evaluations':sum(x['evals'] for x in rows),'condition_encode_wall_s':encode},
   'windows':rows,'prior_actual_old_DiT_windows':b['dit_windows'],'prior_actual_old_DiT_solver':b['stage']['DiT'],
   'quality':{'same_plan':plan_exact,'all_codes_equal':codes_exact,'latent_f32_elements':n*128,'bit_exact':bit,'max_abs':float(np.max(abs(cur-base))),'differing_float32_elements':int(np.count_nonzero(base.view(np.uint32)!=cur.view(np.uint32))),'comparison_scope':'candidate reconstructed identical windowed latent from local earlier plan/codes; no waveform, no new music generation'},
   'caveat':'old DiT was measured within actual generation after LM (cold DiT, different overall process and VM load); candidate is an independent replay with no LM/VAE. RSS cumulative high-water marks are not isolated per-window peaks.'}
a.results.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(f'strict5 4-window solver={d["solver"]["wall_s"]:.3f}s CPU={d["solver"]["cpu_s"]:.3f}s latent exact={bit}, plan={plan_exact}, codes={codes_exact}',flush=True)
if not (plan_exact and codes_exact and bit):raise SystemExit('strict5 long-shape parity FAILED')
