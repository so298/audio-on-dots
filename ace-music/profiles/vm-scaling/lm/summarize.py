#!/usr/bin/env python3
"""Aggregate monitored LM scaling trials. Only numerical metadata leaves this report."""
import argparse,csv,hashlib,json,math,re,statistics,os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('runs');p.add_argument('--out',default='summary')
p.add_argument('--ref-logits');p.add_argument('--native-logits');p.add_argument('--accuracy',action='store_true')
a=p.parse_args();runs=Path(a.runs);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
def q(x,p):
 x=sorted(x);i=(len(x)-1)*p;lo=int(i);return x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(i-lo)
def stats(x):return {'median':statistics.median(x),'min':min(x),'max':max(x),'mean':statistics.mean(x)}
rows=[]
for f in sorted(runs.glob('*.json')):
 m=re.fullmatch(r'(screen|long|policy)-r(\d+)-(native|ref)-(\d+)(?:-(default|passive))?',f.stem)
 if not m:continue
 d=json.loads(f.read_text());stage,round,engine,n,policy=m.groups();round=int(round);n=int(n);policy=policy or 'default'
 log=f.with_suffix('.log').read_text()
 r=re.search(r'threads=(\d+) prefill=(\d+) ([\d.]+)s decode_steps=(\d+) ([\d.]+)s \(([\d.]+) tok/s\)',log)
 if not r or d['exit_code']!=0:
  print('incomplete',f);continue
 actual,prefill,prefill_s,steps,decode_s,tok_s=r.groups();actual=int(actual);prefill=int(prefill);steps=int(steps)
 assert n==actual and prefill==234 and steps in (128,749),(f,actual,n,prefill,steps)
 prefill_s=float(prefill_s);decode_s=float(decode_s);tok_s=steps/decode_s
 timing=Path(str(f.with_suffix('.f32'))+'.csv')
 times=[float(x['forward_seconds'])for x in csv.DictReader(timing.open())]
 assert len(times)==steps,(timing,len(times),steps);med=q(times,.5)
 cpu=d['guest_cpu'];aff=d['affinity'];selected=[cpu[f'cpu{i}']for i in aff if f'cpu{i}' in cpu]
 ticks=sum(z['total_ticks']for z in selected);steal=sum(z['ticks'][7]for z in selected)
 busy=sum(z['total_ticks']-z['ticks'][3]-z['ticks'][4]-z['ticks'][7]for z in selected)
 # These are interval-wide processor counters, not phase-specific metrics.
 logit=f.with_suffix('.f32')
 assert logit.stat().st_size==(steps+1)*32801*4
 with logit.open('rb')as fd:h=hashlib.file_digest(fd,'sha256').hexdigest()
 rows.append(dict(label=f.stem,stage=stage,round=round,engine=engine,threads=n,policy=policy,steps=steps,
  cpu_affinity=','.join(map(str,aff)),started_utc=d['started_utc'],prefill_s=prefill_s,prefill_tok_s=prefill/prefill_s,decode_s=decode_s,tok_s=tok_s,wall_s=d['wall_s'],
  other_wall_s=d['wall_s']-prefill_s-decode_s,forward_p50_ms=q(times,.5)*1e3,forward_p95_ms=q(times,.95)*1e3,forward_p99_ms=q(times,.99)*1e3,forward_max_ms=max(times)*1e3,slowest_5pct_forward_share=sum(sorted(times)[-max(1,math.ceil(steps*.05)):])/sum(times),forward_over_2x_median=sum(t>2*med for t in times),
  child_cpu_s=d['child_user_cpu_s']+d['child_system_cpu_s'],cpu_s_per_forced_step_incl_prefill=(d['child_user_cpu_s']+d['child_system_cpu_s'])/steps,cpu_equiv=d['accounted_cpu_equivalents'],
  cpu_equiv_fraction_of_requested=d['accounted_cpu_equivalents']/n,peak_rss_kib=d['peak_child_rss_kib'],
  guest_steal_pct=cpu['cpu']['steal_pct'],selected_steal_pct=100*steal/ticks if ticks else math.nan,
  selected_busy_pct=100*busy/ticks if ticks else math.nan,selected_guest_busy_equiv=busy/os.sysconf("SC_CLK_TCK")/d["wall_s"],selected_guest_nonsteal_equiv=(ticks-steal)/os.sysconf("SC_CLK_TCK")/d["wall_s"],child_equiv_minus_guest_busy=d["accounted_cpu_equivalents"]-busy/os.sysconf("SC_CLK_TCK")/d["wall_s"],selected_active_steal_pct=100*steal/(busy+steal) if busy+steal else math.nan,selected_cpu_steal_min=min(z['steal_pct']for z in selected),selected_cpu_steal_max=max(z['steal_pct']for z in selected),
  logit_sha256=h))
if not rows:raise SystemExit('no completed trials')
def write_csv(path,data):
 with path.open('w')as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
write_csv(out/'trials.csv',rows)
metrics=['tok_s','decode_s','prefill_s','prefill_tok_s','wall_s','other_wall_s','forward_p50_ms','forward_p95_ms','forward_p99_ms','forward_max_ms','slowest_5pct_forward_share','forward_over_2x_median','child_cpu_s','cpu_equiv','cpu_equiv_fraction_of_requested','guest_steal_pct','selected_steal_pct','selected_busy_pct','selected_guest_busy_equiv','selected_guest_nonsteal_equiv','child_equiv_minus_guest_busy','selected_active_steal_pct','selected_cpu_steal_min','selected_cpu_steal_max','cpu_s_per_forced_step_incl_prefill','peak_rss_kib']
groups=[]
for key in sorted(set((r['stage'],r['engine'],r['threads'],r['policy'])for r in rows)):
 members=[r for r in rows if (r['stage'],r['engine'],r['threads'],r['policy'])==key]
 g=dict(stage=key[0],engine=key[1],threads=key[2],policy=key[3],runs=len(members))
 for k in metrics:
  for stat,v in stats([r[k]for r in members]).items():g[f'{k}_{stat}']=v
 g['logit_hashes']=len(set(r['logit_sha256']for r in members));groups.append(g)
for g in groups:
 base=next((z for z in groups if(z['stage'],z['engine'],z['threads'],z['policy'])==(g['stage'],g['engine'],8,'default')),None)
 g['tok_s_vs_8_median']=None if base is None else g['tok_s_median']/base['tok_s_median']
 g['wall_s_vs_8_median']=None if base is None else g['wall_s_median']/base['wall_s_median']
write_csv(out/'aggregate.csv',groups)
(out/'summary.json').write_text(json.dumps({'trials':rows,'aggregate':groups},indent=2)+'\n')
for g in groups:
 print(g['stage'],g['engine'],g['threads'],g['policy'],f"n={g['runs']} decode={g['tok_s_median']:.2f} [{g['tok_s_min']:.2f},{g['tok_s_max']:.2f}] tok/s prefill={g['prefill_s_median']:.2f}s wall={g['wall_s_median']:.2f}s equiv={g['cpu_equiv_median']:.2f} steal8={g['selected_steal_pct_median']:.2f}% p95={g['forward_p95_ms_median']:.1f}ms")
if a.accuracy:
 import numpy as np
 if not a.ref_logits or not a.native_logits:raise SystemExit('--accuracy requires ref/native prior logits')
 def x(file):
  return np.memmap(file,dtype='<f4',mode='r').reshape(-1,32801)
 ref=x(a.ref_logits);native=x(a.native_logits);accuracy=[]
 # Evaluate one representative per byte-identical class, all trials identify hashes.
 for key in sorted(set((r['steps'],r['logit_sha256'])for r in rows)):
  member=[r for r in rows if(r['steps'],r['logit_sha256'])==key]
  cand=x(runs/(member[0]['label']+'.f32'))
  assert len(cand)<=len(ref)
  exact_ref=np.array_equal(cand,ref[:len(cand)]);exact_native=np.array_equal(cand,native[:len(cand)])
  # Same fixed head and teacher-forced IDs. Use historical long reference
  # and contemporaneous GGML of same replay length separately. The short
  # GGML cache allocation can differ from the full replay, so don't silently
  # treat a prefix of historical long GGML as a same-shape reference.
  def compare(uarr,varr):
   vals=[]
   for u,v in zip(uarr,varr):
    u=u.astype('float64');v=v.astype('float64')
    assert np.isfinite(u).all()and np.isfinite(v).all()
    pu=np.exp(u-u.max());pu/=pu.sum();pv=np.exp(v-v.max());pv/=pv.sum()
    vals.append([np.corrcoef(u,v)[0,1],np.sqrt(np.mean((u-v)**2)),np.max(abs(u-v)),int(np.argmax(u)==np.argmax(v)),len(set(np.argpartition(u,-100)[-100:])&set(np.argpartition(v,-100)[-100:])),.5*abs(pu-pv).sum()])
   z=np.asarray(vals);rr={'top1_matches':int(z[:,3].sum())}
   for i,col in enumerate(['pearson','rmse','max_abs','top1','top100_common','softmax_tv']):rr[col]={'mean':float(z[:,i].mean()),'min':float(z[:,i].min()),'max':float(z[:,i].max())}
   return rr
  ac=dict(steps=key[0],sha256=key[1],trials=[r['label']for r in member],exact_vs_prior_ref=bool(exact_ref),exact_vs_prior_native=bool(exact_native),evaluations=len(cand),rows=32801)
  ac.update(compare(ref[:len(cand)],cand))
  cur=next((r for r in rows if r['steps']==key[0] and r['engine']=='ref' and r['threads']==8),None)
  if cur:
   y=x(runs/(cur['label']+'.f32'))
   same=bool(np.array_equal(cand,y))
   ac['matched_reference_label']=cur['label'];ac['exact_vs_matched_reference']=same
   if same:
    ac['matched_reference_metrics']={'top1_matches':len(cand),'pearson':{'mean':1.,'min':1.,'max':1.},'rmse':{'mean':0.,'min':0.,'max':0.}}
   elif bool(np.array_equal(y,ref[:len(y)])):ac['matched_reference_metrics']={k:ac[k]for k in ['top1_matches','pearson','rmse','max_abs','top1','top100_common','softmax_tv']}
   else:ac['matched_reference_metrics']=compare(y,cand)
  accuracy.append(ac)
 (out/'accuracy.json').write_text(json.dumps(accuracy,indent=2)+'\n')
