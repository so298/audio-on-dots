#!/usr/bin/env python3
"""Numeric benchmark summary--never serialize fixture tokens or logits."""
from pathlib import Path
import re,json,csv,statistics
import numpy as np
base=Path(__file__).resolve().parent/'results'
s={'verify':[],'audit':[]}
for f in sorted(base.glob('verify-*.log')):
 if not f.with_suffix('.json').exists():continue
 line=next((l for l in f.read_text().splitlines()if l.startswith('teacher_forced_upper_bound')),None)
 if not line:continue
 d={'label':f.stem}
 for k in 'steps width rounds'.split():d[k]=int(re.search(k+r'=(\d+)',line)[1])
 for k in 'forward_only decode throughput'.split():d[k]=float(re.search(k+r'=([0-9.]+)',line)[1])
 m=json.loads(f.with_suffix('.json').read_text());d.update(steal_pct=m['guest_cpu']['cpu']['steal_pct'],peak_rss_kib=m['peak_child_rss_kib'])
 d['verify_round_s']=d['forward_only']/d['rounds']
 ref=base/'verify-w1.f32';out=f.with_suffix('.f32')
 if ref.exists() and out.exists():
  a=np.memmap(ref,dtype=np.float32,mode='r');b=np.memmap(out,dtype=np.float32,mode='r')
  n=min(a.size,b.size);assert n%32801==0
  diff=np.array(a[:n])-b[:n]
  d.update(max_logit_abs=float(np.max(np.abs(diff))),rms_logit=float(np.sqrt(np.mean(np.square(diff,dtype=np.float64)))),exact=bool(np.array_equal(a[:n],b[:n])),compared_rows=n//32801)
 old=base.parent.parent/'lm-native'/'long-replay'/'native-1.f32'
 if old.exists() and out.exists():
  a=np.memmap(old,dtype=np.float32,mode='r')[:(d['steps']+1)*32801]; b=np.memmap(out,dtype=np.float32,mode='r')
  if a.shape==b.shape:d['previous_native_max_abs']=float(np.max(np.abs(a-b)))
 s['verify'].append(d)
for f in sorted(base.glob('audit-*.log')):
 if not f.with_suffix('.json').exists():continue
 lines=f.read_text().splitlines();start=next((i for i,l in enumerate(lines)if l.startswith('offset,proposed,')),None)
 if start is None:continue
 rows=list(csv.DictReader([lines[start]]+[l for l in lines[start+1:]if re.match(r'^\d+,',l)]))
 if not rows:continue
 def nums(k):return [float(r[k])for r in rows]
 stages='proposal_s verification_s sample_s rollback_s append_s'.split()
 avg={k:statistics.mean(nums(k))for k in stages}
 a={'label':f.stem,'rounds':len(rows),'mean_accepted':statistics.mean(nums('accepted')),'mean_emitted':statistics.mean(nums('emitted')),'draft_count':int(rows[0]['proposed']),'first_probability_overlap':statistics.mean(nums('prob_overlap_first')),'first_greedy_match_rate':statistics.mean(nums('greedy_first_match')),'mean_round_s':sum(avg.values()),'median_round_s':statistics.median([sum(float(r[k])for k in stages)for r in rows]),'mean_copy_s':statistics.mean(nums('copy_s')),'mean_fixture_update_s':statistics.mean(nums('fixture_update_s'))}
 a.update(avg);a['round_p95_s']=float(np.percentile([sum(float(r[k])for k in stages)for r in rows],95));a['equivalent_tok_s']=a['mean_emitted']/a['mean_round_s']
 if len(rows)>1:
  warm=rows[1:];a['warm_rounds']=len(warm);a['warm_mean_round_s']=statistics.mean([sum(float(r[k])for k in stages)for r in warm]);a['warm_mean_emitted']=statistics.mean([float(r['emitted'])for r in warm]);a['warm_equivalent_tok_s']=a['warm_mean_emitted']/a['warm_mean_round_s']
 a['accepted_histogram']={str(i):nums('accepted').count(i)for i in range(a['draft_count']+1)}
 m=json.loads(f.with_suffix('.json').read_text());a.update(steal_pct=m['guest_cpu']['cpu']['steal_pct'],peak_rss_kib=m['peak_child_rss_kib'])
 for l in lines:
  if l.startswith('actual_branch_batch_max_logit_abs')or l.startswith('actual_branch_rejection_next_logit_max_abs'):
   for k,v in re.findall(r'(\w+)=([0-9.e+-]+)',l):a[k]=float(v)
 matched=[x['throughput'] for x in s['verify'] if x['width']==1 and x['steps']==(128 if a['label'].startswith('audit-wide')else 64)]
 baseline=statistics.mean(matched)if matched else None
 if baseline:
  a['speedup_vs_sequential']=a['equivalent_tok_s']/baseline
  a['break_even_mean_emitted']=a['mean_round_s']*baseline
  a['break_even_mean_accepted']=a['break_even_mean_emitted']-1
  if 'warm_mean_round_s'in a:a['warm_break_even_mean_accepted']=a['warm_mean_round_s']*baseline-1
 s['audit'].append(a)
(base/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(s,indent=2))
