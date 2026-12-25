#!/usr/bin/env python3
"""Convert monitor logs into machine-readable per-process timing summary."""
import csv,json,re,sys
from pathlib import Path
rows=[]
for p in sorted(Path(sys.argv[1]).glob('*.json')):
 m=json.loads(p.read_text())
 if 'guest_cpu' not in m:continue
 log=p.with_suffix('.log').read_text()
 def find(pat,cast=float):
    a=re.search(pat,log)
    return cast(a[1]) if a else None
 n=find(r'\[DiT\] Generated: T=(\d+)',int)
 evals=find(r'\[DiT\] Generated: T=\d+, (\d+) evaluations',int)
 if n is None:continue
 velocities=[float(x)/1000 for x in re.findall(r'\[DiT Ultra\] Velocity time=\S+ (\d+) ms',log)]
 rows.append(dict(trial=p.stem,mode=m['label'],T=n,P=find(r'\[Replay\] Encode \d+ ms P=(\d+)',int),
 L=find(r'\[Replay\] Encode \d+ ms P=\d+ L=(\d+)',int),evals=evals,
 load_s=find(r'\[Replay\] Load/tokenizer (\d+) ms')/1000,
 encode_s=find(r'\[Replay\] Encode (\d+) ms')/1000,
 solve_s=find(r'\[Replay\] Solve (\d+) ms')/1000,
 total_pre_free_s=find(r'\[Replay\] Total before free (\d+) ms')/1000,
 process_wall_s=m['wall_s'],process_cpu_s=m['child_user_cpu_s']+m['child_system_cpu_s'],
 guest_steal_pct=m['guest_cpu']['cpu']['steal_pct'],peak_rss_gib=m['peak_child_rss_kib']/1024**2,
 first_eval_s=velocities[0] if velocities else None,
 other_eval_mean_s=sum(velocities[1:])/len(velocities[1:]) if len(velocities)>1 else None))
w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
