#!/usr/bin/env python3
"""Numeric-only summary of long-context paired F32/compact KV target replay."""
import csv,json,re,statistics as st
from pathlib import Path
root=Path(__file__).resolve().parent/'results'
f=root/'paired-kv-p2048.log';ls=f.read_text().splitlines()
def parse(l):
 d={}
 for k,v in re.findall(r'(\w+)=([^ ]+)',l):
  try:d[k]=float(v)
  except ValueError:d[k]=v
 return d
def percentile(seq,p):
 v=sorted(seq);i=(len(v)-1)*p;j=int(i);return v[j]+(i-j)*(v[min(j+1,len(v)-1)]-v[j])
x=next(parse(l)for l in ls if l.startswith('paired_tokens='))
pre=next(parse(l)for l in ls if l.startswith('kv_prefill_exact='))
assert x['byte_mismatches']==0 and int(x['paired_tokens'])==128 and int(pre['prefix'])==2048
rows=list(csv.DictReader([l for l in ls if l.startswith('offset,')or(l and l[0].isdigit()and ','in l)]))
assert len(rows)==128 and all(int(r['byte_mismatches'])==0 for r in rows)
m=json.loads(f.with_suffix('.json').read_text());assert m['exit_code']==0
r={'prefix_tokens':2048,'steps':128,'final_tokens':2176,'prior_tok_s':x['a_tok_s'],'compact_tok_s':x['b_tok_s'],
   'wall_speedup':x['wall_speedup'],'cpu_speedup':x['cpu_speedup'],
   'prior_forward_total_s':x['a_forward_s'],'compact_forward_total_s':x['b_forward_s'],
   'prior_forward_cpu_s':x['a_forward_cpu_s'],'compact_forward_cpu_s':x['b_forward_cpu_s'],
   'prior_kv_bytes':int(x['kv_a_bytes']),'compact_kv_bytes':int(x['kv_b_bytes']),
   'prefill_values_checked':int(pre['kv_prefill_exact']),'replay_logits_checked':int(x['checked_logits']),
   'cache_gdn_values_checked':int(x['checked_cache_values']),
   'byte_mismatches':0,'shared_guest_steal_pct':m['guest_cpu']['cpu']['steal_pct'],
   'paired_peak_rss_kib':int(x['peak_rss_kib'])}
for t in ('wall','cpu'):
 a=[float(v['a_'+t+'_s'])*1000 for v in rows];b=[float(v['b_'+t+'_s'])*1000 for v in rows]
 for tag,z in [('prior',a),('compact',b)]:
  r[tag+'_'+t+'_p50_ms']=st.median(z);r[tag+'_'+t+'_p95_ms']=percentile(z,.95)
 r['paired_'+t+'_ratio_p50']=st.median(v/w for v,w in zip(a,b))
for l in ls:
 if l.startswith('prefill mode='):
  z=parse(l);tag='prior'if z['mode']=='A'else'compact'
  r[tag+'_prefill_wall_s']=z['wall_s'];r[tag+'_prefill_cpu_s']=z['cpu_s']
  r[tag+'_prefill_kv_bytes']=int(z['kv_bytes'])
assert r['prior_kv_bytes']==2176*32768 and r['compact_kv_bytes']==2176*16384
with (root/'kv-half-long-summary.csv').open('w',newline='')as out:
 w=csv.DictWriter(out,fieldnames=r);w.writeheader();w.writerow(r)
print(json.dumps(r,indent=2))
