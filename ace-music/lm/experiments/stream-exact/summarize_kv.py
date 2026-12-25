#!/usr/bin/env python3
"""Numeric-only compact-cache results (does not need model or fixture)."""
import csv,json,re,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent/'results'
def parse(l):
 d={}
 for k,v in re.findall(r'(\w+)=([^ ]+)',l):
  try:d[k]=float(v)
  except ValueError:d[k]=v
 return d
rows=[]
for tag in ['paired-kv-p234','paired-kv-p749','paired-kv-rollback-w3']:
 f=p/(tag+'.log');lines=f.read_text().splitlines()
 x=next(parse(l)for l in lines if l.startswith('paired_tokens='))
 pre=next(parse(l)for l in lines if l.startswith('kv_prefill_exact='))
 rb=next((parse(l)for l in lines if l.startswith('kv_rollback_exact_values=')),{})
 m=json.loads(f.with_suffix('.json').read_text())
 rows.append(dict(label=tag,prefix=int(pre['prefix']),steps=int(x['paired_tokens']),width=int(pre['width']),
                  prior_tok_s=x['a_tok_s'],compact_tok_s=x['b_tok_s'],wall_speedup=x['wall_speedup'],cpu_speedup=x['cpu_speedup'],
                  prior_kv_bytes=int(x['kv_a_bytes']),compact_kv_bytes=int(x['kv_b_bytes']),
                  prefill_values=int(pre['kv_prefill_exact']),replay_values=int(x['checked_logits']),
                  cache_values=int(x['checked_cache_values']),rollback_values=int(rb.get('kv_rollback_exact_values',0)),
                  byte_mismatches=int(x['byte_mismatches']),shared_steal_pct=m['guest_cpu']['cpu']['steal_pct']))
with (p/'kv-half-paired-summary.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
f=p/'kv-attention-repeat.log';a=[parse(l)for l in f.read_text().splitlines()if l.startswith('kv_attention_run ')]
rr=[]
for n in (256,1024,4096,16384):
 z=[v for v in a if int(v['context'])==n]
 aa=[v for v in z if v['mode']=='f32'];bb=[v for v in z if v['mode']=='f16']
 aw=st.median(v['per_call_wall_s']for v in aa);bw=st.median(v['per_call_wall_s']for v in bb)
 ac=st.median(v['per_call_cpu_s']for v in aa);bc=st.median(v['per_call_cpu_s']for v in bb)
 rr.append(dict(context=n,f32_wall_ms=aw*1000,f16_wall_ms=bw*1000,f32_cpu_ms=ac*1000,f16_cpu_ms=bc*1000,
                wall_speedup=aw/bw,cpu_speedup=ac/bc))
with (p/'kv-half-attention-summary.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
