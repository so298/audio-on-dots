#!/usr/bin/env python3
"""Compute executed quantized weight bytes/MAC-equivalents from local GGUF index metadata only."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
if len(sys.argv)!=2:raise SystemExit('model_breakdown.py MODEL.idx')
meta={}
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith('#'):continue
    name,off,typ,*dims=line.split();meta[name]=(int(typ),list(map(int,dims)))
p='model.language_model.'
rows=[]
def add(name,label,clip=None):
    typ,dims=meta[name]
    if len(dims)!=2:raise RuntimeError(name)
    n,m=dims;m=clip or m
    if typ not in (13,14,30):raise RuntimeError(f'unsupported type {typ}')
    if typ in (13,14):
        raw=m*(n//256)*(176 if typ==13 else 210)
        packed=((m+15)//16)*(n//256)*(2880 if typ==13 else 3392)
    else:raw=packed=n*m*2
    rows.append((label,typ,n,m,raw,packed,n*m))
layout=list(range(16))+list(range(8,24))
for visit,l in enumerate(layout):
    if visit==8:add('loop.projection.weight','loop projection')
    a=f'{p}layers.{l}.'
    if a+'self_attn.q_proj.weight' in meta:
        for k in ('q','k','v','o'):add(a+f'self_attn.{k}_proj.weight',f'Attention {k.upper()}')
    else:
        for k in ('qkv','z','a','b'):add(a+f'linear_attn.in_proj_{k}.weight',f'GDN {k.upper()}')
        add(a+'linear_attn.out_proj.weight','GDN output')
    for k in ('gate','up','down'):add(a+f'mlp.{k}_proj.weight',f'MLP {k}')
add(p+'embed_tokens.weight','Music head',32801)
groups=defaultdict(lambda:[0]*4)
for label,t,n,m,raw,packed,mac in rows:
    a=groups[label,t];a[0]+=1;a[1]+=raw;a[2]+=packed;a[3]+=mac
out=[dict(projection=k[0],type={13:'Q5_K',14:'Q6_K',30:'BF16'}[k[1]],visits=v[0],raw_bytes=v[1],stream_packed_bytes=v[2],mac_equiv=v[3])for k,v in sorted(groups.items())]
dir=Path(__file__).resolve().parent/'results';dir.mkdir(exist_ok=True)
with (dir/'model-breakdown.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
by=defaultdict(lambda:{'visits':0,'raw_bytes':0,'stream_packed_bytes':0,'mac_equiv':0})
for v in out:
 for k in by[v['type']]:by[v['type']][k]+=v[k]
summary={'note':'Per forced-token executed matrix visits; projection weights only. Raw/packed logical bytes (not physical DRAM counters), MAC equivalents not instruction counts. Tied head clipped to music rows.',
         'by_type':by,'total':{k:sum(v[k]for v in by.values())for k in next(iter(by.values()))}}
(dir/'model-breakdown.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
