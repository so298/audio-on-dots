#!/usr/bin/env python3
from pathlib import Path
import csv,statistics as S,collections
d=Path("results");rows=[]
for p in sorted(d.glob("q5ffn-*.log")):
 lines=p.read_text().splitlines()
 if not lines or not lines[0].startswith("layer,type,T,repeat,"):continue
 z=collections.defaultdict(list)
 for x in csv.DictReader(lines):
  if int(x["repeat"])>0:z[(x["layer"],x["type"],x["T"])].append(x)
 for (l,t,T),v in z.items():
  w0=[float(x["baseline_s"]) for x in v];w1=[float(x["candidate_s"]) for x in v];c0=[float(x["baseline_cpu_s"]) for x in v];c1=[float(x["candidate_cpu_s"]) for x in v]
  rows.append(dict(label=p.stem,layer=l,weight_type=t,T=T,pairs=len(v),baseline_wall_ms=1000*S.median(w0),fused_wall_ms=1000*S.median(w1),paired_wall_speedup=S.median(a/b for a,b in zip(w0,w1)),baseline_cpu_ms=1000*S.median(c0),fused_cpu_ms=1000*S.median(c1),paired_cpu_speedup=S.median(a/b for a,b in zip(c0,c1)),exact=all(x["bit_exact"]=="1"for x in v)))
if rows:
 with open(d/"q5ffn-summary.csv","w")as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for x in rows:print(x)
