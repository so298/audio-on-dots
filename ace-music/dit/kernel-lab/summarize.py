#!/usr/bin/env python3
"""Summarize rotating local exact-kernel pairs; handles model/shape labels."""
from pathlib import Path
import csv,json,re,statistics as S,collections,sys
d=Path(sys.argv[1]);rows=[]
for p in sorted(d.glob("*.log")):
    lines=p.read_text().splitlines()
    header=next((l for l in lines if "repeat,baseline_s,candidate_s" in l and "bit_exact" in l),None)
    if not header:continue
    i=lines.index(header)
    fields=header.split(",");reps=collections.defaultdict(list)
    for l in lines[i+1:]:
        a=l.split(",")
        if len(a)!=len(fields):continue
        x=dict(zip(fields,a))
        try:
            r=int(x["repeat"]);b=float(x["baseline_s"]);c=float(x["candidate_s"])
        except(ValueError,KeyError):continue
        if r==0:continue
        label="/".join(x[k] for k in ("tensor","layout","variant") if k in x)
        reps[label].append(x)
    for name,z in sorted(reps.items()):
        b=[float(x["baseline_s"]) for x in z];c=[float(x["candidate_s"]) for x in z]
        cpu=all("baseline_cpu_s" in x and "candidate_cpu_s" in x for x in z)
        cb=[float(x["baseline_cpu_s"]) for x in z] if cpu else []
        cc=[float(x["candidate_cpu_s"]) for x in z] if cpu else []
        rows.append(dict(log=p.stem,variant=name,repeats=len(z),all_exact=all(x["bit_exact"]=="1" for x in z),
          baseline_ms=1000*S.median(b),candidate_ms=1000*S.median(c),paired_wall_speedup=S.median(x/y for x,y in zip(b,c)),
          baseline_cpu_ms=1000*S.median(cb) if cpu else None,candidate_cpu_ms=1000*S.median(cc) if cpu else None,
          paired_cpu_speedup=S.median(x/y for x,y in zip(cb,cc)) if cpu else None))
if rows:
    with open(d/"summary.csv","w")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for x in sorted(rows,key=lambda x:x["paired_cpu_speedup"] or x["paired_wall_speedup"],reverse=True)[:12]:
        print(x["log"],x["variant"],f"wall {x['paired_wall_speedup']:.3f}×",f"CPU {x['paired_cpu_speedup']:.3f}×" if x["paired_cpu_speedup"] else "")
else:print("No completed measured kernel pairs")
