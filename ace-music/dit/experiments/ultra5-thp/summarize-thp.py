#!/usr/bin/env python3
from pathlib import Path
import csv,json,re,statistics as S
d=Path("results");rows=[]
for p in sorted(d.glob("thp-*.log")):
 j=p.with_suffix(".json");h=p.with_name(p.stem+"-hash.json")
 if not j.exists() or not h.exists():continue
 s=p.read_text();x=re.search(r"^thp (.+)$",s,re.M)
 if not x:continue
 meta=json.loads(j.read_text());fields=dict(v.split("=")for v in x[1].split())
 vel=[(float(w),float(c))for w,c in re.findall(r"native velocity \d+ wall ([\d.e+-]+)s mat [\d.e+-]+s calls \d+ cpu ([\d.e+-]+)s",s)]
 r=dict(label=p.stem,enabled=int(fields["enabled"]),cold_wall_s=vel[0][0],cold_cpu_s=vel[0][1],warm_wall_s=S.median(w for w,c in vel[1:]),warm_cpu_s=S.median(c for w,c in vel[1:]),process_wall_s=meta["wall_s"],process_cpu_s=meta["child_user_cpu_s"]+meta["child_system_cpu_s"],sys_cpu_s=float(fields["sys_cpu_s"]),guest_steal_pct=meta["guest_cpu"]["cpu"]["steal_pct"],max_rss_gib=meta["peak_child_rss_kib"]/2**20,advised_gib=int(fields["advised_bytes"])/2**30,anon_huge_gib=int(fields["anon_huge_kib"])/2**20,minor_faults=int(fields["minor_faults"]),major_faults=int(fields["major_faults"]),errors=int(fields["errors"]),exact=json.loads(h.read_text())==json.loads((d/"reference-hash.json").read_text()))
 rows.append(r)
if rows:
 with open(d/"thp-summary.csv","w")as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for r in rows:print(r)
 z={r["label"]:r for r in rows}
 pairs=[]
 for n in (1,2):
  a=z.get(f"thp-off-r{n}");b=z.get(f"thp-on-r{n}")
  if a and b:
   pairs.append(dict(pair=n,exact=a["exact"]and b["exact"],**{k+"_off_over_on":a[k]/b[k] if b[k] else None for k in ("cold_wall_s","cold_cpu_s","warm_wall_s","warm_cpu_s","process_wall_s","process_cpu_s","sys_cpu_s","minor_faults")}))
 if pairs:
  with open(d/"thp-pairs.csv","w")as f:
   w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
  print("pairs",pairs)
