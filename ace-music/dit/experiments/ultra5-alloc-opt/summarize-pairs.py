from pathlib import Path
import csv,statistics as S
d=Path("results");p=d/"velocity-summary.csv"
if not p.exists():raise SystemExit(0)
z={x["label"]:x for x in csv.DictReader(open(p))};rows=[]
for n in (1,2):
 a=z.get(f"alloc5-zero-r{n}");b=z.get(f"alloc5-nozero-r{n}")
 if a and b:
  rows.append(dict(pair=n,exact=a["exact_vs_base"]=="True"and b["exact_vs_base"]=="True",**{k+"_zero_over_nozero":float(a[k])/float(b[k]) for k in ("cold_s","warm_median_s","warm_cpu_median_s","process_wall_s","cpu_s")},baseline_steal=float(a["steal_pct"]),candidate_steal=float(b["steal_pct"]),baseline_rss=float(a["rss_gib"]),candidate_rss=float(b["rss_gib"])))
if rows:
 with open(d/"allocator-pairs.csv","w")as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(rows)
