#!/usr/bin/env python3
"""Aggregate all completed trials, keeping process and velocity timings separate."""
import csv,json,statistics,sys,math,collections,re
from pathlib import Path
here=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
logs=here/"logs";res=here/"results";res.mkdir(exist_ok=True)
def med(xs):return statistics.median(xs) if xs else None
def mean(xs):return statistics.mean(xs) if xs else None
def rng(xs):return [min(xs),max(xs)] if xs else [None,None]
def finite(xs):return [x for x in xs if isinstance(x,(int,float)) and math.isfinite(x)]
hashes=json.loads((res/"hashes.json").read_text()) if (res/"hashes.json").exists() else {}
reference=next(iter(hashes.values()),None)
trials=[];evals=[]
for p in sorted(logs.glob("r*.json")):
 if p.stem.endswith("-boundaries"):continue
 try:
  r=json.loads(p.read_text());b=json.loads((logs/(p.stem+"-boundaries.json")).read_text())
 except (ValueError,OSError):continue
 rd,backend,nth=p.stem.split("-");nth=int(nth)
 if r["exit_code"]!=0 or b["exit_code"]!=0:continue
 same=None if p.stem not in hashes or reference is None else hashes[p.stem]==reference
 sc=r["guest_cpu"]["cpu"]["steal_pct"]
 guest_cores=[x["steal_pct"] for k,x in r["guest_cpu"].items() if k!="cpu"]
 warm=[x for x in b["records"] if not x["cold"]];cold=[x for x in b["records"] if x["cold"]]
 if not warm:continue
 v=[x["reported_velocity_s"] for x in warm];m=finite([x["reported_mat_s"] for x in warm])
 wr=finite([x["guest_cpu"]["cpu"]["steal_pct"] for x in warm]);ce=finite([x["child_cpu_equivalents"] for x in warm])
 row={"label":p.stem,"round":int(rd[1:]),"backend":backend,"threads":nth,
      "started_utc":r["started_utc"],"process_wall_s":r["wall_s"],"process_cpu_equiv":r["accounted_cpu_equivalents"],
      "process_user_cpu_s":r["child_user_cpu_s"],"process_system_cpu_s":r["child_system_cpu_s"],
      "process_steal_pct":sc,"process_steal_core_min_pct":min(guest_cores),"process_steal_core_max_pct":max(guest_cores),
      "peak_rss_kib":r["peak_child_rss_kib"],"cold_velocity_s":cold[0]["reported_velocity_s"] if cold else None,
      "warm_count":len(v),"warm_median_s":med(v),"warm_min_s":min(v),"warm_max_s":max(v),
      "warm_mat_median_s":med(m),"warm_steal_median_pct":med(wr),"warm_cpu_equiv_median":med(ce),
      "hash_exact":same}
 row["warm_nonmat_median_s"]=med([x["reported_velocity_s"]-x["reported_mat_s"] for x in warm if x["reported_mat_s"] is not None])
 log=(logs/(p.stem+".log")).read_text()
 if backend=="ref":
  enc=[float(x)/1000 for x in re.findall(r"\[DiT\] Encoded: \d+ tokens, \d+ nodes, ([\d.]+) ms",log)]
  row["prompt_encode_s"]=enc[0] if enc else None;row["lyric_encode_s"]=enc[1] if len(enc)>1 else None
 else:
  q=re.search(r"^prompt ([\d.]+)s$",log,re.M);l=re.search(r"^lyrics ([\d.]+)s$",log,re.M)
  row["prompt_encode_s"]=float(q[1]) if q else None;row["lyric_encode_s"]=float(l[1]) if l else None
 wp0=re.search(r"^window prep ([\d.]+)s$",log,re.M);row["window_prep_s"]=float(wp0[1]) if wp0 else None
 ld=re.search(r"^load ([\d.]+)(?:s|\s+peak_rss_kib)",log,re.M);row["load_s"]=float(ld[1]) if ld else None
 trials.append(row)
 for x in b["records"]:
  cc=x["guest_cpu"]["cpu"]["steal_pct"];per=finite([w["steal_pct"] for k,w in x["guest_cpu"].items() if k!="cpu"])
  evals.append({"label":p.stem,"round":int(rd[1:]),"backend":backend,"threads":nth,
    "index":x["index"],"cold":x["cold"],"reported_velocity_s":x["reported_velocity_s"],"reported_mat_s":x["reported_mat_s"],
    "reported_nonmat_s":None if x["reported_mat_s"] is None else x["reported_velocity_s"]-x["reported_mat_s"],
    "boundary_elapsed_s":x["boundary_elapsed_s"],"child_cpu_equiv":x["child_cpu_equivalents"],
    "child_user_cpu_s":x["child_user_cpu_s"],"child_system_cpu_s":x["child_system_cpu_s"],
    "guest_steal_pct":cc,"guest_steal_core_min_pct":min(per) if per else None,"guest_steal_core_max_pct":max(per) if per else None,
    "guest_busy_excl_steal_pct":x["guest_cpu"]["cpu"]["busy_excl_steal_pct"],"hash_exact":same})
def writecsv(fn,rows):
 if not rows:return
 with (res/fn).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
writecsv("trials.csv",trials);writecsv("evaluations.csv",evals)
aggregate=[]
for backend in ["ref","strict","ultra"]:
 for nth in [4,6,8,2,9]:
  ts=[t for t in trials if t["backend"]==backend and t["threads"]==nth]
  ev=[e for e in evals if e["backend"]==backend and e["threads"]==nth and not e["cold"]]
  if not ts:continue
  ww=[e["reported_velocity_s"] for e in ev];ww_r=rng(ww)
  mat=finite([e["reported_mat_s"] for e in ev]);nonmat=finite([e["reported_nonmat_s"] for e in ev])
  wp=finite([e["guest_steal_pct"] for e in ev]);cpu=finite([e["child_cpu_equiv"] for e in ev])
  tmed=[t["warm_median_s"] for t in ts]
  aggregate.append({"backend":backend,"threads":nth,"independent_processes":len(ts),"warm_evaluations":len(ev),
    "warm_median_s":med(ww),"warm_min_s":ww_r[0],"warm_max_s":ww_r[1],
    "process_median_of_warm_medians_s":med(tmed),"warm_process_medians_s":";".join(f"{v:.6f}" for v in tmed),
    "cold_median_s":med(finite([t["cold_velocity_s"] for t in ts])),"whole_process_wall_median_s":med([t["process_wall_s"] for t in ts]),
    "prompt_encode_median_s":med(finite([t["prompt_encode_s"] for t in ts])),"lyric_encode_median_s":med(finite([t["lyric_encode_s"] for t in ts])),
    "load_median_s":med(finite([t["load_s"] for t in ts])),"window_prep_median_s":med(finite([t["window_prep_s"] for t in ts])),
    "peak_rss_max_kib":max(t["peak_rss_kib"] for t in ts),"warm_mat_median_s":med(mat),"warm_nonmat_median_s":med(nonmat),
    "process_cpu_equiv_median":med([t["process_cpu_equiv"] for t in ts]),"warm_cpu_equiv_median":med(cpu),
    "warm_cpu_seconds_median":med([e["child_user_cpu_s"]+e["child_system_cpu_s"] for e in ev if e["child_user_cpu_s"] is not None and e["child_system_cpu_s"] is not None]),
    "warm_cpu_request_utilization_pct":None if not cpu else 100*med(cpu)/nth,
    "process_steal_median_pct":med([t["process_steal_pct"] for t in ts]),"warm_steal_median_pct":med(wp),
    "warm_steal_min_pct":rng(wp)[0],"warm_steal_max_pct":rng(wp)[1],
    "all_hash_exact":all(t["hash_exact"] is True for t in ts)})
for a in aggregate:
    # Extrapolation only: the earlier 15-step sample used 16 evaluations.
    a["estimated_16_velocity_calls_s"]=None if a["cold_median_s"] is None else a["cold_median_s"]+15*a["warm_median_s"]
    a["estimated_16_calls_plus_known_setup_s"]=None if a["estimated_16_velocity_calls_s"] is None else a["estimated_16_velocity_calls_s"]+sum(v for v in [a["load_median_s"],a["prompt_encode_median_s"],a["lyric_encode_median_s"],a["window_prep_median_s"]] if v is not None)
writecsv("aggregate.csv",aggregate)
(res/"aggregate.json").write_text(json.dumps(aggregate,indent=2)+"\n")
# Pearson correlations are descriptive associations, not causal estimates.
def pearson(x,y):
 if len(x)<3:return None
 xm=mean(x);ym=mean(y);ssx=sum((i-xm)**2 for i in x);ssy=sum((i-ym)**2 for i in y)
 if not ssx or not ssy:return None
 return sum((a-xm)*(b-ym) for a,b in zip(x,y))/math.sqrt(ssx*ssy)
assoc=[]
for z in aggregate:
 es=[e for e in evals if e["backend"]==z["backend"] and e["threads"]==z["threads"] and not e["cold"]]
 xs=[e for e in es if e["guest_steal_pct"] is not None]
 assoc.append({"backend":z["backend"],"threads":z["threads"],"n":len(xs),
  "warm_velocity_vs_steal_pearson":pearson([e["reported_velocity_s"] for e in xs],[e["guest_steal_pct"] for e in xs])})
(res/"association.json").write_text(json.dumps(assoc,indent=2)+"\n")
for z in aggregate:
 print(f'{z["backend"]:6s} {z["threads"]}t nproc={z["independent_processes"]}  warm {z["warm_median_s"]:.3f}s ({z["warm_min_s"]:.3f}–{z["warm_max_s"]:.3f})  proc CPU×{z["process_cpu_equiv_median"]:.2f}  warm steal {z["warm_steal_median_pct"]:.1f}%  exact={z["all_hash_exact"]}')
# Matched thread count comparisons remain sequential, not simultaneous.
comparisons=[]
def find(b,n):return next((x for x in aggregate if x["backend"]==b and x["threads"]==n),None)
for z in aggregate:
 b,n=z["backend"],z["threads"];ref=find("ref",n);old=find("strict",n);four=find(b,4)
 def ratio(x):
  return None if x is None else x["warm_median_s"]/z["warm_median_s"]
 def roundrat(baseb,basen):
  a={t["round"]:t["warm_median_s"] for t in trials if t["backend"]==baseb and t["threads"]==basen}
  c={t["round"]:t["warm_median_s"] for t in trials if t["backend"]==b and t["threads"]==n}
  return [a[r]/c[r] for r in sorted(a.keys()&c.keys())]
 comparisons.append({"backend":b,"threads":n,"speedup_vs_ref_same_threads":ratio(ref),"speedup_vs_strict_same_threads":ratio(old),
  "speedup_vs_own_4_threads":ratio(four),
  "round_ratios_vs_ref":";".join(f"{x:.6f}" for x in roundrat("ref",n)),
  "round_ratios_vs_strict":";".join(f"{x:.6f}" for x in roundrat("strict",n)),
  "round_ratios_vs_own_4":";".join(f"{x:.6f}" for x in roundrat(b,4))})
writecsv("comparisons.csv",comparisons)
# Time-weighted aggregate/per-vCPU steal over completed warm intervals.
core=collections.defaultdict(list)
for p in sorted(logs.glob("r*-boundaries.json")):
 try:r=json.loads(p.read_text())
 except (ValueError,OSError):continue
 if r["exit_code"]!=0:continue
 for e in r["records"]:
  if e["cold"]:continue
  for name,v in e["guest_cpu"].items():
   core[name].append(v)
core_rows=[]
for name,values in sorted(core.items()):
 tot=sum(sum(v["ticks"]) for v in values);st=sum(v["ticks"][7] for v in values)
 xs=finite([v["steal_pct"] for v in values])
 core_rows.append({"guest_cpu":name,"warm_intervals":len(values),"total_ticks":tot,"steal_ticks":st,
   "time_weighted_steal_pct":100*st/tot if tot else None,"median_steal_pct":med(xs),"min_steal_pct":rng(xs)[0],"max_steal_pct":rng(xs)[1]})
writecsv("per-vcpu.csv",core_rows)
matrix=[]
for r in sorted(set(t["round"] for t in trials)):
 for b in ["ref","strict","ultra"]:
  row={"round":r,"backend":b}
  for n in [4,6,8]:
   t=next((t for t in trials if t["round"]==r and t["backend"]==b and t["threads"]==n),None)
   for key in ["warm_median_s","warm_steal_median_pct","warm_cpu_equiv_median","hash_exact"]:
    row[f"{n}t_{key}"]=None if t is None else t[key]
  matrix.append(row)
writecsv("round-matrix.csv",matrix)
