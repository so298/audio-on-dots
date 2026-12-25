#!/usr/bin/env python3
"""Numeric summaries from exact fixed-fixture DiT tests, no raw tensors."""
import csv,json,re,statistics as S,sys,collections
from pathlib import Path
d=Path(sys.argv[1] if len(sys.argv)>1 else "results")
def save(name,rows):
 if not rows:return
 with open(d/name,"w")as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
vel=[];profile=[];layer=[];local=[];quant=[];ablate=[];ablate_rounds=[]
ref=d/"reference-hash.json";refhash=json.loads(ref.read_text()) if ref.exists() else None
if refhash is None:
 ref=d/"q5ffn-poison-hash.json";refhash=json.loads(ref.read_text()) if ref.exists() else None
for p in sorted(d.glob("*.log")):
 s=p.read_text()
 if "native velocity " in s and p.with_suffix(".json").exists():
  z=re.findall(r"native velocity (\d+) wall ([\d.e+-]+)s mat ([\d.e+-]+)s calls (\d+)",s)
  if not z:continue
  m=json.loads(p.with_suffix(".json").read_text());times=[float(x[1]) for x in z];warm=times[1:]
  if not warm:continue
  h=p.with_name(p.stem+"-hash.json")
  def find(pat):
   m=re.search(pat,s);return float(m[1]) if m else None
  vel.append(dict(label=p.stem,repeats=len(times),cold_s=times[0],warm_median_s=S.median(warm),warm_min_s=min(warm),warm_max_s=max(warm),warm_times=";".join(map(str,warm)),warm_mat_mean_s=S.mean(float(x[2]) for x in z[1:]),warm_cpu_median_s=S.median([float(x) for x in re.findall(r"native velocity \d+ wall [\d.e+-]+s mat [\d.e+-]+s calls \d+ cpu ([\d.e+-]+)s",s)][1:]) if " cpu " in s else None,prompt_s=find(r"(?:^|\n)prompt ([\d.e+-]+)s"),lyric_s=find(r"\nlyrics ([\d.e+-]+)s"),window_s=find(r"\nwindow prep ([\d.e+-]+)s"),process_wall_s=m["wall_s"],cpu_s=m["child_user_cpu_s"]+m["child_system_cpu_s"],steal_pct=m["guest_cpu"]["cpu"]["steal_pct"],rss_gib=m["peak_child_rss_kib"]/2**20,exact_vs_base=(json.loads(h.read_text())==refhash if h.exists() and refhash else None)))
  if "window prep " in s and "layer model.transformer." in s:
   body=s.split("window prep ",1)[1].splitlines();parts=collections.defaultdict(float);r=0
   for x in body:
    if x.startswith("mat "):
     a=x.split();name=a[1];sec=float(a[-1])
     cat="ffn" if "mlp." in name else "gdn_mat" if ".linear_attn." in name else "attn_mat" if ".self_attn." in name else "other_mat"
     parts[cat]+=sec
    elif x.startswith("layer model.transformer."):
     a=x.split();i=int(a[1].split("layers.")[1].split(".")[0]);wall=float(a[-3]);mat=float(a[-1]);cat="attn_other" if i%4==3 else "gdn_other"
     parts[cat]+=wall-mat
     layer.append(dict(label=p.stem,repeat=r,layer=i,category="attn" if i%4==3 else "gdn",wall_s=wall,mat_s=mat,other_s=wall-mat))
    elif x.startswith("native velocity"):
     for cat,value in parts.items():profile.append(dict(label=p.stem,repeat=r,category=cat,seconds=value))
     parts.clear();r+=1
 if p.stem.startswith("local-") and "variant,repeat,baseline_s,candidate_s,bit_exact" in s:
  a=[x.split(",") for x in s.splitlines() if re.match(r"^[\w-]+,\d+,",x)]
  for v in sorted(set(x[0] for x in a)):
   rows=[x for x in a if x[0]==v and int(x[1])>0]
   if not rows:continue
   b=[float(x[2]) for x in rows];c=[float(x[3]) for x in rows]
   local.append(dict(variant=v,paired_reps=len(rows),baseline_median_ms=1000*S.median(b),candidate_median_ms=1000*S.median(c),paired_median_speedup=S.median(x/y for x,y in zip(b,c)),all_bit_exact=all(x[4]=="1" for x in rows)))
 if (p.stem.startswith("ablate-") or p.stem.endswith("-ablate")) and "repeat,mode,wall_s,cpu_s,mat_wall_s,calls,bit_exact" in s and p.with_suffix(".json").exists():
  z={}
  for r,mode,wall,cpu,mat,calls,exact in re.findall(r"^(\d+),(baseline|candidate),([\d.e+-]+),([\d.e+-]+),([\d.e+-]+),(\d+),(\d+)$",s,re.M):
   x=dict(label=p.stem,repeat=int(r),mode=mode,wall_s=float(wall),cpu_s=float(cpu),mat_wall_s=float(mat),calls=int(calls),exact=int(exact))
   ablate_rounds.append(x);z.setdefault(int(r),{})[mode]=x
  pairs=[v for v in z.values() if len(v)==2]
  if pairs:
   b=[x["baseline"] for x in pairs];c=[x["candidate"] for x in pairs];meta=json.loads(p.with_suffix(".json").read_text())
   def med(v,key):return S.median(x[key] for x in v)
   ablate.append(dict(label=p.stem,pairs=len(pairs),all_exact=all(x["exact"] for x in b+c),baseline_wall_s=med(b,"wall_s"),candidate_wall_s=med(c,"wall_s"),paired_wall_speedup=S.median(x["wall_s"]/y["wall_s"] for x,y in zip(b,c)),baseline_cpu_s=med(b,"cpu_s"),candidate_cpu_s=med(c,"cpu_s"),paired_cpu_speedup=S.median(x["cpu_s"]/y["cpu_s"] for x,y in zip(b,c)),baseline_mat_s=med(b,"mat_wall_s"),candidate_mat_s=med(c,"mat_wall_s"),process_steal_pct=meta["guest_cpu"]["cpu"]["steal_pct"],rss_gib=meta["peak_child_rss_kib"]/2**20))
 if p.stem=="quant-unit" and "quant_blocks=" in s:
  q=collections.defaultdict(dict)
  for r,m,t in re.findall(r"quant,(\d+),(ref|fast),([\d.e+-]+)",s):q[int(r)][m]=float(t)
  z=[v for r,v in q.items() if r>0 and len(v)==2]
  quant.append(dict(blocks=int(re.search(r"quant_blocks=(\d+)",s)[1]),mismatches=int(re.search(r"mismatches=(\d+)",s)[1]),repeats=len(z),ref_median_ms=1000*S.median(x["ref"] for x in z),fast_median_ms=1000*S.median(x["fast"] for x in z),paired_median_speedup=S.median(x["ref"]/x["fast"] for x in z)))
save("ablation-summary.csv",ablate);save("ablation-rounds.csv",ablate_rounds);save("velocity-summary.csv",vel);save("velocity-profile.csv",profile);save("layer-profile.csv",layer);save("local-summary.csv",local);save("quant-summary.csv",quant)
print("velocity",len(vel),"profile",len(profile),"local",len(local),"quant",len(quant))
