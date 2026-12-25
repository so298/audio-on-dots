#!/usr/bin/env python3
"""Summarize fixed-fixture audits, verifier profiles, and rotating kernel trials.
No raw audio/text/latent/token IDs or probabilities are saved."""
import csv,json,re,statistics as S,sys
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else "results")
def rows(p):return [list(map(float,x.split(","))) for x in p.read_text().splitlines() if re.match(r"^\d+,\d+",x)]
def meta(p):return json.loads(p.with_suffix(".json").read_text())
def summary_csv(name,data):
 if not data:return
 with open(root/name,"w") as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
audit=[];parts=[];verification=[];kernels=[];audit_rounds=[];verify_rounds=[]
for p in sorted(root.glob("*.log")):
 s=p.read_text()
 if "actual_heldout_proposals=1" in s and "draft_trace_fnv64" in s:
  a=rows(p);warm=a[1:];m=meta(p)
  for r in a:
   cols=("offset","K","accepted","emitted","proposal_s","verify_s","sample_s","rollback_s","append_s","audit_copy_s","fixture_update_s","first_overlap","first_argmax_match")
   audit_rounds.append({"label":p.stem,**dict(zip(cols,r))})
  def avg(i): return 1000*S.mean(x[i] for x in warm)
  stats=dict(label=p.stem,K=int(a[0][1]),rounds=len(a),accepted=int(sum(x[2] for x in a)),emitted=int(sum(x[3] for x in a)),overlap=S.mean(x[11] for x in a),
   hash=re.search(r"draft_trace_fnv64=(\w+)",s)[1],branch_logit_max=float(re.search(r"actual_branch_batch_max_logit_abs=(\S+)",s)[1]),
   branch_tap_max=float(re.search(r"max_tap_abs=(\S+)",s)[1]),next_logit_max=float(re.search(r"actual_branch_rejection_next_logit_max_abs=(\S+)",s)[1]),
   proposal_warm_mean_ms=avg(4),proposal_warm_median_ms=1000*S.median(x[4] for x in warm),verify_warm_mean_ms=avg(5),
   sample_warm_mean_ms=avg(6),rollback_warm_mean_ms=avg(7),append_warm_mean_ms=avg(8),
   all_equiv_tok_s=sum(x[3] for x in a)/sum(sum(x[4:9]) for x in a),
   warm_equiv_tok_s=sum(x[3] for x in warm)/sum(sum(x[4:9]) for x in warm),
   process_wall_s=m["wall_s"],process_cpu_s=m["child_user_cpu_s"]+m["child_system_cpu_s"],
   steal_pct=m["guest_cpu"]["cpu"]["steal_pct"],rss_gib=m["peak_child_rss_kib"]/2**20)
  audit.append(stats)
  for phase,part,calls,sec in re.findall(r"draft_profile,(\w+),(\w+),(\d+),(\S+)",s):
   parts.append(dict(label=p.stem,phase=phase,part=part,calls=int(calls),total_s=float(sec)))
 if "verification_trace_fnv64" in s:
  a=rows(p);warm=a[1:];m=meta(p)
  for r in a:
   cols=("offset","width","keep","verify_s","trunk_matvec_s","head_s","gdn_s","attention_s","other_s","rollback_s","audit_copy_s","fixture_advance_s")
   verify_rounds.append({"label":p.stem,**dict(zip(cols,r))})
  def avg(i):return S.mean(x[i] for x in warm)*1000
  hashes=re.search(r"verification_trace_fnv64=(\w+) retained_cache_trace_fnv64=(\w+)",s)
  verification.append(dict(label=p.stem,width=int(a[0][1]),rounds=len(a),logits_taps_hash=hashes[1],cache_hash=hashes[2],
     checked_keep_boundaries=len(re.findall(r"rollback_check",s)),verify_ms=avg(3),verify_median_ms=1000*S.median(x[3] for x in warm),
     trunk_matvec_ms=avg(4),head_ms=avg(5),gdn_ms=avg(6),attention_ms=avg(7),other_ms=avg(8),rollback_ms=avg(9),
     reject_only_rollback_ms=1000*S.mean(x[9] for x in warm if x[2]<x[1]),audit_copy_ms=avg(10),
     process_wall_s=m["wall_s"],cpu_s=m["child_user_cpu_s"]+m["child_system_cpu_s"],steal_pct=m["guest_cpu"]["cpu"]["steal_pct"],rss_gib=m["peak_child_rss_kib"]/2**20))
 if p.stem=="bf16-kernels" and "shape,N,M,T,repeat" in s:
  a=list(csv.DictReader(s.splitlines()))
  groups={}
  for x in a:
   if x.get("bit_exact")!="1":continue
   key=(x["shape"],int(x["N"]),int(x["M"]),int(x["T"]),int(x["repeat"]))
   groups.setdefault(key,{})[x["variant"]]=float(x["seconds"])
  for shape,N,M,T in sorted(set(k[:4] for k in groups)):
   pairs=[v for k,v in groups.items() if k[:4]==(shape,N,M,T) and k[4]>0]
   for mode in sorted(set().union(*(v.keys() for v in pairs))-{"baseline"}):
    z=[v for v in pairs if "baseline" in v and mode in v]
    if z:kernels.append(dict(shape=shape,N=N,M=M,T=T,variant=mode,repeats=len(z),baseline_median_ms=1000*S.median(v["baseline"] for v in z),variant_median_ms=1000*S.median(v[mode] for v in z),paired_median_speedup=S.median(v["baseline"]/v[mode] for v in z),all_bit_exact=1))
summary_csv("audit-rounds.csv",audit_rounds);summary_csv("verifier-rounds.csv",verify_rounds);summary_csv("audit-summary.csv",audit);summary_csv("part-profile.csv",parts);summary_csv("verifier-summary.csv",verification);summary_csv("kernel-summary.csv",kernels)
print(f"audit={len(audit)} parts={len(parts)} verifier={len(verification)} kernel={len(kernels)}")
