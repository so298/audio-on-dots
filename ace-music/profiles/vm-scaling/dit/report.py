#!/usr/bin/env python3
"""Produce a measured Markdown results section from current aggregate files."""
import json,csv,statistics,math,sys
from pathlib import Path
res=(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)/"results"
agg=json.loads((res/"aggregate.json").read_text())
hashes=json.loads((res/"hashes.json").read_text())
trials=list(csv.DictReader((res/"trials.csv").open()))
ev=list(csv.DictReader((res/"evaluations.csv").open()))
def fmt(x,n=2):return "—" if x is None else f"{x:.{n}f}"
def f(r,k):
 try:return float(r[k])
 except (KeyError,ValueError,TypeError):return None
M={(a["backend"],a["threads"]):a for a in agg}
lines=[]
lines+=["## Measured results","",
 f"{len(trials)} completed independent processes; {sum(a['warm_evaluations'] for a in agg)} warm velocity evaluations. Exact matching output hashes for {sum(t['hash_exact']=='True' for t in trials)}/{len(trials)} processes. The counts in the table explicitly indicate the number of complete processes (an incomplete sweep is provisional).",
 "",
 "| Backend | Workers | N processes | Warm median s (range) | Warm child CPU eq | Warm accounted CPU s | Warm guest steal % (range) | Peak RSS GiB |",
 "|---|---:|---:|---:|---:|---:|---:|---:|"]
for a in agg:
 lines.append(f"| {a['backend']} | {a['threads']} | {a['independent_processes']} | {fmt(a['warm_median_s'],3)} ({fmt(a['warm_min_s'],3)}–{fmt(a['warm_max_s'],3)}) | {fmt(a['warm_cpu_equiv_median'])} | {fmt(a['warm_cpu_seconds_median'])} | {fmt(a['warm_steal_median_pct'],1)} ({fmt(a['warm_steal_min_pct'],1)}–{fmt(a['warm_steal_max_pct'],1)}) | {a['peak_rss_max_kib']/1048576:.2f} |")
lines+=["","### Native wall time composition","",
 "| Backend | Workers | Median mat s | Median non-mat s | Cold median s | Whole-process median s |",
 "|---|---:|---:|---:|---:|---:|"]
for a in agg:
 if a["backend"]=="ref":continue
 lines.append(f"| {a['backend']} | {a['threads']} | {fmt(a['warm_mat_median_s'],3)} | {fmt(a['warm_nonmat_median_s'],3)} | {fmt(a['cold_median_s'],3)} | {fmt(a['whole_process_wall_median_s'],3)} |")
lines+=["", "The mat and non-mat medians are computed independently; their sum need not equal the total median. Non-mat includes activation quantization/sharing and other graph work outside the mat timer, not just attention or thread overhead.","",
"### Matched-worker backend comparisons","",
"| Workers | GGML median s | Strict median s | Ultra median s | GGML / Ultra | Strict / Ultra |",
"|---|---:|---:|---:|---:|---:|---:|"]
for n in (4,6,8):
 refs=[M.get((b,n)) for b in ["ref","strict","ultra"]]
 vals=[a["warm_median_s"] if a else None for a in refs]
 lines.append(f"| {n} | {fmt(vals[0],3)} | {fmt(vals[1],3)} | {fmt(vals[2],3)} | {fmt(vals[0]/vals[2] if vals[0] and vals[2] else None)}× | {fmt(vals[1]/vals[2] if vals[1] and vals[2] else None)}× |")
lines+=["","### Scaling within each implementation","",
"| Backend | 4 → 6 speedup | 4 → 8 speedup | 6 → 8 speedup | 8/4 warm CPU-s ratio |",
"|---|---:|---:|---:|---:|"]
for b in ["ref","strict","ultra"]:
 vals=[M.get((b,n)) for n in (4,6,8)];times=[v["warm_median_s"] if v else None for v in vals]
 cpu=[v["warm_cpu_seconds_median"] if v else None for v in vals]
 def ratio(x,y):return fmt(x/y) if x and y else "—"
 lines.append(f"| {b} | {ratio(times[0],times[1])}× | {ratio(times[0],times[2])}× | {ratio(times[1],times[2])}× | {ratio(cpu[2],cpu[0])}× |")
lines+=["", "### Process and guest variation",""]
steal=[float(t["process_steal_pct"]) for t in trials]
warm=[e for e in ev if e["cold"]=="False"];warmsteal=[float(e["guest_steal_pct"]) for e in warm]
err=[abs(float(e["boundary_elapsed_s"])-float(e["reported_velocity_s"])) for e in warm]
if steal:lines.append(f"Whole-process guest aggregate steal ranged {min(steal):.2f}–{max(steal):.2f}%; warm intervals {min(warmsteal):.2f}–{max(warmsteal):.2f}%. Median absolute difference between sampled boundary interval and command-reported warm time {statistics.median(err)*1000:.2f} ms; maximum {max(err)*1000:.2f} ms.")
lines+=["","Per-vCPU guest steal can be inspected in the raw monitor and boundary JSON. Because workers are unpinned, aggregate steal cannot be attributed to individual requests. CPU-equivalent accounting and CPU-second totals give complementary evidence of active resource use, but do not measure instruction count or clock frequency."]
(res/"measured-report.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
