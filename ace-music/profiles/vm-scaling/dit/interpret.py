#!/usr/bin/env python3
"""Concise, descriptive conclusions for the completed core sweep."""
import json,csv,sys
from pathlib import Path
h=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
res=h/"results";a=json.loads((res/"aggregate.json").read_text());M={(x["backend"],x["threads"]):x for x in a}
ts=list(csv.DictReader((res/"trials.csv").open()));ev=list(csv.DictReader((res/"evaluations.csv").open()))
if any(x["independent_processes"]<2 for x in a) or len(a)!=9:raise SystemExit("wait for full 3x3x2 process sweep")
def med(b,n,k):return M[(b,n)][k]
def sec(b,n):return med(b,n,"warm_median_s")
def cpu(b,n):return med(b,n,"warm_cpu_seconds_median")
def rnum(b,n,r):return float(next(t["warm_median_s"] for t in ts if t["backend"]==b and int(t["threads"])==n and int(t["round"])==r))
def point(label,i):return next(e for e in ev if e["label"]==label and int(e["index"])==i)
def detail(e):return f'{float(e["reported_velocity_s"]):.3f}s, {float(e["guest_steal_pct"]):.2f}% steal, {float(e["child_cpu_equiv"]):.2f} CPU equivalents, {float(e["child_user_cpu_s"])+float(e["child_system_cpu_s"]):.2f} accounted CPU-s'
cores=list(csv.DictReader((res/"per-vcpu.csv").open()));worst=max([x for x in cores if x["guest_cpu"]!="cpu"],key=lambda x:float(x["time_weighted_steal_pct"]))
most=max([x for x in cores if x["guest_cpu"]!="cpu"],key=lambda x:float(x["max_steal_pct"]))
e1,e2=point("r2-ref-8",1),point("r2-ref-8",2)
s1,s2=point("r2-strict-4",1),point("r2-strict-4",2)
out=f"""# Interpretation and practical settings

## Recommendation for the tested long DiT window

All 18 independent processes (36 warm calls) returned the same full prompt, lyric and velocity tensor hashes and sizes. Thus the differences measured here arise from runtime/environment, not a change in model precision or output values.

Warm medians (workers 4 / 6 / 8):
- GGML: {sec('ref',4):.3f} / {sec('ref',6):.3f} / {sec('ref',8):.3f} s.
- Prior strict native: {sec('strict',4):.3f} / {sec('strict',6):.3f} / {sec('strict',8):.3f} s.
- Ultra hybrid: {sec('ultra',4):.3f} / {sec('ultra',6):.3f} / {sec('ultra',8):.3f} s.

**Use 8 workers for a dedicated, long S930 DiT inference when latency is the objective.** In this sweep, 8 workers gives the lowest median on every backend. Ultra scales 4→8 by {sec('ultra',4)/sec('ultra',8):.2f}× and 6→8 by {sec('ultra',6)/sec('ultra',8):.2f}×; its observed 8-worker warm range {med('ultra',8,'warm_min_s'):.3f}–{med('ultra',8,'warm_max_s'):.3f}s lies below the observed 6-worker range {med('ultra',6,'warm_min_s'):.3f}–{med('ultra',6,'warm_max_s'):.3f}s. If other VM workloads need CPU headroom, 6 workers is a reasonable alternative; 4 is not the best isolated-latency setting for this fixture. This recommendation is for DiT, not automatically for LM/VAE.

There is a compute-time tradeoff: Ultra's warm accounted CPU seconds rise from {cpu('ultra',4):.2f} (4 workers) to {cpu('ultra',8):.2f} (8 workers), {cpu('ultra',8)/cpu('ultra',4):.2f}× more CPU-seconds for {sec('ultra',4)/sec('ultra',8):.2f}× lower wall latency. This reflects system/runtime effects and is not an energy measurement.

## Does the ultra optimization hold up?

At 8 workers, pooled medians give {sec('ref',8)/sec('ultra',8):.2f}× compared with GGML and {sec('strict',8)/sec('ultra',8):.2f}× compared with the earlier strict native. Per-independent-process round comparisons give GGML/ultra {rnum('ref',8,1)/rnum('ultra',8,1):.2f}× and {rnum('ref',8,2)/rnum('ultra',8,2):.2f}×; strict/ultra {rnum('strict',8,1)/rnum('ultra',8,1):.2f}× and {rnum('strict',8,2)/rnum('ultra',8,2):.2f}×. These sequential (not simultaneous) comparisons are consistent in direction, but the previous aspirational 1.5× stage-wide target is not established.

At matched 8 workers, median accounted warm CPU time is {cpu('ref',8):.2f} / {cpu('strict',8):.2f} / {cpu('ultra',8):.2f} CPU-s (GGML / strict / ultra). Ultra uses {100*(1-cpu('ultra',8)/cpu('ref',8)):.1f}% fewer accounted CPU-seconds than GGML, and {100*(1-cpu('ultra',8)/cpu('strict',8)):.1f}% fewer than strict. This is consistent with a genuine optimization benefit, not solely descheduling differences. The strict→ultra warm matrix timer falls from {med('strict',8,'warm_mat_median_s'):.3f}s to {med('ultra',8,'warm_mat_median_s'):.3f}s; independently summarized non-matrix medians are {med('strict',8,'warm_nonmat_median_s'):.3f}s and {med('ultra',8,'warm_nonmat_median_s'):.3f}s. CPU seconds can vary independently of work/instruction count due to frequency, memory stalls and scheduling.

## Why steal does not fully explain wall-time variation

- Consecutive GGML 8-worker warm calls in round 2: {detail(e1)} → {detail(e2)}. Descheduling was associated with less accounted parallelism, but accounted CPU seconds also increased. No causal decomposition is claimed.
- Consecutive strict 4-worker warm calls in round 2: {detail(s1)} → {detail(s2)}. A much faster later call occurred at similar (slightly higher) aggregate steal. This demonstrates that steal is not sufficient to predict latency.
- Across warm intervals the highest time-weighted single-vCPU steal was {worst['guest_cpu']} at {float(worst['time_weighted_steal_pct']):.2f}%; the highest individual interval was {most['guest_cpu']} at {float(most['max_steal_pct']):.2f}%. All workers were unpinned across the guest's permitted CPUs. This makes CPU-level steal informative about imbalance, not a measured affinity optimization.

There are only two independent processes per condition and four warm measurements per condition. The range is an observed sample min/max, not a confidence interval or a tail-latency guarantee. A noisy 8-worker GGML evaluation ({med('ref',8,'warm_max_s'):.3f}s) was slower than the median 6-worker evaluation ({sec('ref',6):.3f}s). At 4 workers a fast strict sample ({med('strict',4,'warm_min_s'):.3f}s) is close to a slow strict 8-worker sample ({med('strict',8,'warm_max_s'):.3f}s), even though the 8-worker median is faster. This is why a single pair of runs can suggest very different scaling.

## DiT-only duration extrapolation

Prior solver logs used 16 velocity evaluations in a 15-step run. For a fixed S930 window, extrapolating one measured cold evaluation plus 15 median warm evaluations gives **GGML {med('ref',8,'estimated_16_velocity_calls_s'):.1f}s / strict {med('strict',8,'estimated_16_velocity_calls_s'):.1f}s / ultra {med('ultra',8,'estimated_16_velocity_calls_s'):.1f}s** at 8 workers. Including known model load/text/window timings gives about {med('ref',8,'estimated_16_calls_plus_known_setup_s'):.1f}s / {med('strict',8,'estimated_16_calls_plus_known_setup_s'):.1f}s / {med('ultra',8,'estimated_16_calls_plus_known_setup_s'):.1f}s, respectively. These are estimates, not measured solver or complete-song generation times; LM/VAE and other runtime overhead are excluded. Cold setup has substantial VM variability.
"""
(res/"recommendations.md").write_text(out)
print(out)
