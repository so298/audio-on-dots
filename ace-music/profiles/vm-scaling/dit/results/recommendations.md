# Interpretation and practical settings

## Recommendation for the tested long DiT window

All 18 independent processes (36 warm calls) returned the same full prompt, lyric and velocity tensor hashes and sizes. Thus the differences measured here arise from runtime/environment, not a change in model precision or output values.

Warm medians (workers 4 / 6 / 8):
- GGML: 6.829 / 5.156 / 4.150 s.
- Prior strict native: 7.713 / 5.906 / 4.925 s.
- Ultra hybrid: 5.849 / 4.634 / 3.686 s.

**Use 8 workers for a dedicated, long S930 DiT inference when latency is the objective.** In this sweep, 8 workers gives the lowest median on every backend. Ultra scales 4→8 by 1.59× and 6→8 by 1.26×; its observed 8-worker warm range 3.359–4.051s lies below the observed 6-worker range 4.345–4.956s. If other VM workloads need CPU headroom, 6 workers is a reasonable alternative; 4 is not the best isolated-latency setting for this fixture. This recommendation is for DiT, not automatically for LM/VAE.

There is a compute-time tradeoff: Ultra's warm accounted CPU seconds rise from 21.06 (4 workers) to 27.91 (8 workers), 1.33× more CPU-seconds for 1.59× lower wall latency. This reflects system/runtime effects and is not an energy measurement.

## Does the ultra optimization hold up?

At 8 workers, pooled medians give 1.13× compared with GGML and 1.34× compared with the earlier strict native. Per-independent-process round comparisons give GGML/ultra 1.19× and 1.23×; strict/ultra 1.31× and 1.37×. These sequential (not simultaneous) comparisons are consistent in direction, but the previous aspirational 1.5× stage-wide target is not established.

At matched 8 workers, median accounted warm CPU time is 32.62 / 36.43 / 27.91 CPU-s (GGML / strict / ultra). Ultra uses 14.4% fewer accounted CPU-seconds than GGML, and 23.4% fewer than strict. This is consistent with a genuine optimization benefit, not solely descheduling differences. The strict→ultra warm matrix timer falls from 3.670s to 2.522s; independently summarized non-matrix medians are 1.284s and 1.163s. CPU seconds can vary independently of work/instruction count due to frequency, memory stalls and scheduling.

## Why steal does not fully explain wall-time variation

- Consecutive GGML 8-worker warm calls in round 2: 4.073s, 6.65% steal, 7.93 CPU equivalents, 32.27 accounted CPU-s → 5.627s, 15.10% steal, 7.30 CPU equivalents, 41.05 accounted CPU-s. Descheduling was associated with less accounted parallelism, but accounted CPU seconds also increased. No causal decomposition is claimed.
- Consecutive strict 4-worker warm calls in round 2: 7.570s, 3.08% steal, 3.55 CPU equivalents, 26.90 accounted CPU-s → 5.432s, 3.46% steal, 3.88 CPU equivalents, 21.08 accounted CPU-s. A much faster later call occurred at similar (slightly higher) aggregate steal. This demonstrates that steal is not sufficient to predict latency.
- Across warm intervals the highest time-weighted single-vCPU steal was cpu7 at 9.77%; the highest individual interval was cpu7 at 37.87%. All workers were unpinned across the guest's permitted CPUs. This makes CPU-level steal informative about imbalance, not a measured affinity optimization.

There are only two independent processes per condition and four warm measurements per condition. The range is an observed sample min/max, not a confidence interval or a tail-latency guarantee. A noisy 8-worker GGML evaluation (5.627s) was slower than the median 6-worker evaluation (5.156s). At 4 workers a fast strict sample (5.432s) is close to a slow strict 8-worker sample (5.479s), even though the 8-worker median is faster. This is why a single pair of runs can suggest very different scaling.

## DiT-only duration extrapolation

Prior solver logs used 16 velocity evaluations in a 15-step run. For a fixed S930 window, extrapolating one measured cold evaluation plus 15 median warm evaluations gives **GGML 66.4s / strict 81.2s / ultra 63.4s** at 8 workers. Including known model load/text/window timings gives about 74.7s / 83.1s / 65.4s, respectively. These are estimates, not measured solver or complete-song generation times; LM/VAE and other runtime overhead are excluded. Cold setup has substantial VM variability.
