# ACE-Music LM: CPU thread-count scaling under virtualized contention

Scope: previously established exact Q5_K_M native C++ implementation and
GGML reference. Same GGUF, 234-token prefix and previously generated
music-code token IDs, 32,801 logits at rows [248044,280845). **No music
sampling, decoder, new song generation, or audio** in this study. The
native configuration uses only the prior proven packed VNNI/grouped BF16
path, not the slower ultra experimental worker pool.

## Controls and metrics

- Device: Intel Xeon Platinum 8573C virtual CPU. Guest exposes 9 vCPUs
  (0–8). All primary trials use **same process affinity 0–7**, irrespective
  of requested 4/6/8 workers. Worker threads can migrate within that set.
  Both engines explicitly receive AM_CPU_THREADS and OMP_NUM_THREADS set
  to the requested count; OMP_DYNAMIC=FALSE and OMP_PROC_BIND=false.
- Each trial is a fresh process. A screen has 234-token prefill + 128
  one-token calls; interleaved engine/thread order with its reversal, two
  trials per cell. Long confirmation uses 749 separate calls. No teacher-
  forced batching trick. Stage timers include logit writes. Per-step
  forward times exclude the file write.
- All runs use the same cooperative flock, captured by monitor.py. This
  excludes other participating CPU tests but not external host activity.
  /proc/stat ticks captured before and after the whole subprocess run,
  including model load, prefill, decode and teardown. Compute guest-wide
  steal and separately the weighted steal across allowed CPUs 0–7.
- **Steal and process CPU equivalents are whole-process measurements**,
  not exact decode-phase values. CPU equivalent = (user+system accounted
  seconds)/process wall time. Requested thread count is not guaranteed
  utilization. The CPU seconds/forced step includes prefill and loading.
  Per-CPU steal includes all activity on that guest vCPU during interval;
  an idle allowed CPU is not necessarily a worker's actual CPU. Also report
  active steal = steal / (busy excluding idle/iowait/steal + steal),
  which removes idle ticks from the denominator but is still a guest-wide
  interval aggregate, not the scheduler trace of a particular worker.
  **Accounting caveat:** the RUSAGE CPU-equivalent and guest busy tick
  equivalents are *not additive/equal* in this VM. For instance native6
  screen round1 reported child 5.56 cores of accounted CPU time versus
  only ~4.68 cores from selected guest busy ticks; native8 long round1
  7.88 versus ~7.35. Different virtualized accounting domains may explain
  this but was not diagnosed. Do not subtract steal again from child CPU
  time, treat it as physical silicon utilization, or infer energy. These
  observations cannot prove that a particular amount of steal caused a
  particular throughput change.
- Host variability, scheduler and cache temperature matter; compare
  medians/ranges from interleaved repeats, not fastest single run.
  Same taskset mask is a deliberate control, not proof this is the best
  affinity policy. Tail contribution = sum of slowest ceil(5%×N)
  forward durations / sum all forward durations; high p95 or tail share
  can explain a lower mean despite faster typical tokens. Neither proves
  OpenMP rendezvous is the cause without a hardware/scheduler trace.

## Reproduce

Use the prior known native and GGML replay executables built from source,
and authorized input IDX/fixture generated for the exact model. No model,
input or logit dumps are shipped.

```sh
python run_scaling.py --stage screen --model "$MODEL" --index "$INDEX" \
  --fixture "$FIXTURE" --native "$NATIVE_REPLAY" --ref "$GGML_REPLAY" \
  --cpus 0-7 --out runs
python summarize.py runs --out summary
# Long check: choose screen winners (with the 8-worker comparisons).
python run_scaling.py --stage long --best-native N --best-ref M \
  --model "$MODEL" --index "$INDEX" --fixture "$FIXTURE" \
  --native "$NATIVE_REPLAY" --ref "$GGML_REPLAY" --cpus 0-7 --out runs
# Numerical comparisons to existing matched 750-evaluation reference dumps:
OPENBLAS_NUM_THREADS=1 python summarize.py runs --out summary --accuracy \
  --ref-logits "$PREVIOUS_GGML_LOGITS" --native-logits "$PREVIOUS_NATIVE_LOGITS"
python plot_scaling.py summary/summary.json --out plots
```

The monitor acquires the shared lock itself. Do not nest another flock.
Results include raw benchmark stdout and guest CPU monitor JSON, numeric
per-step latencies, aggregate CSV/JSON and visualizations. Provenance in
`raw/provenance.json`; no private input text, IDs, audio, model weights,
or full logits. The "ref" engine is upstream acemusic.cpp/its GGML fork;
ACE Music https://acemusic.ai; model checkpoint supplied separately under
its community license.

## Findings

### 128-step screen (two runs per cell, all 12 complete)

| Engine | Workers | Decode tok/s median [min,max] | Prefill s median | Cold wall s median | p95 forward ms median | CPU equivalents | CPU s/forced step incl prefill | Allowed steal % / active % median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 4 | 12.53 [12.13,12.93] | 4.21 | 14.61 | 109.4 | 3.84 | 0.439 | 4.09 / 8.36 |
| native | 6 | 11.71 [9.96,13.46] | 3.48 | 14.74 | 221.8 | 5.70 | 0.654 | 9.72 / 13.57 |
| native | 8 | 18.55 [18.20,18.90] | 2.48 | 9.49 | 68.1 | 7.69 | 0.570 | 6.67 / 6.92 |
| ref | 4 | 12.17 [11.80,12.54] | 2.16 | 17.51 | 105.0 | 3.17 | 0.432 | 3.17 / 7.83 |
| ref | 6 | 15.31 [15.28,15.33] | 1.95 | 12.37 | 84.1 | 5.10 | 0.492 | 6.16 / 9.61 |
| ref | 8 | 15.51 [14.20,16.82] | 1.40 | 11.57 | 109.3 | 6.72 | 0.608 | 8.11 / 9.61 |

**Observations:**

- Native8 was the strongest screen configuration (18.55 tok/s median).
  Native4 achieved 67.5% of that median and used 23% fewer whole-process
  CPU seconds per forced step; native6 only 63.1% of the native8 rate in
  these noisy two runs. More workers were not monotonically faster in
  these actual VM intervals.
- GGML6 median 15.31 tok/s is **98.7%** of GGML8's 15.51 tok/s, and was
  much more repeatable (15.28–15.33 vs 14.20–16.82). Its median p95 was
  84.1 vs 109.3 ms. Whole-process CPU seconds per forced step including
  prefill/load were ~19% lower for six workers (0.492 vs0.608).
  Selected-core steal differs (6.16 vs8.11% medians), so this does NOT
  establish an inherent equal-throughput result at the same host load.
  It motivates the full 749-step GGML6 confirmation alongside both
  eight-worker baselines.
- Concrete tail-stall example: in round 1 native4 median forward 78.6ms,
  p95 94.1ms and slowest 5% share 7.9%. Native6 median 67.6ms was faster,
  yet p95 was **314.3ms**, slowest 5% consumed **20.0%** of forward time,
  and total decode rate only 9.96 tok/s vs12.93. Whole-process allowed
  active steal share 17.1% vs7.6%; max allowed-vCPU steal 20.1%.
  This is consistent with a small number of badly delayed synchronized
  worker phases depressing throughput despite faster typical steps,
  not proof of a specific barrier cause.
- All repeated screen runs within each engine/thread group are
  byte-identical. Exactness over all configurations checked separately.

See `plots/lm-screen-scaling.svg` and `plots/lm-screen-latency-traces.svg`.


### 749-step confirmation (two runs per cell, all 6 complete)

Screen chose native8 (peak throughput) and GGML6 (strongest lower-worker
contender) alongside GGML8. Interleaving: native8, GGML8, GGML6, GGML6,
GGML8, native8; same 234-prefix and matched existing teacher-forced codes.
All table values except min/max are medians of two independent intervals.

| Engine | Workers | Decode tok/s median [min,max] | Prefill s | Whole wall s | CPU equivalents | Allowed steal % / active % | p50/p95 forward ms | Slowest5% time share | CPU s/forced step incl prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 8 | **16.39** [15.07,17.72] | 2.51 | 48.57 | 7.86 | 8.31 / 8.46 | 55.8/89.5 | 10.2% | 0.509 |
| ref | 6 | **14.17** [14.14,14.20] | 1.69 | 58.90 | 5.60 | 6.29 / 8.95 | 65.5/96.7 | 9.3% | 0.440 |
| ref | 8 | **13.88** [12.84,14.92] | 1.55 | 60.36 | 7.32 | 10.88 / 11.96 | 59.3/142.7 | 16.8% | 0.587 |

- **Native8 remains the measured peak-throughput choice** on the longer
  fixture: 17.716 and 15.072 tok/s across two runs, median16.394.
  Relative to the GGML8 rerun's median13.877, observed native speedup
  1.18× (the engine intervals did not have equal steal; do not interpret
  this as a universal kernel-only ratio). The music-token rate is 25/s,
  so this still is not real-time LM generation, even ignoring later model
  stages and actual sampling.
- GGML6 repeated at **14.140 and14.201 tok/s**, tightly clustered. GGML8
  14.916 and12.837. The average/median of the latter two is slightly lower,
  giving GGML6 an **observed 1.021×** decode throughput relative to GGML8
  under these differing scheduled intervals. CPU equivalents 5.60 vs7.32;
  whole CPU seconds per forced step including model load/prefill fell from
  0.587 to0.440 (25%). This is an attractive conservative GGML setting
  when CPU budget/latency tails matter, not proof six workers always wins.
- The GGML8 reverse run had a virtually unchanged **typical** forward step
  (p50 ~59.2→59.5ms), while p95 rose ~108.9→174.7ms and slowest 5% share
  12.7→20.9% as whole guest steal rose8.38→11.38%. Its mean throughput
  fell14.916→12.837; GGML6's p95 ~93.9/98.3ms and tail share8.8/9.9%
  remained much more stable. These repeated observations suggest
  stragglers/stalls can erase the typical single-step benefit of extra
  workers. They do not prove a particular OpenMP rendezvous, VM
  scheduler event, or host load cause; different intervals are confounded.
- 4 threads were not the fastest LM setting in the screen, although they
  accounted for fewer CPU seconds. Other model stages can have very
  different scaling. Do not globally choose four threads based on an
  isolated high-steal incident.

Numeric fidelity: within both replay lengths, changing requested worker
count did not alter the saved logits within either engine. All full
native and GGML outputs matched their respective prior 749-step replay
outputs byte-for-byte. Native remains numerically close but not
bit-identical to GGML; see `summary/accuracy.json`, which distinguishes
historical full reference and same-length matched reference. Short GGML
vs the historical full-length GGML prefix differs slightly, likely
because attention cache shape/capping differs with total evaluation
length; no claim of a verified mechanism. This does not represent an
observed thread-count numerical difference.

See `plots/lm-long-scaling.svg` and `plots/lm-long-latency-traces.svg`.
`summary/trials.csv` provides each run, `aggregate.csv` includes
median/min/max and raw CPU/steal metrics. Raw monitor files and per-step
CSV are in `raw/`.

**Follow-up, not performed:** the waiting-policy ABBA option in
`run_scaling.py --stage policy` would test default libgomp vs
OMP_WAIT_POLICY=PASSIVE at native8 with otherwise identical settings.
It could trade busy-wait rendezvous cost for wake-up overhead, so no
deployment recommendation until measured. Time budget was spent on the
18 primary controlled runs rather than claiming an unmeasured policy
optimization.
