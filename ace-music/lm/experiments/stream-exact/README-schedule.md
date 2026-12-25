# Exact target LM: dynamic projection scheduling

The production candidate is a **two-file opt-in patch on verified V1**,
not a new precision or model. Apply `schedule-v1-packed.patch` and
`schedule-v1-native.patch` to the six-header V1 target runtime. It
retains the original direct `schedule(static)` target projection loops
by default. Only when `LM_PROJECTION_SCHEDULE=1` is present do the
packed matrix `matmul` and grouped-output tile loops use
`schedule(runtime)`. Other loops and all FP32/integer model operations
are unchanged. Use `OMP_SCHEDULE=dynamic,8` for the currently favored
candidate. The eight is **16-row output tiles per OpenMP chunk**, not
tokens or audio duration.

The reason to test this on a shared VM is simple: all workers meet at
the end of each projection region, and a static range assigned to a
worker that runs more slowly can delay the rest of the team. Dynamic
chunks allow available workers to complete more of the remaining
tiles. This is a testable load-balancing hypothesis, not an attribution
of individual stalls to a physical host scheduler.

## Repeated same-process controls

The paired harness runs *two independent causal KV/GDN caches with the
same single packed target model*. Every existing forced token is
evaluated in both modes, changing only the projection schedule before
the forward; order alternates A→B and B→A. Weight memory addresses,
input IDs, model layers, 8 guest workers/CPU affinity 0–7 and output
head are fixed. Both outputs are checked byte-for-byte. All 128-step
pairs below compared 4,198,528 exact logits (and exact prefill).

| Test | Source | Static rate | Candidate rate | Wall speedup (total) | CPU speedup (total) | Median paired wall ratio | Shared steal |
|---|---|---:|---:|---:|---:|---:|---:|
| Runtime static→dynamic,8 | tune runtime-only | 19.412 | 21.592 | 1.112× | 1.110× | 1.151× | 7.79% |
| Runtime static→guided,8 | tune runtime-only | 19.843 | 21.169 | 1.067× | 1.071× | 1.072× | 7.12% |
| **Direct static→dynamic,8** | verified V1 production patch | 14.656 | 17.324 | **1.182×** | **1.163×** | **1.097×** | 14.45% |
| Direct static→runtime static | verified V1 production patch | 20.714 | 20.463 | 0.988× | 0.983× | 1.012× | 6.92% |
| Direct static→dynamic,4 | verified V1 production patch | 12.388 | 13.142 | 1.061× | 1.054× | 1.105× | 22.50% |
| Direct static→dynamic,16 | verified V1 production patch | 20.323 | 21.454 | 1.056× | 1.056× | 1.060× | 7.84% |

Rates in tokens/s; CPU speedup refers to process-accounted CPU seconds,
not hardware cycles. The relatively slow third run also had larger
host tails (per-token p95 176.6→149.2 ms); median wall 47.88→43.57 ms
and median CPU 383.08→349.46 ms show a useful improvement without
relying solely on the tails. The runtime-static control disproves
the concern that the first result was merely a static-runtime API
comparison artifact.

## Direct measurements of projection completion imbalance

A separate diagnostic ABI (`schedule-profile/`) adds per-thread wall
completion timestamps before the projection region's barrier, and
thread CPU time around the actual task loop. It retains the same model
and exact arithmetic, but profiling overhead and slightly different
parallel region structure mean its throughput is not the production
benchmark. It has its own paired run of 64 existing forced tokens,
2,099,264 logits for both paths and identical cache boundaries.

![Paired scheduling timestamps](results/schedule-profile.svg)

Both modes performed exactly **8,320 projection regions** and
**3,189,952 16-row tiles**: 130 regions and 49,843 tiles per token.

| Quantity over 64 forwards | Static | Dynamic,8 | Change |
|---|---:|---:|---:|
| Forward rate | 19.081 tok/s | 22.434 tok/s | 1.176× |
| Sum projection-region wall | 2.821 s | 2.359 s | −16.4% |
| Sum worker CPU inside tasks | 14.303 CPU-s | 14.006 CPU-s | −2.1% |
| Sum of completion spread (latest − earliest worker) | 1.503 s | 0.706 s | −53.1% |
| Sum estimated worker wait until latest finish | 6.633 thread-s | 3.603 thread-s | −45.7% |

The estimated wait is `Σ_workers(max(finish) − finish_worker)`,
summed over projection regions. It is a diagnostic of completion
imbalance *before the barrier*, not actual busy-spin CPU time,
hardware stall counts or measured host scheduling. Dynamic workers
performed uneven numbers of tiles (median per-forward sum of
max–min task count 25→4070); the tasks and numerical work themselves
did not change. This supports workload balancing as a mechanism:
projection wall improved substantially with nearly the same CPU
time doing tasks. Dividing task CPU time by eight gives a rough balanced-work time of
1.788→1.751 s, while observed projection region wall was
2.821→2.359 s; their gap shrank 1.033→0.608 s. This is consistent with
the completion imbalance diagnostic (estimated wait/8 shrank
0.829→0.450 s), but not an exact decomposition because CPU accounting
and wall time measure different things. The shared guest steal was
7.38%, and no physical CPU entitlement inference is made.

## Reproduction

Build from the production source or apply the two patches to immutable
V1. The opt-in header-level switch is read once at process launch; the
paired harness toggles it outside parallel regions only for diagnostics.

```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp schedule-v1/paired_schedule.cpp -o paired-schedule-v1
g++ -O3 -march=native -std=gnu++17 -fopenmp schedule-v1/target_verify.cpp -o target-verify-sched-v1
g++ -O3 -march=native -std=gnu++17 -fopenmp schedule-profile/paired_profile.cpp -o paired-profile
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8
export LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM_TILE8=1
taskset -c 0-7 python ../../../profiles/vm-scaling/lm/monitor.py paired-v1-dyn8 results/paired-v1-dyn8 -- \
  ./paired-schedule-v1 "$MODEL" "$INDEX" "$EXISTING_IDS" 128 direct dynamic:8 1
```

The ordinary one-model deployment flags for the candidate:
```sh
LM_STREAM=1 LM_PROJECTION_SCHEDULE=1 OMP_SCHEDULE=dynamic,8
```
with existing native flags above. Default (flag absent) preserves
original static. To test actual single-model 749-step ABBA, with
`run_variant.sh` and each trial independently cooperatively locked:
```sh
env -u LM_PROJECTION_SCHEDULE -u OMP_SCHEDULE LABEL=sched-v1-long STEPS=749 \
  VERIFY=./target-verify-sched-v1 CONTROL_FLAGS='LM_STREAM_TILE8=1' \
  EXPERIMENT_FLAGS='LM_STREAM_TILE8=1 LM_PROJECTION_SCHEDULE=1 OMP_SCHEDULE=dynamic,8' \
  bash run_variant.sh
```

No generated audio, raw token fixture or logit arrays are published.
Only numerical timing data, source, and summaries. ACE Music
https://acemusic.ai; model weights use separate Community License.

## Full 749-step single-instance ABBA

After the paired controls and load-imbalance diagnostic, the actual
single-model replay was run A→B→B→A (separate process per trial,
each acquiring/releasing the VM lock). Both modes use V1 and tile8.
The only experimental flags are
`LM_PROJECTION_SCHEDULE=1 OMP_SCHEDULE=dynamic,8`.

Rate includes writing the local comparison logits. Median and p95
per-token times are the measured forward-only section (excluding
comparison-file writes); CPU/token is the corresponding process CPU.
The surrounding benchmark hosts varied substantially, so both each
trial and conservative per-token metrics are reported.

| Trial | Schedule | Decode wall | Rate | Forward CPU/token | Forward wall p50 | Forward wall p95 | Forward CPU p50 | Guest steal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | direct static | 61.197 s | 12.239 tok/s | 590.08 ms | 51.78 ms | 315.11 ms | 413.96 ms | 13.01% |
| B1 | dynamic,8 | 48.833 s | 15.338 tok/s | 494.92 ms | 50.93 ms | 126.24 ms | 395.93 ms | 15.56% |
| B2 | dynamic,8 | 35.340 s | **21.194 tok/s** | 368.60 ms | 43.98 ms | 65.04 ms | 350.98 ms | 8.57% |
| A2 | direct static | 44.081 s | 16.992 tok/s | 459.31 ms | 52.12 ms | 96.68 ms | 414.91 ms | 9.56% |

* Arithmetic-mean observed rate 14.616→18.266 tok/s (**1.250×**).
* Mean forward CPU/token 524.70→431.76 ms (**1.215×**).
* Mean per-trial median forward wall 51.952→47.458 ms (**1.095×**);
  median CPU 414.44→373.46 ms (**1.110×**).
* Mean per-trial p95 forward wall 205.89→95.64 ms; large tails contribute
  significantly to the mean-rate gain.
* Guest aggregate steal mean 11.29% static versus 12.07% dynamic,
  i.e. the candidate did not benefit from a lower mean steal metric.
  Individual host intervals still differed; the same-process paired
  controls are the more direct evidence for a modest repeatable
  scheduling effect, and instrumented completion timestamps support
  the load-balancing mechanism.

Peak RSS was approximately 2.03 GiB in all four runs; the change does not
require a second packed model or any larger target weight representation.
The underlying interleaved V1 gain is separate. Do not multiply
speedups from dissimilar workloads or claim a universal combined
end-to-end music-generation speedup solely from these replay trials.

![Full replay ABBA](results/schedule-long.svg)

**Exactness check:** all four complete 750×32,801 output arrays
(including prefill last-head and every 749 forced continuation)
were byte-identical to the original historical native reference, not
merely to each other. That is 24,600,750 F32 values per trial and
98,403,000 compared across the four trials. The local arrays are not
published; the explicit comparison result and raw numeric timings are.
