# Further exact CPU target-LM tuning

Companion to [README.md](README.md), whose immutable V1 packing remains
the validated starting point. This directory contains **experimental,
opt-in** kernels and diagnostics. All comparisons use the same released
Q5_K_M target checkpoint, fixed existing token fixture (234-token
prefill, 128 or 749 teacher-forced continuation steps), music head
`row0=248044, rows=32801`, and 8 guest workers pinned to CPUs 0–7 unless
otherwise stated. No lower target precision, new output sequence, model
weight changes, or audio artifact. ACE Music https://acemusic.ai; model
weights governed separately by their Community License.

## Why target Q5 and not just thread count?

`model_breakdown.py` uses tensor names/dimensions/types from the GGUF
index and the actual 32 layer-visits (repeated middle block) to calculate
per-forced-token projection bytes. These are logical data volumes, not
hardware counter samples.

| Type | Executed projections | Raw bytes | Stream-packed bytes | MAC-equivalents |
|---|---:|---:|---:|---:|
| Q5_K | 183 | 1,136,132,096 | 1,161,953,280 | 1,652,555,776 |
| Q6_K | 19 | 203,053,200 | 205,012,480 | 247,531,520 |
| BF16 | 48 | 3,145,728 | 3,145,728 | 1,572,864 |
| Total | 250 | 1,342,331,024 | 1,370,111,488 | 1,901,660,160 |

Q5 accounts for 84.8% of packed projection bytes. The paired
kernel/scan experiment (`scan/stream_scan.cpp`, real matrix visits)
reads 1.367GB of packed Q5/Q6 per pass: stream-layout projection kernel
median 27.27 GB/s physical packed bytes, pure scan median 40.85 GB/s,
best scan 42.14 GB/s. The corresponding weights-only scan time is
around 33–34 ms/forward (roughly 30 tok/s), before attention, GDN,
normalization, scheduling and computation. This is a *conditional
comparison* on this VM's observed scan behavior, not a hardware
ceiling. Legacy scan was affected by much greater host tails and should
not be used to assert an absolute memory bandwidth improvement. No
performance counter or host topology measurements are claimed.

## Width and prefill

All actual target replay outputs below matched the prior native
reference byte-for-byte, including known-future verification with taps
and recurrent snapshots enabled for widths 2–5. These rates are
verification only, not accepted speculative generation throughput.

| Width | Legacy split | Legacy dedicated | Stream V1 dedicated |
|---:|---:|---:|---:|
| 2 | — | 21.635 tok/s | 24.177 tok/s |
| 3 | 30.358 | 34.940 | 37.934 |
| 5 | 43.463 | 40.432 | 41.629 |

The single width-2 pair shows 11.7% throughput, 358.78→327.12 ms
process CPU per token and median round 81.9→71.97 ms. Width 3 dedicated
the extra column rather than a second traversal of that weight matrix:
CPU/token 254.66→219.59→206.91 ms; p50 round 93→77.62→74.6 ms.
Width 5 direct was not better than the best split on this actual
workload despite isolated projection similarity, so keep it
experimental.

For the actual 234-token prefill, tile 4 vs tile 8 is a separate
same-packed-weight test. With taps the last music head and all taps
(2,428,961 floats) were byte-identical. In warm alternating A/B/B/A
prefills tile 4 averaged 1.90858 s / 14.6607 CPU-s, tile 8 averaged
1.74744 s / 13.5127 CPU-s (1.092x wall, 1.085x CPU). Cold packing is
excluded from this comparison. Opt in with `LM_STREAM_TILE8=1` on V1.

## Alternative exact integer kernels

`tune/packed_stream.h` includes the following independent experiment
flags, off by default. When using any test set these before native model
construction/prefill; they select the packing as well as kernel.

* `LM_STREAM_MASK5=1`: transpose each 64-byte high plane into eight
  64-bit mask registers, same bytes, eliminate per-group mask tests.
  `LM_STREAM_MASK6=1` does the analogous two masks for Q6.
* `LM_STREAM_CORR5=1`: pack the 8 minimum-scale bytes per output lane
  into two VNNI-friendly 4-byte vectors. Q5's correction
  `Σ min_g * sum_g` is a small integer dot. Split each signed int16 sum
  into signed lower byte and high carry (`s=lo+256*hi`) or use the
  offset representation. `LM_STREAM_PREP_SUMS=1` prepares these bytes
  once in existing Q8-block padding. `LM_STREAM_SIGNED_LO=1` selects
  carry-correct signed lower byte.
* `LM_STREAM_CORR6=1`: factor Q6 centering,
  `Σ scale_g*(dot_g-32*sum_g) = Σ scale_g*dot_g - 32*Σ scale_g*sum_g`,
  and calculate the second exact signed integer dot.
* `LM_STREAM_Q5_GROUP` / `LM_STREAM_Q6_GROUP`: alternate groups per
  tile, trading register pressure against high/low-vector reuse.
* `LM_STREAM_PREFETCH`, `LM_STREAM_PREFETCH_STRIDE`,
  `LM_STREAM_PREFETCH_T0`: explicit next-block prefetch candidates.

The integer factoring avoids overflow for the represented Q5/Q6 and
Q8-group ranges; the per-256 block FP32 conversion and accumulation
order remains exactly the same. Whole-model real-weight synthesized
activation checks matched every float at widths 1, 2, 3, 5. Individual
shape checks and same-address whole-model tests further showed that
some isolated matrix kernel wins disappear when streaming all model
weights. Overall, the baseline V1 8 groups at B1 was preferable to
forcing Q5 group2/4. Q6 group2 at width2 shows an isolated CPU advantage
and remains a candidate. Explicit software prefetch was not a
reliable win under observed host variability. See all raw numeric
logs, `summarize.py`, and paired means/medians.

The Q5 mask short ABBA gave 9.577 / 16.204 tok/s base versus 18.367 /
17.684 candidate. The first control had severe host stalls; the
1.398x arithmetic-mean rate is **not** controlled evidence of a
stable 40% speedup. For that reason a second test uses two independent
model/cache instances in one process and alternates the order of
actual one-token target forwards A→B/B→A. It compares each output
float byte-for-byte, reports only numeric timing/offset/count, and
holds host conditions close over time. Since this has two packed
weight copies resident (RSS ~3.0 GiB), it is a useful sensitivity
diagnostic, not the exact single-instance deployment.

| Same-process 128-step pair | A tok/s | B tok/s | A/B total CPU | Median wall A→B | Exact logits |
|---|---:|---:|---:|---:|---:|
| Q5 mask vs base | 10.012 | 10.154 | 1.001x | 54.72→53.12 ms | 4,198,528 |
| Signed Q5+Q6 correction vs base | 17.221 | 16.753 | 0.978x | see raw pair | 4,198,528 |

The mask trial had 17.45% guest aggregate steal with large tails;
its paired-ratio median was only 1.012 wall, 1.006 CPU. The signed
corrections pair was a slight regression in mean time, despite
integer exactness, so do not enable them by default. A separate
reversed-order pair and combined mask/correction diagnostic are
maintained as additional evidence.

## Reproducibility

Build standalone experiments with native CPU flags, OpenMP, C++17:
```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp tune/stream_pair.cpp -o stream-pair-tune
g++ -O3 -march=native -std=gnu++17 -fopenmp tune/stream_tune.cpp -o stream-tune
g++ -O3 -march=native -std=gnu++17 -fopenmp tune/target_verify.cpp -o target-verify-tune
g++ -O3 -march=native -std=gnu++17 -fopenmp paired/paired_replay.cpp -o paired-replay
```
`run_variant.sh` records per-trial environment and runs single-model
ABBA exact rollout (local numerical arrays excluded from publication).
For same-process replay:
```sh
OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 \
LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM_TILE8=1 \
taskset -c 0-7 python ../../../profiles/vm-scaling/lm/monitor.py paired-mask5 results/paired-mask5 -- \
  ./paired-replay "$MODEL" "$INDEX" "$EXISTING_IDS" 128 '' 'LM_STREAM_MASK5=1' 0
```
The pair harness accepts a whitelist of per-packed-layout flags,
captures packing before measurement, and uses the same Q8 correction
preparation for both modes when needed. That prevents lazy static
quantizer configuration from silently mismatching the two copies;
it also means the same-process correction test includes preparation
in both modes (small shared cost). The ABBA single-model test measures
the actual separate configurations.

Use monitor-provided guest CPU counters and process CPU time, never
nested lock calls. Each benchmark acquires/releases the cooperative
lock independently. `publish_timings.py` copies only validated numeric
per-step timings to descriptive `.steps.csv` names. Keep the actual
checkpoint, tokenizer/fixture, raw logits/taps, audio and binaries out
of git.

### Additional paired experiments (checkpoint)

The signed-correction single-model ABBA also completed, 16.967 / 16.514
tok/s base versus 17.633 / 14.983 candidate (mean 16.741→16.308;
CPU/token 461.4→478.8 ms, all exact). This confirms that the algebraic
rewrite is not a stable throughput win by itself.

A more promising independent change is dynamic scheduling of **only
packed projection and grouped-linear tile loops**, leaving all model
arithmetic and other graph scheduling unchanged. The first
`schedule/paired_schedule.cpp` test compares `schedule(runtime)`
static vs dynamic,8, toggling the runtime schedule before each
actual target forward. Unlike mask/correction pairing, the two cache
instances share **one** packed model. Both schedules used the same
weight addresses and exact logits (4,198,528 floats).

| Static → dynamic,8 | Rate | CPU speedup | Median paired wall ratio | Median paired CPU ratio |
|---|---:|---:|---:|---:|
| 128-step one-model paired (preliminary) | 19.412→21.592 tok/s | 1.110x | 1.151x | 1.109x |

The paired run's aggregate guest steal was 7.79%, not two separate host
intervals; p95 wall 73.78→72.90 ms. This does not itself isolate host
preemption as the cause, but dynamic chunks can reduce load imbalance
in a shared VM. The first comparison has runtime static on both paths;
a production candidate patch against verified V1 preserves the actual
original direct-static default and independently validates direct-static
versus runtime dynamic. Adoption requires the latter and full 749-step
single-instance comparisons.

The fixed B1 hot kernels (`hot1/`, no per-block group hint/prefetch
branch) were exact on 1,818,723 synthetic real-weight projection
values. Mean CPU suggested gains from avoiding one tail, but median
CPU speedups were 0.913x (Q5 hot), 1.005x (Q6 hot), 0.999x (both):
do not promote from this result. Separate AVX512-VL 256-bit diagnostic
is being evaluated.

Finally, `quant-opt/quant_pair.cpp` independently verified 294,912
Q8 quantized blocks, including signed absolute-max ties, zeros,
subnormals, Inf and NaN. The vector ordered-max and first-match scan
preserves the scalar max sign and rounding. The alternative PSADBW
byte-sum checks for invalid/saturated values and falls back to the
original int32 reduction. Synthetic 6,144-value vectors ×4,096:
median CPU scalar 78.24 ms, vector max 28.11 ms (2.78x), SAD-only
72.19 ms, both 38.90 ms. This is an isolated activation quantizer
microbenchmark, not 2.78x whole LM. Only vector max advances to actual
paired target replay and real prefill; SAD-only is not favored.

### Completed supplemental kernel screens

* Reversed same-process Q5 mask test (7.14% shared steal):
  18.959→18.481 tok/s, CPU speedup 0.992×, all 4,198,528 logits exact.
  Adding signed Q5/Q6 correction to the mask mode in another paired
  trial: 15.904→16.306 tok/s (1.025× wall, 1.035× CPU), exact. Since
  mask itself did not repeatably beat unmasked V1, this is not a stable
  combined improvement over V1. Retain experimental flags, default off.
* Same-packed-weight AVX512-VL / 256-bit VNNI diagnostic
  (`hotvl/`) checked 3,637,446 real-weight projection values,
  byte-identical. Q5 256-bit lane halves were slower (mean CPU
  speedup 0.770×, median 0.910×), Q6 alone approximately neutral
  (0.994× mean, 0.973× median), both 0.821× mean. Reusing 512-bit
  lanes is preferable on this VM/stream layout. The fixed B1 hot
  specialization also failed to show a repeatable gain. No unsupported
  claim about actual AVX downclock frequency.
* Exact vector Q8 maximum path advanced to real paired target replay:
  18.786→19.094 tok/s, CPU speedup 0.999×, all 4,198,528 logits exact.
  A four-warm-prefill comparison was exact but had extremely high
  measured aggregate/assigned vCPU steal (43.93/48.34%); mean wall
  speedup 0.919×, CPU 0.979×. Thus the 2.78× microbenchmark speedup
  did not establish a whole-LM improvement. Default scalar max retained.
* The major further finding was projection **scheduling**, not changing
  quantized arithmetic: see [README-schedule.md](README-schedule.md).
  Opt-in direct V1 dynamic,8 passed exact actual target tests.
