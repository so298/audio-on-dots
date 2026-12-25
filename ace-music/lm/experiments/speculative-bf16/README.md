# DSpark exact BF16 CPU drafter optimization

ACE Music https://acemusic.ai; new code uses the host repository's MIT license.
This is an experimental extension of the earlier `lm-speculative` native
DSpark diagnostic and prior exact native target LM. Checkpoint:
[ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash),
official HF commit `24af681c6be59f85cca8213a898de2e0b854ea04`; retained drafter
payload SHA256 `7c35c00e50c5b4fc807fc9adc4527e65fe3993cea3da1c2d4501aaa599f3fef9`.
Target Q5_K_M, drafter BF16, existing target embedding/head tied quantized table
(unchanged approximation of the official BF16 proposal). No weights, audio,
token IDs, raw logits, probabilities or private prompt/token sequences are
distributed. All tests consume the existing fixed fixture or synthetic tensors.

## What changed

The previous unshifted-norm BF16 runtime (proposal-only convention) is the
control. Flags default OFF, so control can be reproduced without changing the
target/draft distribution or selecting a different weight precision.

* `DRAFT_ROW_BLOCK=1`: direct AVX512 DPBF16 row groups, 4×1/4×2 and 2×4/2×8
  (rows×token columns). Each BF16 activation load feeds multiple independent
  output-row accumulators. Exact DPBF16 order per row, same horizontal
  reduction and BF16 output rounding as before. No expanded or quantized
  weight copy. For T1 some shapes are memory-bound and speedup isn't universal.
* `DRAFT_FUSE_KV=1`: fuse K/V (append and anchor) and QKV block projections,
  one activation packing and a shared OpenMP team. Q remains all block rows;
  K/V remain anchor-only for the block, preserving visibility. Shared BF16
  activation registers feed both projection matrices in paired dot kernels.
* `DRAFT_FUSE_GATE=1`: share packing and activation loads for MLP gate/up,
  round each matrix output, apply baseline BF16-rounded SiLU and product
  immediately, omit redundant up buffer. Preserves rounding at every boundary.
* `DRAFT_FUSE_ELT=1`: exact RMS+BF16 rounding per row and fused residual-add/
  BF16-round, avoiding separate vector sweeps.
* `DRAFT_ROPE_CACHE=1`: cache BF16-rounded sin/cos for each position once per
  block/append; no trig approximation.
* `DRAFT_DIRECT_MARKOV=1`: direct BF16 row-block rank-256 Markov projection,
  then original BF16-round + addition + round, without a full bias Mat.
* `DRAFT_TILE_BF16=1`: earlier one-output-row, multicolumn kernel, retained as
  an explicit ablation/control (do not combine with row block).
* `VERIFY_SKIP_FINAL=1`: target verifier does not store an extra GDN delta/
  convolution-tail snapshot of the final verified position. The live cache
  already holds it and keep(count) is no-op. For width T, snapshots need only
  T−1 positions; this removes one full state copy per recurrent visit.
* `VERIFY_PARALLEL_KEEP=1`: after serial validation, copy retained recurrent
  state / shrink attention KV independently per visit using OpenMP. Does not
  change cache state, hidden taps, logits, target math or acceptance.

No INT8 or INT4 conversion of drafter weights, no changes to target
quantization, rejection law, sampler, target weights, or math in verifier.
The new kernels are literal CPU implementations, not speed estimates.

## Reproducing

Linux x86-64 GCC14.2, AVX512F/BW/VL/VNNI/BF16, FMA, same supported CPU as prior
native implementation. Eight workers pinned to logical CPUs 0–7 and common
VM benchmark lock. Previous benchmark environment:
`OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8`.
No fast-math or changed reduction flags. Model/checkpoint/index/fixture stay
outside this folder. `run*.sh` accept TARGET, IDX, IDS, DRAFT, DIDX, MONITOR
environment overrides (default relative to the original research tree).
The monitor acquires `/tmp/ace-bench.lock` per measured process, records CPU
time, guest steal, RSS and wall; don't nest locks.

```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=gnu++17 -fopenmp draft_audit.cpp -o draft-audit-opt'
# The snapshot flags are off by default in this same source; the earlier build
# used an identical math path before adding the optional snapshot change.
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=gnu++17 -fopenmp draft_audit.cpp -o draft-audit-snap'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=gnu++17 -fopenmp target_profile.cpp -o target-profile'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=gnu++17 -fopenmp kernel_bench.cpp -o kernel-bench'
bash run.sh smoke
bash run.sh ablations
bash run-target-profile.sh
bash run-k1-repeat.sh
# model and index are from the previously fetched exact BF16 drafter payload
OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE taskset -c 0-7 python "$MONITOR" bf16-kernels results/bf16-kernels -- ./kernel-bench "$DRAFT" "$DIDX"
python summarize.py results
```

`draft_native_original.h`, `draft_audit_original.cpp`, and
`target/native_lm_original.h` preserve the starting source for review.
`draft-audit` uses P234 existing prefix, 32 distinct held-out contexts stride
16, seed123, sampled release music recipe, K1 or K4. Actual proposal,
verification, rejection correction, rollback and append are timed. Extra
trial cache copy and teacher-forced fixture progression are separately timed,
excluded from equivalent production-round cost. All rounded block and Markov
logit rows are hashed in transient memory; no tokens or logits saved.
`AUDIT_CHECK=1` verifies that batch and corrected next logits/taps match
sequential target output at the actual first drafted branch/rejection.
A digest is a reproducibility check, not a mathematical proof of equality
for all future inputs. The kernel test additionally performs direct memcmp
against baseline rounded output for every call.

The target profiler (16 contexts, same prefix and stride, widths 2/3/5) is
teacher-forced known-future verification only, not a proposal-speed claim.
It captures actual taps, rollback snapshots, and all logits, profiles trunk
matrix time (excluding head), shared quantized output head, GDN, attention,
other, and restore. Each possible keep boundary is verified against sequential
next logits/taps on the first corresponding context. Hashes cover the complete
logits/taps and retained cache across all contexts. Extra audit progression
and cache-copy/trace hashing are not counted in verifier-stage times.
The kernel microbenchmark uses real selected BF16 matrices and synthetic
BF16-rounded activations. Within a process, order rotates per repetition
between baseline, tiled and optimized variants. Eleven warm paired repetitions
(exclude first), all output bytes checked. Repeated input matrices are more
cache-resident than the full 532MiB drafter; do not extrapolate their isolated
speedups directly to the whole proposal or decoder.

## Initial exact BF16 results

All K4 ablations reproduced draft trace `80340268ff693725`, 32 accepted
of 128 proposals, first-step overlap 0.580785. All K1 runs in the first pair
reproduced `056236453003a825`, 23 accepted of 32. Branch batch logits, taps and
corrected next logits had maximum error zero in each check. 32 held-out
contexts are sufficient for controlled same-fixture checks, not universal
quality/performance across arbitrary songs.

| K | variant | proposal mean ms (warm) | median ms | warm equiv tok/s | guest steal |
|---:|---|---:|---:|---:|---:|
|4|baseline|38.12|34.50|12.67|8.67%|
|4|tiled|36.44|30.51|11.14|11.87%|
|4|rows|38.69|29.06|10.57|11.05%|
|4|fused (without row block)|30.94|29.05|12.86|8.77%|
|4|all BF16 optimization|26.88|26.36|12.48|10.31%|
|1|baseline|44.78|23.29|8.27|21.08%|
|1|all BF16 optimization|22.25|17.30|14.38|9.82%|

K4 complete proposal mean improved 1.42× in the all-on pair, median 1.31×.
Matched-nearer-steal fused-only pair had proposal mean 1.23× and only a
1.015× warm equivalent throughput ratio. The rows-only run had improved
median but not mean due to tails. K1 first pair VM steal and target verifier
times differed markedly (153.55 vs 92.29ms); don't claim the large whole-round
ratio as drafter speedup. Prior same-fixture native sequential controls
13.80–15.60 tok/s; no robust speculative E2E win established here.

Aggregate K4 per-stage profile (includes cold first round; FC/KV also include
append after actual commit and fixture-only advance): gate/up 0.733→0.233s,
down 0.352→0.149s, QKV 0.156→0.082s, append FC 0.256→0.133s, KV append
0.144→0.087s. Shared target head 0.084→0.083s unchanged. Markov direct fused
bias-add profile 0.072→0.084s did **not** robustly improve in this complete
audit, despite faster isolated row kernel on that selected shape.
The all-on profile is not a controlled individual feature attribution.

### Isolated kernels (median paired speedups on real selected BF16 matrices)

| Projection | T=1 | T=2 | T=4 | T=8 |
|---|---:|---:|---:|---:|
| gate/up fused | 1.20× | 1.21× | 2.03× | 1.93× |
| down rows | 0.96× | 1.48× | 2.26× | 2.12× |
| Q rows | 1.01× | 1.58× | 1.65× | 1.55× |

FC append rows T1/2/16: 1.09×/1.49×/1.85×.
Markov row block T1: 1.27×. A T1-only row-block speedup is not universal;
baseline may be preferable for some single-column shapes. All variants
checked byte-for-byte, including the 32801-row Markov tail. See
`results/kernel-summary.csv` for details.

### Reversed K1 repeat and combined verifier experiment

The first K1 pair was strongly affected by VM load. A reverse-order repeat
had nearly equal steal: all-on 8.44%, baseline 8.87%.

| K1 variant | proposal warm mean/median ms | target verify warm mean ms | warm equiv. tok/s | guest steal |
|---|---:|---:|---:|---:|
| all BF16 (repeat first) | 17.56 / 17.52 | 89.53 | 15.23 | 8.44% |
| baseline (repeat second) | 20.12 / 19.48 | 84.38 | 15.53 | 8.87% |
| all BF16 + snapshot skip/parallel rollback | 28.44 / 18.40 | 143.78 | 9.59 | 13.26% |

The more comparable K1 pair shows a 1.146× proposal mean speedup (1.112×
median) and no end-to-end gain; target time varied independently. Both
current warm throughputs are within the prior 13.80–15.60 sequential control
range. The combined experiment also passed the exact proposal trace,
accepted 23/32, and all actual first-branch numerical checks. Its mean
rollback time across all rounds (including no-op full accepts) was 0.557ms
versus 1.828ms in the repeated all-BF16 no-snapshot-optimization run. However,
slower target verification in the combined trial obscured that improvement;
it did not demonstrate a speculative speedup.

### Target verifier profile, logits/taps/snapshots preserved

Separate 16-context known-future profiling at widths 2/3/5 (corresponding to
K1/K2/K4) with **all target logits, all required hidden taps, and actual
rollback snapshots included**.

| Width | variant | verify warm mean / median ms | trunk matvec ms | head ms | GDN ms | attention ms | other ms | rejected-prefix restore ms | RSS GiB | guest steal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|2|baseline|120.86 / 91.51|97.13|4.19|8.08|8.08|3.39|5.66|2.167|11.51%|
|2|snapshot optimized|99.39 / 87.99|78.61|3.58|6.96|6.55|3.68|3.09|2.142|10.76%|
|3|baseline|106.13 / 96.73|84.95|3.14|7.00|7.16|3.88|5.07|2.197|9.66%|
|3|snapshot optimized|132.79 / 121.59|100.92|3.62|12.98|8.49|6.77|1.76|2.174|11.78%|
|5|baseline|108.89 / 107.92|80.21|2.99|10.70|7.99|7.00|5.18|2.254|7.96%|
|5|snapshot optimized|106.70 / 100.64|79.12|3.11|10.31|7.74|6.43|1.29|2.229|9.09%|

All verifier logits/taps and retained-cache traces matched across each
pair:

| Width | logits/taps FNV64 | retained cache FNV64 |
|---:|---|---|
|2|6c12bea018f5bcbf|ac3d68cf6ff7b3a6|
|3|c5920da123131bbb|e932d652f2576797|
|5|1808cf76ebb30465|00147e2f7b5287d9|

Every keep boundary 1..width was checked against sequential target
evaluation on a fixture context, including the no-op full acceptance
case. Across all 2+3+5 checks per variant, logit/tap/next-logit max abs
difference was 0. The rejected-prefix restore time decreased by factors
1.83×, 2.88×, 4.03× at widths 2,3,5, respectively. Peak RSS fell by
about 24–26 MiB across all widths (one full recurrent snapshot per visit).
The overall verifier mean/median differences are not solely attributable
to snapshot changes; most compute is trunk matvec (~79–101ms), where
snapshot flags have no effect, and VM timing varies. The quantized shared
output head (~3–4ms) is not the dominant target cost. Retain the exact
snapshot optimization as an independent optional primitive.

## Conclusion
Keep optimizations as independently reversible exact runtime options.
For larger K the fused gate/up and row-block BF16 dot kernels are useful;
K1 is already substantially constrained by streaming the BF16 weights, and
several single-column shapes do not benefit from row grouping. Better
proposal acceptance or target batched matvec throughput is likely a larger
lever than further elementwise tuning. This work neither proves a universal
speedup nor changes model quality. No measured robust whole speculative
throughput win versus native sequential controls; keep sequential decoding
the default until a representative repeatable improvement is demonstrated.

`results/audit-rounds.csv` and `results/verifier-rounds.csv` contain the
concise per-round timing breakdowns, while summary CSVs retain warm means,
medians, CPU/steal and exactness checks. `plot.py results` recreates the
text-native SVG summary; no audio or private media is used.
