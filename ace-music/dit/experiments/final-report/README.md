# DiT CPU optimization: evidence and limits

ACE-Music-V1-Flash release DiT Q5_K_M, Q8_K activations, strict FP32
per-output arithmetic and same solver. Dot VM x86-64 AVX512
F/BW/VNNI/BF16 (no AMX), 8 workers, shared-vCPU variability.
Use existing fixed diagnostic tensors and actual authorized replay
conditions, no added audio or model precision change. Local kernel
results, full-velocity diagnostics, and actual AB3 replay are distinct
measurements. Never use isolated warm shape gains as an E2E claim.

## Work accounting

At the diagnostic T750/P166/L12, backbone S=930 tokens (two additional
conditioning tokens). Actual 2D projection matrices counted from GGUF:

| Group | Weight type | Elements | 2 × S × elements |
|---|---|---:|---:|
| FFN | Q5_K | 767,557,632 | 1.427657 TOP |
| FFN | Q6_K | 138,412,032 | 0.257446 TOP |
| GDN | Q5_K | 377,487,360 | 0.702126 TOP |
| GDN | BF16 | 1,179,648 | 0.002194 TOP |
| GQA | Q5_K | 84,934,656 | 0.157978 TOP |
| GQA | Q6_K | 3,145,728 | 0.005851 TOP |
| Total | | 1,372,717,056 | 2.553254 TOP |

This is **per velocity**, not 16-step total. 16 evaluations of a
30s single-window solver are about 40.852 TOP projection arithmetic
at this sequence length. Excludes nonlinearities, normalization,
projection scale correction, QK/AV, GDN state etc. Six GQA layers'
QK+AV add nominal 42.5 GOP at S930. Not physical instruction count.
Measured VM INT8 VNNI microbench 2.785 TOP/s gives compute-only lower
bound 0.917s for 2.553 TOP, ignoring actual mixed arithmetic, quant
packing, memory and scheduling, so not a prediction.

## What changed

- Earlier Ultra: strict native DiT reached byte parity, Q5 panel/GDN
  and Q6 token-lane hybrid, original solver bridge. See experiment
  `ultra` and integration records.
- Phase2 `ultra2`: exact fast quantization, nozero Q8/AP, direct
  qpack option, fused Q5 gate/up -> Q6 down producer, batched GQA,
  cached invariant BF16 input suffix, RoPE/decay constants and K-block
  options. Initial paired previous Ultra warm4.186→3.652s (1.15×),
  exact; reverse tuned comparison4.807→3.871s (1.24×, differing steal).
  Full actual 30s/15-step/16-eval AB3 replay with all-on source
  exactly matched prior 96,000 FP32 latent values, plan and music
  tokens. DiT65.894s wall including lazy packs, 466.096 CPU-s.
- Phase3 `ultra3`: SIMD exact Q5/Q6 weight pack (byte exact resident
  fields). Local Q5 gate KPanel11.84→6.74ms and Q6 WB16.31→7.20ms
  noisy but positive. Full fresh phase2-tuned vs all-on phase3
  cold8.286→7.312, warm3.743→3.723, process21.924→19.983s,
  same hashes, similar steal. Graph-only dynamic ablations neutral;
  retain tuned graph and use exact SIMD weight prep candidate.
- Kernel lab: exact hand-allocated ASM and grouped/VBMI variants
  across 104 selected shape configs. Median CPU ratios0.960 ASM Q5,
  0.859 ASM Q6, 0.974 grouped single, 0.949 grouped pair, 0.834
  VBMI compact. Best isolated Q5 pair1.124× CPU; compact layout −41.5%
  bytes per resident panel but slower. No broad speed default.
- Phase4 `ultra4`: exact F32 write-first/graph and BF16 small dual
  projection fusions, NaN poison parity; same-model graph combined
  CPU1.005×, wall0.988× neutral. Guarded allocator micro audit exposed
  per-element static-init check overhead (zero-init3.37× slower
  than std vector, nozero3.71× slower). Startup-global options
  restore default init and isolate true write-first.
- Phase5 `ultra5-q5ffn`: extend fused producer to 13 Q5-down layers.
  Selected actual layer10 S930 CPU1.123×; T49 padding CPU1.241×,
  all exact. Whole exploratory CPU1.030×, wall0.970×.
  Clean minimal port `ultra5-strict` same-model A/B neutral:
  CPU1.005×, wall0.966×; do not set Q5 extension as speed default.
  Frozen strict5 tuned+SIMD pack (Q5 extension OFF) is the selected
  actual C/D application candidate. Full diagnostic exact.
- Optional THP and global-nozero experiments: separate fresh ABBA
  results, no changing C/D snapshot or approximation.

## Throughput interpretation

For the minimal strict5 same-model A/B, Q5 extension off median
warm3.442s / matrix2.384s yields nominal 0.742 TOP/s whole velocity
and 1.071 TOP/s matrix region. Q5 extension on3.588s / matrix2.453s
yields 0.712 /1.041 TOP/s. Same exact model. These ratios are
denominator-specific logical throughput, not hardware VNNI utilization.

The 1.5× improvement target relative to prior ~4.0–4.2s/velocity
would require ~2.67–2.8s. The completed exact modifications have
not demonstrated that warm target. VM scheduling noise can change
wall time and CPU spin/barrier overhead; alternate order, CPU seconds,
steal and output exactness are all reported. Smaller local kernels
may be cache-resident and cannot predict complete 24-layer graph.

## THP advisory evidence (phase `ultra5-thp`)

Same strict5 binary, fresh 3-call ABBA, Q5 extension fixed ON in both
arms (only packed-weight THP differs). Actual `AnonHugePages`
zero→0.852–0.865 GiB. All output hashes exact. Minor page faults
1,168,526–527→833,072–836,623 (−28.6%), median system CPU
7.276→5.598s (−23.1%), RSS ~3.536 GiB in all arms. However pair
warm wall ratios1.024/1.015 and CPU0.989/1.035; process wall
1.018/0.988, cold wall0.980/1.098. Thus reduced OS work is real,
latency essentially neutral under current paired evidence. No
additional aligned allocator or production THP default warranted.

## Startup-global allocator evidence (`ultra5-alloc-opt`)

The synthetic guard audit identified real default-construction overhead:
startup-global nozero11.644ms CPU vs standard22.682ms vs old guarded
84.187ms (32×2M float allocate+overwrite). Full actual fixed diagnostic
NaN poison exact. Fresh ABBA with only F32 nozero flag changed (Q5
extension, pool and exploratory phase4 graph OFF) remained exact
in all three output arrays. Pair1 warm wall0.900× and CPU0.996×;
pair2 wall0.923× CPU0.957×. Cold ratios0.865/1.230 inconsistent.
Peak RSS ~3.551GiB. Thus fixing micro-level overhead does not
demonstrate actual whole-velocity nozero gain. Keep F32 write-first
off and original standard allocator for the selected application
runtime. No additional allocator variant.

## Final actual AB3 application comparison

The integration agent measured three full strict 30s / 15 solver
steps / 16 velocity evaluations using the same authorized replay
conditions (T750/P166/L12). Old anchor is previous Ultra2 all-on,
C and D use stable strict5 tuned + SIMD weight prep, Q5 extension
OFF, THP OFF, F32 custom allocator absent. Main application solver
kept original generic compiler flags and precision. **All three
runs matched all 96,000 FP32 final latent elements exactly, all
750 music codes and plan.**

| Actual DiT stage | Wall | Process CPU | CPU equivalents | Logical 40.85 TOP / wall | Guest steal |
|---|---:|---:|---:|---:|---:|
| Old anchor Ultra2 | 61.745s | 438.34s | 7.10 | 0.662 TOP/s | whole process 9.21% |
| C strict5 | 58.974s | 413.82s | 7.02 | 0.693 TOP/s | stage 7.39% |
| D strict5 | 79.285s | 488.41s | 6.16 | 0.515 TOP/s | stage 12.50% |

DiT stage includes lazy/setup and actual solver calls, not isolated
warm matrix timing. Old-anchor / mean(C,D) = 0.893× wall, 0.972× CPU.
C is modestly faster, D is slower. Steal association does not establish
causation. Thus the final exact DiT contender **does not demonstrate
a robust actual-solver improvement over the previous Ultra2 anchor**,
despite positive cold weight-pack unit results and earlier stage
optimization vs the older native kernel. No 1.5× stage claim.
Preserve the proven previous backend as fallback; keep newer
experiments opt-in with full exactness/reproducible measurements.

The application stage timing and latent parity are reported by the
separate integration agent; see the actual E2E integration
checkpoint for raw provenance. Do not mix this with isolated
diagnostic velocity medians or audio-generation cost.

## Practical conclusion

Keep exact selected kernel/graph paths, cold SIMD packing option,
and the original sampling/solver semantics. On this VM the remaining
substantial gains should be targeted at bottlenecks demonstrated by
whole-graph profiling rather than indiscriminately enabling local
kernel variants. Precision was never changed. The VAE improvement
in the wider project is reproducible; the final DiT tranche is
primarily exact negative/neutral evidence and a clearer performance
ceiling, not an additional net speedup.
