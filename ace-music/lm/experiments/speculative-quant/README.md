# DSpark draft-only INT8 / INT4 and target width-2 kernel experiments

ACE Music https://acemusic.ai. This is an experimental continuation of the
native DSpark CPU diagnostic, not a production music generation pipeline.
New code uses the host repository's MIT license. Model weights are separately
governed by the official model's community license. No checkpoints, raw
logits, prompts, internal tokens, or audio are distributed.

The release architecture, selected weight download, exact sampling law,
and fixture-only audit methodology are described in the preceding
`lm-speculative` investigation. Official primary source:
[ACE-Music-V1-Flash drafter](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main/drafter),
[DSpark code](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/acemusic/backend/pytorch/nanovllm/dspark.py),
[speculative rejection policy](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/acemusic/backend/pytorch/nanovllm/speculative.py).
The 557,930,496-byte selected BF16 artifact, pinned HF revision
`24af681c6be59f85cca8213a898de2e0b854ea04`, SHA256
`7c35c00e50c5b4fc807fc9adc4527e65fe3993cea3da1c2d4501aaa599f3fef9`,
is reused read-only. The target model is the same Q5_K_M (Q6_K shared
embedding/head) checkpoint and exact native target arithmetic.

## Kernel

Each BF16 projection weight row is quantized independently in contiguous
groups of 32, 64, 128 or 256 elements. Symmetric signed weights
`[-127,127]` or `[-7,7]` are stored as unsigned values offset by 128 or 8.
Activations use symmetric group-wise signed INT8, dynamic scale, and exact
integer group sum. INT4 packs two adjacent four-element quads per byte,
rather than wasting a byte per 4-bit value.

The packed layout is one AVX512 VNNI output register for 16 independent
rows, with contiguous four-K-element lanes. For each group,

```
dot_u8s8 = Σ (q_weight + zero_point) * q_activation
dot_s8s8 = dot_u8s8 - zero_point * Σ q_activation
y += float(dot_s8s8) * scale(weight group) * scale(activation group)
```

The correction is integer-exact; group maxima bound dot accumulation
within int32. `vpdpbusd` accumulates; scales use FP32 FMA. Packed INT4
unpacks low/high nibble vectors with bitwise operations. B=1/2/4/8
reuse each packed vector across activation columns. Projection groups
share activation quantization and one OpenMP work distribution across
Q/K/V, K/V, and SwiGLU gate/up. No GGML graph is used. The draft retains
BF16-rounding semantics at output points and all original norms,
attention cache layout, Markov chain and tied target head. The draft
projection input is additionally quantized to A8; therefore the proposal
distribution q changes, and must be the **actual** distribution used in
rejection sampling. The target distribution p is unchanged.

The original experimental V1 layout (`draft_quant_v1.h`) used scalar
quantization and unaligned vector loads. The final implementation
(`draft_quant.h`) uses AVX512 quantization/packing and 64-byte-aligned
weight and scale blocks, without changing quantized values. Synthetic tests
on widths 1,2,4,5,8,9 and odd output row count 259 gave maximum absolute
difference **zero** vs a scalar integer-dot/dequant/FMA reference for all
INT8/INT4 × group32/64/128/256 combinations (both builds). Synthetic
relative RMS error vs BF16 original at G64: 0.00842 for INT8 and 0.10673
for INT4. These are not audio quality metrics; acceptance and p/q overlap
on real model contexts are the relevant measures.

## Configuration

- `DRAFT_WQ_BITS=0/4/8`: default BF16 / draft INT4 / draft INT8. Draft
  quantization is not a target quantization change.
- `DRAFT_WQ_GROUP=32/64/128/256`: input and weight group width.
- `DRAFT_FC_BITS`, `DRAFT_MARKOV_BITS`, `DRAFT_ATTN_BITS`,
  `DRAFT_MLP_BITS`: independent optional precision overrides. E.g.
  `DRAFT_WQ_BITS=4 DRAFT_ATTN_BITS=8 DRAFT_FC_BITS=8 DRAFT_MARKOV_BITS=8`
  keeps only the MLP projections at INT4. The Markov input table remains
  gathered BF16 (only one rank-256 row per proposal), and its output
  projection can be quantized.
- `DRAFT_Q_GROUPED=0`: disable projection fusion/grouping for diagnostic.
- `DRAFT_UNSHIFTED_NORM=1`: prior proposal-only alternate norm convention
  (empirically improved agreement); used in all comparisons here.
- `DRAFT_TEMP`: proposal-only temperature, target temperature remains 1.
  `DRAFT_TEMP_SCAN=1` measures alternative first-step overlaps against
  the same exact target p, outside the measured proposal-round stages.
- `LM_TILE2=1`: optional **target** packed projection B=2 kernel for
  width-2/3 verification. It shares weight loads across columns without
  changing per-column int/FMA order. No final-state snapshot policy changes
  are included here; that is a separate optimization. The target remains
  precisely the same Q5_K_M model. All flags are off by default except
  projection grouping where draft quantization is enabled.

Quantized weights are packed in RAM at startup, no extra serialized model
weights. The BF16 artifact is still memory-mapped for its retained
unquantized tensors. One-time pack time and peak RSS are reported
separately from per-round costs. No weight modifications are written.

## Tests and measurements

The synthetic integer test and every model invocation/compilation use
the shared exclusive benchmark lock. Benchmarks use 8 pinned vCPUs on
the same 9.7 GiB VM; `monitor.py` records wall and process CPU times,
guest aggregate/per-vCPU steal, and peak RSS. Per-round CPU time is
`CLOCK_PROCESS_CPUTIME_ID`, including all OpenMP worker threads. The
audit uses an existing 234-token prefix, 32 held-out fixed contexts
at stride 16, seed123; actual draft proposals, acceptance/correction,
target cache rollback and append are executed. The private audit copies
the target cache and advances only the saved context fixture; these
copy/fixture-update times are separately logged and excluded from the
round estimate. This is **not** a free-running speedup benchmark.
The model never emits a song or newly generated token sequence.
The first actual q branch is checked against target sequential logits and
hidden taps; corrected next-token logits must exactly match.

Build:
```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp test_quant.cpp -o test-quant
g++ -O3 -march=native -std=gnu++17 -fopenmp draft_audit.cpp -o draft-audit-quant-v4
g++ -O3 -march=native -std=gnu++17 -fopenmp target_verify.cpp -o target-verify-v4
g++ -O3 -march=native -std=gnu++17 -fopenmp rollback_check.cpp -o rollback-check-v4
```
`run_primary.sh` was executed with the original V1 quant kernel, then
`run_followup.sh` with aligned/vectorized final code and target B2 flag.
For exact V1 reproduction, substitute `draft_quant_v1.h` and the saved
`draft_audit_v2.cpp` / `draft_native_v2.h` before building in a separate
directory; those versions lack the final precision-override/timing flags.
Do not add any `*.f32` or downloaded artifacts to version control.
`summarize.py` emits numeric text-only CSV/JSON, including warm (all
rounds except first), CPU seconds, p95 and fixed-acceptance zero-proposal
ceilings. Width-2 known-future tests are verification-only upper bounds,
not actual speculative generation.

## Measured numbers

Primary controls (128 held-out sequential forward steps): 16.388 and
15.915 tok/s, mean **16.1515 tok/s** (guest steal 9.06 / 9.04%). All logits
exactly match the previous native target dump. The BF16 repeat shows
that process wall-time variation remains significant.

All times below are mean *warm* round stages (first round removed);
the actual proposal and exact target verification/rollback were executed.
The raw logs/JSON retain all-round results too. A single proposal at K1
can produce either one or two committed-equivalent output tokens.

| Candidate (K1) | Packed draft bytes | Accept / 32 | Mean first overlap | Proposal ms (CPU ms) | Target verify ms | Append ms | Warm equiv tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 A | 0 additional | 23 | .580785 | 19.87 (154.88) | 84.74 | 2.96 | 15.50 |
| INT8 G64 V1 | 287,453,952 | 22 | .582755 | 13.78 (107.37) | 85.67 | 1.66 | 16.13 |
| INT4 G64 V1 | 152,181,504 | 16 | .567589 | 10.51 (77.88) | 90.50 | 1.16 | 14.00 |
| BF16 B | 0 additional | 23 | .580785 | 26.35 (200.83) | 125.62 | 3.00 | 10.82 |
| INT8 G64 aligned, temp scan | 287,453,952 | 22 | .582755 | 11.84 (93.96) | 81.30 | 1.20 | 17.28 |
| Hybrid Q4 MLP / Q8 rest | 193,082,112 | 19 | .578494 | 9.81 (78.18) | 85.57 | 1.34 | 15.80 |
| INT8 aligned + B2 target | 287,453,952 | 22 | .582755 | 12.24 (95.92) | 91.03 | 3.21 | 15.15 |

INT8 V1 reduced proposal time by ~31% and proposal CPU seconds by ~31%
versus BF16 A; INT4 V1 cut them by ~47%/~50% but reduced actual sampled
acceptance. More compact hybrid improved overlap close to BF16, but
its actual 19/32 accepted draws were fewer than Q8 22/32. One shared
fixture plus one RNG seed does not establish a universal acceptance
difference; mean p/q overlap is less noisy than the actual sampled
prefix counts. Aligned/vectorized Q8 preserved the V1 overlap and
sampled acceptance exactly; measured pack time 0.552→0.106s. Its warm
proposal consisted of ~8.84ms trunk, 1.98ms tied Q6 head and 1.02ms
Markov output plus draw. The q temperature scan used the same target p
and actual q temperature=1 throughout; alternative p/q overlaps were
computed outside timed stages. Mean first-step overlap across the 32
contexts: .65 → .509605, .8 → .562587, .9 → .579030, 1 → .582755,
1.1 → .581036, 1.25 → .571928, 1.5 → .552854. Thus temperature=1 is
already best among tested proposals; no calibration gain found.

At the primary sequential mean, Q8 V1's measured warm round cost and
actual mean output count were essentially break-even (16.132 vs
16.1515 tok/s). Holding BF16's sampled mean accepted count fixed,
the same observed Q8 V1 timing would yield 16.442 tok/s; Q4 V1 would
yield 16.126, so the lower actual Q4 acceptance matters. The zero-proposal
counterfactual for Q8 V1 was 18.596 tok/s, not an unlimited speedup.
For BF16 repeat B, the observed verification tail means even a zero-cost
proposal could yield only 12.989 tok/s. These ceilings are conditional on
the measured other round-stage costs and acceptance, not hardware limits.

### Exact target B=2 specialization

Isolated teacher-forced width2 target verifier, 128 tokens, same
128-step context and full tap/snapshot recording, same target model:

| Packed target schedule | Decode | Forward only | Verification rate | Guest steal |
|---|---:|---:|---:|---:|
| Two B1 calls per tile | 5.510 s | 5.453 s | 23.230 tok/s | 8.85% |
| B2 shared packed loads | 4.890 s | 4.815 s | 26.174 tok/s | 8.80% |

**1.1267×** observed verification-only win, all 129×32,801 logits are
byte-identical between these and the prior sequential native reference.
In actual Q8 K1 B2 audit, median verify 75.30ms vs aligned-scan 79.39ms;
median verify process CPU 575.84 vs 616.96ms. However p95 wall tails
154.54 vs 91.67ms made mean full equivalent rate lower. Q8 K2+B2
accepted 24/64 and warm 13.34 tok/s; K2 is not the favored count.

### Combined run with independently verified snapshot patch

The separate snapshot optimization was supplied by the other agent
(`draft-speed-opt/target/native_lm.h`); exact source patch is included
as `combined_snapshot.patch` (original/post-patch source SHA256
`172558bfd37f6de3930c6a1398becdafd9d964464cf1169d9d8d96c265aff2d7` /
`e10d9e9024e22b7cbf10b2d07d8b165898372390782b31d0638df171ea4b4e4d`). It omits the redundant final-state
snapshot when keeping the full block already uses live cache and
parallelizes restoration of rejected suffix cache. It does not change
target numeric operations. Reproduce the combined experiment by copying
this source tree, applying `patch -p1 < combined_snapshot.patch` there,
building the audited executable, and running `run_combined.sh` with the
appropriate paths. The additional `combined_audit_check.patch` checks
both the first actual branch and first genuinely rejected branch; that
extra check is separate from performance data. To reproduce, apply both
patches to the copied tree, compile `draft-audit-combined-check`, then use
`run_combined_check.sh` (the 5-context audit uses the same seed123 and
observed rejection at the fifth context).

Combined flags: Q8 G64 aligned, unshifted norm, `LM_TILE2=1`,
`VERIFY_SKIP_FINAL=1`, `VERIFY_PARALLEL_KEEP=1`. Same 32 contexts:
22/32 accepts, overlap .582755. All-round **16.055 tok/s**, warm
**16.445 tok/s**. Fresh immediately bracketing sequential controls
12.984 and 15.165 tok/s (mean 14.0745): observed +14.1% all/+16.8% warm
versus their mean. Warm median round 86.32ms, p95 209.6ms, median target
verify 73.51ms, mean rollback 0.395ms. Peak RSS 3,057,564 KiB, guest
steal 8.29%. The previous stable control reached 16.388 tok/s, so this
does **not** establish a robust >1.1× speedup over native sequential;
VM variability and independent-context audit limitations remain.
The separate 5-context combined correctness audit executed both an
actual full acceptance (accepted=1) and a genuine rejection (accepted=0).
For each case batched target logits and five hidden taps were identical to
sequential, and the next-token logits from restored accepted state were
identical to sequential (all max abs errors = 0). No target weight or
target math precision reduction is involved.

Conclusion: the strongest supported candidate is INT8 draft + exact
B2 verifier + skip-final/parallel rollback, with observed improvements
in proposal and verification and a modest measured wall-time upside
under a bracketed run. Keep experimental and retain sequential fallback
until free-running inference and broader independent inputs are tested.
INT4/hybrid reduce draft footprint but did not improve actual accepted
throughput in these tests. The verified exact target primitives and
draft weight quantization are independently useful; no claim is made
about whole-pipeline audio generation time or audio fidelity.
