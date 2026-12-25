# ACE-Music DiT native phase 3: exact SIMD weight prep + graph scheduling

This is a separate continuation of the exact phase2 Ultra backend. The
previous source/flags are frozen for the already validated 30s actual AB3
application run. Q5_K_M model, Q8_K activation quantization, per-output
integer and FP32 reduction order, solver, text/music codes unchanged.
No new generation/audio. Existing fixed latent + deterministic diagnostic
conditions only. All new flags default OFF.

## Changes

- `DIT_WEIGHT_PACK=1`: SIMD unpack stored Q5_K/Q6_K nibble/bit planes into
  32 codes at a time. Q5 output-lane KPanel uses 4×4 dword transposition to
  populate 16-row VNNI panels directly; Q6 token-lane WB uses contiguous
  AVX2 decode and VNNI sum of signed codes for exact zero-point correction.
  Integer scales/mins, signedness, FP16→FP32 scales, off and all resident
  bytes unchanged. Full 16-channel output panels use SIMD, tails retain
  original scalar path. No expanded model-file copy, no changed quant.
- `DIT_ATTN_HEADGROUP=1` with `DIT_ATTN_BATCH=4`: batch the four query
  heads at a single token sharing one GQA K/V head (rather than four
  temporal queries of one head). Q and output strides are contiguous
  head-sized rows; same exact dot and softmax. Noncausal only, as before.
- `DIT_GDN_FUSE=1`: combine the depthwise 4-tap rounded convolution and
  compatible vector SiLU into one channel-register pass. Same separate
  FP32 multiply/add taps (no new FMA). Combine post-RMS vector SiLU on z
  and multiplication by recurrent output, avoiding redundant z write/read.
- `DIT_GDN_REVERSE=1`: reverse-direction backbone GDN projects normalized
  h in original chronological order, indexes convolution taps in reverse
  chronological order, preserves the scan's reversed logical recurrence,
  and writes raw query and gated output to their original-order rows.
  a/b decay/beta reordered to scan order. Avoid full h, mixed and query
  reversal copies. Per-row projection and scan math remains unchanged.
  Shape/debug dump fallback remains on old path; no change to causal
  text encoder direction.

The previous phase2 flags can be used unchanged. The exact whole-velocity
graph flag tests use the tuned phase2 configuration: DIT_QUANT_FAST=1,
DIT_NOZERO=1, DIT_FFN_FUSE=1, DIT_ATTN_BATCH=4, DIT_CACHE_BF_WINDOW=1,
DIT_ROPE_CACHE=1, DIT_GDN_CONST=1, DIT_PANEL_ACC=1, DIT_PAIR_ACC=1,
DIT_PAIR_KBLOCK=2, prior DIT_TURN=2, DIT_PAIR=1, DIT_SCAN_VALUES=0,
DIT_NORM_VECTOR=1; previous Q6 M16 and single-row GDN scan.
Stage3 extra flags DIT_WEIGHT_PACK=1 DIT_ATTN_HEADGROUP=1 DIT_GDN_FUSE=1
DIT_GDN_REVERSE=1. Check paired results before switching defaults.

## Building and reproducing
Linux x86-64 GCC14.2, AVX512VNNI/BF16/F/BW/VL etc; ordinary
`-O3 -march=native -std=c++17 -fopenmp`, no fast-math.
All heavy work per-process shared lock, monitor logs retain VM steal and
CPU time. Prior baseline binaries and model/index/latent files reside
outside source bundle. Scripts accept environment path overrides.

```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp weight-pack-test.cpp -o weight-pack-test'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-ultra3'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp velocity-ablate.cpp -o velocity-ablate'
python "$MONITOR" weight-pack-unit results/weight-pack-unit -- ./weight-pack-test "$MODEL" "$IDX"
bash run-phase3.sh
bash run-ablate.sh
bash run-cold.sh
```

The local weight pack test uses existing actual Q5/Q6 matrices and compares
each KPanel/WB against the scalar packing fields/bytes, including all codes
and signed zero-point correction. Six rotating paired repetitions per
matrix/layout, first excluded in medians. No output tensors saved.
Standalone velocity path uses T750/P166/L12/S930, .55 exact flow time,
8 workers, fixed same diagnostic ids/codes/existing latent. Output hashes
compared, raw output immediately removed. Native logs now include per-velocity
process CPU seconds as well as wall. These are not whole-song timings.

`velocity-ablate` pairs two dynamic graph configurations in one warmed model
process, initializes separate windows as needed, keeps identical native
packing geometry (Q6 M16; static quant/nozero flags same), alternates order
over 3 pairs by default. It checks direct memcmp against the baseline full
velocity in memory on every trial; records wall, process CPU, mat wall,
integer call count. No raw tensors written. This controls page-cache and
weight-packing variation better than fresh process comparisons, though VM
steal still varies. Cold pack cannot be measured this way (already packed)
and uses fresh paired processes. Do not compare warm ablation CPU seconds
to cold process CPU seconds.

## Initial acceptance data

Weight packing unit: all scalar vs SIMD KPanel/WB comparisons exact.
Representative wall medians (first pair excluded) and paired speedups
vary with VM scheduling:
- Backbone gate Q5 KPanel 11.84→6.74ms, paired2.87× (noisy).
- Backbone down Q6 token-lane WB16.31→7.20ms, paired2.06×.
- Backbone small v Q6 WB0.963→0.133ms, paired7.61×.
- Text gate Q5 KPanel2.744→0.152ms, paired21.75× (small shape, overhead).
The very large small-shape local ratios are not model-stage speedup claims.

Initial phase3 actual velocity candidate: all three output arrays SHA256/
byte-size identical to both prior tuned phase2 and prior Ultra baseline.
Warm3.639/3.723/3.845s, median3.723; CPU per warm velocity
25.446/25.554/26.733s; cold7.312s including lazy pack; full process19.983s,
guest steal8.30%, peak RSS3.54GiB. Text encoders0.790/0.431s.
Warm GDN nonmat profile mean0.590s, compared to prior tuned screen0.714s
(different processes; not isolated evidence). Paired current phase2 baseline
and within-process graph ablations are needed to choose a robust configuration.

## Matched full screen and graph ablation results

Same fixed fixture, model/threads/32-bit result, one fresh process per set:

| Setting | Prompt + lyrics | Cold velocity | Warm median | Process wall | Process CPU | Steal |
|---|---:|---:|---:|---:|---:|---:|
| Phase2 tuned | 2.206s | 8.286s | 3.743s | 21.924s | 140.948s | 8.13% |
| Phase3 all-on | 1.221s | 7.312s | 3.723s | 19.983s | 125.168s | 8.30% |

All output arrays exact. Faster setup and cold velocity are consistent
with exact SIMD weight prep local tests; warm graph improvement is
negligible. The full-process pair also changes graph flags; this does
not isolate causal packing speedup. `run-cold.sh` is a reproducible
packing-only fresh-process ABBA extension; not included in these
initial measured results.

Reusing one model, identical warm packed layouts, alternate dynamic
flags; three timed pairs per ablation, every output exact:

| Variant | Paired wall ratio | Paired CPU ratio | Guest steal | Interpretation |
|---|---:|---:|---:|---|
| GDN fusion + logical reverse | 1.021× | 0.987× | 7.65% | flat |
| GQA same-token headgroup | 1.193× | 1.130× | 16.71% | unstable/high steal; baseline 4.15–9.87s |
| Both together | 0.990× | 1.011× | 9.81% | flat |

Do not infer a robust speed default from an isolated high-steal outlier.
Graph flags remain opt-in experiments. SIMD weight packing is a useful
cold-initialization candidate with exact resident byte equality; retain
the prior phase2 warm graph configuration until later compound A/B.

See `results/phase3-overview.svg` and raw summary/round CSVs. No raw
tensor output or model data included.
