# ACE-Music DiT exact CPU optimization, phase 2

Extends the previously validated independent Ultra C++ backend. No GGML/BLAS/
oneDNN dependency in native code, same ACE-Music-V1-Flash Q5_K_M GGUF, exact
Q8_K activation quantization and IEEE FP32 accumulation conventions. No new
weights, alternate precision, sampling, audio rendering or music generation.
Benchmarks use the same existing 750-frame latent, deterministic diagnostic
caption/lyric token IDs (P166/L12), flow time .55, sequence length930. New
flags default OFF; earlier native implementation remains available separately.

## Opt-in paths
- `DIT_QUANT_FAST=1`: four independent max-abs chains, preserve first maximum
  sign and original inverse scale and RNE. Use VNNI integer reductions on
  packed signed bytes for subgroup sums instead of individual full-vector
  horizontal reductions. Exact finite input arithmetic; nonfinite/overflow
  scale cases use old path where detected.
- `DIT_NOZERO=1`: write-first allocator only for fully overwritten Q8 and
  AP16 activation panels. Explicitly zero padded token lanes. No uninitialized
  recurrent state or partial accumulators. Remove redundant output allocation
  before token-lane Q6 projection.
- `DIT_DIRECT_QPACK=1`: produce token-lane Q6 panels directly from FP32 by
  quantizing 16 rows in a worker-local scratch tile, preserving the exact
  existing transpose; no global Q8 activation intermediate.
- `DIT_FFN_FUSE=1`: paired Q5 gate/up exact VNNI projection, same compatible
  SiLU/multiply, produce one 256-channel Q8 activation block per token tile and
  directly create AP16 down-projection panels. Avoid full FP32 T×6144
  intermediate and separate global Q8/transpose. Only Q5/Q5/Q6 geometries
  divisible by256; debugging tensor dumps fall back to the unfused path.
  `DIT_FFN_TBLOCK` (default96) is aligned to both 16-token transpose and
  chosen gate/up microtile. This is producer locality, not approximate math.
- `DIT_PANEL_ACC=1`: preserve exact FP32 accumulation in registers across
  short K-blocks for output-lane Q5/Q6 M≤8 (same integer and FP reduction).
- `DIT_PAIR_ACC=1`: same idea for paired Q5 gate/up M≤4. Tune with
  DIT_PAIR_KBLOCK, DIT_PAIR_M, DIT_PAIR_TBLOCK; applies also to fused FFN.
- `DIT_TURN_ACC=1`: token-lane Q5/Q6 kernels M≤12 keep FP partial sums across
  DIT_TURN_KBLOCK (default2). Earlier default Q6 M16 still selectable and does
  not use this new path. Tune DIT_TURN_M, DIT_TURN_TBLOCK, DIT_GROUPS.
- `DIT_ATTN_BATCH=2|4`: batch queries for each noncausal GQA head, reuse key
  and transposed value loads. Exact four-lane dot reduction tree, same softmax
  per-query accumulation and scalar tail. Causal text encoders use old path.
- `DIT_SCAN_PAIR=1`: adjacent state-row recurrence register tile shares K/Q
  loads, preserves same per-row operation and reduction tree. Experimental;
  initial whole profile suggests slower, see later ablations.
- `DIT_CACHE_BF_WINDOW=1`: cache invariant BF16 proj_in suffix (source, mask,
  time mark) in the model window, repack only changing target prefix per flow
  evaluation. Same BF16 dot reduction order. Does not precompute/reassociate
  partial sums. Model/window usage is sequential; mutable native prefix
  is not safe to share across parallel calls (native Model already not
  thread safe).
- `DIT_ROPE_CACHE=1`: precompute exact trig values along original successive
  angle recurrence, reuse by positions across heads/layers/flow evaluations.
- `DIT_GDN_CONST=1`: precompute exp(A_log) per head once, same arithmetic.

The entire source used by the first candidate is frozen for E2E integration.
Later experiments are in another folder. BF16/FP32 and model quantization
remain unaltered. No approximate option included.

## Build and reproduce
GCC14.2, Linux x86-64 AVX512-VNNI/BF16/AVX512F/BW/VL; ordinary
`-O3 -march=native -std=c++17 -fopenmp`, no fast-math or forced preferred
vector width. Shared lock per heavy build or benchmark. Default model/index/
latent paths refer to previously existing experiment artifacts and can be
overridden by MODEL/IDX/LATENT/MONITOR. The baseline is prior Ultra binary,
not a new model or previous unoptimized GGML. The diagnostic fixture locally
writes FP32 outputs only to compare hashes, then deletes them. Source release
has no model weights, latent arrays, hidden text encoder arrays or audio.

```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp quant-test.cpp -o quant-test'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-ultra2'
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp local-bench.cpp -o local-bench'
bash run-local.sh
RUNS=3 bash run-velocity.sh screen-base-r1 baseline DIT_PROFILE=1
RUNS=3 bash run-velocity.sh screen-all-r1 candidate DIT_PROFILE=1 DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_DIRECT_QPACK=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_SCAN_PAIR=1 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_TURN_ACC=1 DIT_TURN_M=8 DIT_TURN_KBLOCK=2
```

Prior immutable Ultra flags DIT_TURN=2, DIT_PAIR=1, DIT_SCAN_VALUES=0,
DIT_NORM_VECTOR=1, time .55, 8 CPU workers, are set by run-velocity.sh.
The monitor records process wall/CPU/RSS/VM-steal per acquisition. Local
benchmarks reuse selected real model matrices or synthetic input tensors
and check all output bytes directly (not audio). For whole-pipeline replay
the original generic solver flags should stay unchanged, only the native
bridge TU compiled -march=native (historical latent equality depends on
that application compilation mode). This standalone source preserves bridge
Model/Window API; Window BF16-cache field is internal.

## Initial acceptance screen

Quant unit: 65,536 deterministic finite blocks including ties, zeros and
wide scales; all bytes of scales, Q8 codes, subgroup sums, and paired sums
identical. Direct Q8→AP16 packing: 12 paired repetitions, byte-identical all
panels. Neither isolated hot-cache timing consistently improved in this run
(quant paired median0.98×, direct pack0.95×), so treat these as memory/packing
mechanisms, not proven standalone speedups.

Actual fixed T750/P166/L12 velocity, one cold+two warm per process, profile
enabled in both. Entire prompt, lyric and velocity tensors bit-identical
(SHA256 and byte counts matched previous Ultra):

| | Prior Ultra | All-on phase2 |
|---|---:|---:|
| Cold velocity incl. packing | 8.300s | 7.096s |
| Warm1 | 4.441s | 3.770s |
| Warm2 | 3.932s | 3.533s |
| Warm median | 4.186s | 3.652s |
| Process wall | 19.074s | 16.373s |
| Guest steal | 8.08% | 7.42% |
| Peak RSS | 3.531GiB | 3.546GiB |

Warm throughput ratio 1.146×, entire process ratio1.165×, single paired
screen (not yet repeated and not full AB3/whole song). New all-on flags
are suitable for exact same-input E2E *testing*, not an unconditional
default. Initial warm layer profile:
FFN 1.644→1.435s, GDN matvec0.812→0.746s, attention matvec0.205→0.158s,
attention nonmat0.719→0.379s, GDN nonmat0.528→0.741s. GDN paired scan likely
a regression, to test independently. Profile categorization and paired
VM limitations should be preserved.

## Isolated ablations (fixed real matrices or synthetic attention/state)

All tested local outputs remained byte-identical. Paired median (excluding
first observation) of projection-kernel timing on selected real weights:
Q5 panel-acc M4/KB2 1.12×, M6/KB8 1.14×, M8/KB2 1.19×, M8/KB4 1.16×.
Some variants regressed; Q6 turn-acc M8/KB2 0.92×, M12 variants ~0.95–0.98×.
The fused FFN producer results were noisy (baseline outliers); actual
whole-velocity FFN time fell 1.644→1.435s with all-on flags. Direct pack
and pair-acc-only cases were not reliably faster. See local-summary.csv.

Attention synthetic S930, D256, 8 heads: batch2 90.85→74.12ms median,
1.226× paired; batch4 94.98→52.06ms, 1.871× paired, all exact. This is
consistent with the real nonmat attention profile improvement.
GDN scan pair64 0.994× paired, pair32 1.054× (noise), pair128 0.942×,
and actual all-on profile had slower GDN nonmat; pair scan is experimental,
not the preferred tuned path.

The reversed-screen candidate (`run-tuned.sh`) disables direct separate
qpack, GDN pair scan, Q6 turn-acc and restores original Q6 M16, retains
the fused SwiGLU producer and other structural exact flags. The phase2
source itself remains immutable for the original all-on E2E reproduction.

### Reversed tuned screen (second whole-velocity pair)

Bit-exact all three output arrays again. New tuned config disables separate
direct qpack, scan pair, Q6 turn-acc/M8; retains Q5 register ACC and fused
FFN/attention/cache features. Candidate first, old Ultra second.

| Metric | Previous Ultra | Tuned phase2 |
|---|---:|---:|
| Cold velocity | 11.261 s | 8.242 s |
| Warm samples | 5.696 / 4.807 / 4.734 s | 3.871 / 3.935 / 3.804 s |
| Warm median | 4.807 s | 3.871 s |
| Process wall | 30.182 s | 22.349 s |
| Guest steal | 11.75% | 9.01% |

This pair's medians favor tuned phase2 by 1.242×, but the old baseline was
slower than in the first pair and VM steal differs. The original all-on pair
showed 1.146×. These two whole-velocity comparisons support meaningful
improvement over the previous Ultra but do NOT establish that tuned is
faster than all-on (not paired head-to-head) or that 1.5× is achieved.
The exact all-on configuration has subsequently passed full 8s and 30s
AB3 original-latent parity in the separate integrated application testing.
The phase2 source remains unchanged; further graph/packing experiments
are separately versioned. The numeric CSV and SVG distinguish both pairs.
