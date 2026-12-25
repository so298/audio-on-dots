# Exact native target LM — load-interleaved Q5_K / Q6_K kernels

ACE Music https://acemusic.ai. Experimental CPU-target kernel sprint;
new code MIT, model weights licensed separately by the official
[ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
No model weights, private fixture IDs, raw target logits, new music,
audio, or waveform data are distributed. The target is precisely the
existing Q5_K_M checkpoint and native looped Qwen3.5 implementation,
not a lower-precision substitute.

## Motivation and design

The previous Astra ultra sprint already tested packed tight VBMI bitstreams,
high-bit mask packing, distributed wider row groups, expanded uint8 weights,
direct GGUF reading/exact reduction, persistent worker pools, huge pages and
several fused elementwise paths. None established a reliable single-token
speedup; do not re-label those as new wins. The earlier whole-model numeric
projection stream read ~1.34 GB of released-format weights each forced
token, ~26.7–27.4 GB/s useful bytes per warmed kernel pass versus
~44.6–48.0 GB/s simple scan of the packed weights. Reducing redundant
loads/unpacking and dependency chains without increasing weight footprint
is a useful next experiment.

This variant shares the exact integer group computation and blockwise
FP32 update with the prior packed native target:

- **Q5_K**: each 16-output × 256-input block stores eight interleaved
  slices. Each slice has one 64-byte high-bit vector adjacent to four
  low-nibble vectors, supplying two neighboring groups from each low
  vector. In the single-column kernel each high vector is loaded once
  and used across all eight groups; eight independent VNNI accumulators
  break the original serial one-group dot-product dependency. Wider
  column kernels process groups in chunks to limit ZMM register pressure.
  Original half d/dm scale bits are retained and exactly converted to
  float. Each block occupies 2880 bytes rather than 2944 (both use exactly
  the same 5-bit weight integers, scales/mins and Q8_K activation).
- **Q6_K**: each slice stores one high-bit vector and two low-nibble
  vectors; four group dots consume them together before advancing.
  Six-bit weights decode with shifts/masks/ternary logic and exact
  centering by 32×activation sums. Per-block size remains 3392 bytes.
- **Small batch**: explicit B=2 (preceding verified change) plus new
  B=3 and B=5 kernels share loaded weight vectors across the corresponding
  query columns. The group integer sums are order-independent within
  bounded int32, and per-column FP32 block FMA order is unchanged.
  B=3/5 avoid splitting a verification block into B=2+1 or B=4+1.
- No target model weight, scale, integer quantization, activation
  vector normalization, hidden-state semantics, output head rows, or
  precision has changed. No speculative draft changes here.
- New packed layout is optional and allocates only that representation,
  not both; a paired microbench deliberately allocates both to verify
  correctness and compare real-weight streams under one process.

The experiment uses flags `LM_STREAM=1`, `LM_TILE2=1` (previously
verified), `LM_TILE_ODD=1` (B3/B5), and optional `LM_STREAM_TILE8=1`
to test broad prefill tile sensitivity. Stream layout defaults to
B4 prefill chunks to reduce register pressure. Unset LM_STREAM and
LM_TILE_ODD to retain the preceding native kernel. All comparisons
keep LM_PACKED=1, LM_GROUPED=1, LM_NOZERO=1, LM_TILE=8 and the same
8 worker/affinity policy.

## Reproduce exactly

From this directory (use a disposable checkout for the historical source reconstruction below), obtain the model weights under their own license and set absolute paths for the local model, index and replay fixture. The monitor script is in the repository; raw input fixtures/outputs are not published. The free-running pipeline in [full-e2e](../../../pipeline/full-e2e/README.md) reproduces actual sampling without the saved forced-token fixture.

```sh
# Restore the preserved V1 initial header/probe filenames in the scratch checkout.
cp packed_stream_v1.h packed_stream.h
cp quant_v1.h quant.h
cp stream_pair_v1.cpp stream_pair.cpp
g++ -O3 -march=native -std=gnu++17 -fopenmp target_verify.cpp -o target-verify-stream
g++ -O3 -march=native -std=gnu++17 -fopenmp stream_pair.cpp -o stream-pair
g++ -O3 -march=native -std=gnu++17 -fopenmp rollback_check.cpp -o rollback-check-stream
python inspect.py "$MODEL" > model.idx
```

CPU requirements: AVX512F/BW/VL/VNNI/BF16, FMA, F16C. Same supported
ACE Music target geometry as prior native, 24 physical layers and 32
visits, with 32,801 music-stage output head rows. Every heavyweight
compilation and model benchmark held the cooperative shared exclusive
`/tmp/ace-bench.lock`. `monitor.py` captures aggregate/per-vCPU steal,
wall time, process CPU and peak RSS; the target harness additionally
reports per-forward process CPU and per-step wall/CPU percentiles.
The measured VM exposes nine logical CPUs; deliberately eight workers
pinned to CPU IDs 0–7 across all trials.

The paired model-weight stream probe uses **synthetic activations only**:
```sh
OMP_NUM_THREADS=8 AM_CPU_THREADS=8 OMP_DYNAMIC=FALSE LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_TILE_ODD=1 \
  taskset -c 0-7 python ../../../profiles/vm-scaling/lm/monitor.py stream-pair results/stream-pair -- \
  ./stream-pair "$MODEL" model.idx
```
It constructs both packed representations and checks every unique actual
projection, then runs the actual layer visit order (including repeated
loop layers) ABBA twice per tested width. This isolates weight stream and
numeric kernel costs, not an autoregressive model runtime. CPU seconds
include active OpenMP workers; host scheduling and cache state vary.

`run_screen.sh` performs paired 128-step sequential baseline + new
variant, same held-out fixture and all logits. `run_long.sh` uses the
749 previously saved forced IDs after the same 234-token prefix.
`run_widths.sh` verifies dedicated B2/B3/B5 target blocks, full tap and
snapshot capture, on the saved fixture. Those rates are **known-future
verification-only upper bounds**, not free-running/speculative token
generation speed. The raw per-step logits in local *.f32 files are
only for exact comparison and must not be committed. `summarize.py`
produces text-only numeric summaries and `plot.py` generates a static
SVG. Set environment MODEL/IDX/FIXTURE/MONITOR for your research paths.

Parent uses separately maintained snapshot rollback improvements and
real end-to-end harness; this is kernel-level experimental evidence,
not a substitute for those integrated tests.

## Initial exact interleaved result (V1, completed 12:04 JST)

For exact reproduction of this first tested candidate, in a separate
scratch checkout copy `packed_stream_v1.h` to `packed_stream.h`,
`quant_v1.h` to `quant.h`, and `stream_pair_v1.cpp` to
`stream_pair.cpp`; build/run as above. Subsequent source variants add
optional experimental correction/tuning flags and do not alter these
preserved initial binary/log results.

Whole released-model projection stream, 152 unique matrices / 202
actual visit-order projections, exact raw format bytes 1,339,185,296
per input-width stream. Unique packed storage old 1,059,945,984 vs new
1,040,662,016 bytes (−1.82%). Observed cold packing 0.705/0.343 s.
All 606,241 / 1,212,482 / 1,818,723 / 3,031,205 FP32 projection outputs
at widths 1/2/3/5 were byte-identical, max abs error0.

| Width | Legacy mean wall | Interleaved mean wall | Wall ratio | Process CPU ratio |
|---:|---:|---:|---:|---:|
| 1 | 139.671 ms | 113.777 ms | 1.228× | 1.238× |
| 2 | 87.884 ms | 69.765 ms | 1.260× | 1.219× |
| 3 | 55.352 ms | 61.181 ms | 0.905× | 0.918× |
| 5 | 71.032 ms | 67.469 ms | 1.053× | 1.059× |

Two paired ABBA passes per width in one process; dual packed representations
in the same probe and fluctuating host VM service mean absolute bandwidth
was unusually low (e.g. width1 10.7 vs 13.3 useful GB/s means), not a
platform bandwidth claim. Width3 is a regression in this initial probe,
so do not assume a universal width win.

### Sequential native paired replay (128 / 749)

All four short and all four long arrays match the saved previous native
reference bit-for-bit. Each long result compares 24,600,750 FP32 logits.
Same 234-prefix, saved forcing IDs, full 32,801 music-stage head, original
Q5_K_M target; all 8-worker flags matched except new stream layout.
No sampling.

| Steps | Trial | Tok/s | Forward CPU ms/token | Decode matvec ms/token | Guest steal |
|---:|---|---:|---:|---:|---:|
|128|legacy A1|13.314|573.673|66.248|10.96%|
|128|stream B1|16.234|473.103|53.727|13.23%|
|128|stream B2|14.576|527.022|60.434|12.23%|
|128|legacy A2|12.618|604.538|69.059|11.00%|
|749|legacy A1|10.970|670.093|78.937|14.58%|
|749|stream B1|17.328|448.602|49.473|9.63%|
|749|stream B2|16.531|465.562|51.662|10.43%|
|749|legacy A2|12.363|615.233|70.459|12.51%|

128 ABBA mean 12.966→15.405 tok/s (**1.188×**), mean forward process
CPU 589.105→500.062 ms/token (**1.178×**, CPU time −15.1%).
749 ABBA mean 11.6665→16.9295 tok/s (**1.451×**), mean forward process
CPU 642.663→457.082 ms/token (**1.406×**, CPU time −28.9%).
Neither rate is free-running E2E music generation. In the longer
comparison legacy trials had more guest steal than stream trials; even
forward CPU includes worker spinning/stalls and is not a pure hardware
cycle counter. The shorter pair has independent supportive evidence
despite stream trials having higher measured steal. Absolute stable
earlier native reference was around 17.2 tok/s; new 16.93 mean does not
establish a universal 1.45× over the earlier environment. Still, same
session paired 128/749 and actual projection stream indicate meaningful
exact improvement worth further validation. Early stream prefill used
smaller default B4 to manage registers and often took longer than legacy
B8; profile prefill independently rather than hiding it.

The public initial snapshot excludes auxiliary local .f32-named per-step CSVs; the aggregate numeric summary, run logs and SVG are included. Regenerate per-step timings by running the harness.

[Optional exact tied-head packing reuse](README-head-reuse.md): 401.2 MiB less packed storage when both plan and ABC request overlapping Q6_K prefixes, byte-identical tested projections. No benefit when ABC is disabled.

[Further exact tuning](README-tuning.md) — bandwidth analysis, width/prefill kernels, mask/correction negatives, and one-model dynamic scheduling checkpoint.
