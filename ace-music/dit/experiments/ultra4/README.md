# Native DiT phase4: producer fusion and write-first FP32 allocation

Exact Q5_K_M model, Q8_K activations, same FP32 arithmetic and diffusion
conditions as previous Ultra. The diagnostic uses pre-existing authorized
latent and deterministic synthetic conditioning tokens, no new generation.
All flags optional; no model-file quantization/format change.

## Implemented components

- `DIT_BF_SMALL_FUSE=1`: build Q8_K and round-to-nearest-even BF16
  normalized h representations per 256-wide block in one parallel
  region; the BF16 GDN in_proj_a and in_proj_b output rows share this
  packed input and one OpenMP region. Dynamic sequence tiling exposes
  more jobs (16 output channels otherwise provide only 2 groups each).
  Dot arithmetic and output order unchanged.
- `DIT_BF_SPLIT=1`: for narrow BF16 matrices, split the 8-token tile
  range among additional worker jobs rather than limiting parallelism
  to output-channel groups. Each dot stays identical.
- `DIT_NORM_FROM=1`: produce the normalized tensor directly from input,
  avoiding a whole copy before multiplication, same checked FP32 RMS.
- `DIT_FFN_NORM_Q8=1`: when existing fused FFN path applies, combine
  residual add and RMS normalization with per-256-channel Q8_K
  quantization in local scratch. Preserve all FP32 multiplies and
  Q8_K rounding; no full normalized h allocation. At this phase the
  fused FFN path covers Q6-down layers only.
- `DIT_NOZERO_F32=1`: allocator default construction starts FP32
  lifetime without writing zeros for write-first workspaces. Required
  padding is explicitly zeroed. Explicit value initialization
  (including `V(n,0.f)`) is preserved.
- `DIT_REUSE_F32=1 DIT_POOL_MB=64`: thread-safe exact-size free buffer
  cache for allocations ≥1 MiB, total retained bytes capped at 64 MiB.
  Reuse cannot change logical output initialization. Guard clears pool
  after Model members are destructed. Per-run hits/misses/peak logged.
- `DIT_POISON_F32=1`: diagnostic only; overwrite all default-constructed
  float buffers with NaN rather than zero/no-init. Tests missing writer
  assumptions on a real full-velocity fixture. Not a performance mode.
  This is not a formal proof over every model/shape/allocation path.

The previous phase3 exact SIMD weight packing is included. The previous
graph ablations are independently switchable and not enabled in the
phase4 matched comparison. Defaults retain old behavior when flags
are unset. **Unset** the allocator flags rather than setting them to 0;
they are tested by presence and cached at program startup.

## Diagnostic exactness

8 workers, T750/P166/L12 (S930), flow time 0.55, actual release model.
NaN-poisoned phase4 full path checked two velocity calls, prompt and
lyric encoders. SHA256 of all three FP32 output arrays matched previous
strict tuned native (see `results/f32-poison-hash.json`). No raw tensor
is distributed. Pool 344 hits / 287 misses / peak 66,080,768 B; max RSS
3.579 GiB. Warm diagnostic 3.80987s, not a speed claim under poison.

## Reproduction

GCC14.2, x86-64 AVX512F/BW/VNNI/BF16, Linux, no fast-math. Build one
process under shared lock (monitor acquires lock itself for each test):
```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-nozero'
```
Set MODEL, IDX, LATENT and MONITOR to already-authorized local inputs and
the included lock-aware monitor.py. `run-nozero.sh` reproduces the phase4
screen when prior phase2/phase3 workspace binaries and hashes exist;
`run-velocity.sh LABEL candidate [ENV=VALUE ...]` runs this phase's
standalone harness. The graph/profile logs report cold packing,
warm velocity time, total CPU seconds, guest steal and max RSS.
`summarize.py` derives CSV without raw arrays. Candidate performance
must be compared to the same controls, not NaN-poison timings.

License: existing project MIT; GGML-derived compatible math retains
original attribution and LICENSE-ggml.

## Matched screen results (all three output hashes exact)

4 calls/process, first is cold (lazy weight packs); three warm calls.

| Setting | Cold | Warm median | Warm CPU median | Process wall | Peak RSS | Guest steal |
|---|---:|---:|---:|---:|---:|---:|
| phase3 tuned + SIMD pack | 6.774s | 3.407s | 25.419s | 18.663s | 3.551 GiB | 8.13% |
| phase4 graph only | 7.236s | 4.539s | 31.464s | 25.095s | 3.547 GiB | 11.51% |
| phase4 graph + write-first | 5.698s | 4.192s | 29.697s | 20.108s | 3.548 GiB | 8.63% |
| phase4 graph + write-first + pool | 5.843s | 4.365s | 31.664s | 21.029s | 3.586 GiB | 10.01% |

These are fresh processes under shared VM contention. The pool and
write-first options do not demonstrate a whole warm speedup here.
Pool cap retained ~63 MiB; cold setup positive vs base but not robust.
A/B with the same warmed model (phase5 continuation binary, subsequent
Q5 FFN option disabled, identical phase4 graph math) performs four
alternating exact pairs. Median wall 4.605→4.452s, CPU 30.414→29.611s;
paired ratio 0.988× wall, 1.005× CPU, guest steal7.53%. Thus combined
graph changes themselves are neutral on this evidence.

The allocator's function-local static environment flags generate guard
checks in default construction paths; this is a potential regression
even when features are off. A subsequent isolated allocator audit is
needed before treating the custom allocator as a performance default.
The reference phase3 code remains the default. These options are exact
experiments, not a recommendation to force all flags on.

The measured same-model ablation log is included here; its harness
source `velocity-ablate.cpp` is adapted for this phase (no dormant
phase5 flag). Reproduce with the same compiler flags, then pass
comma-separated tuned phase3 graph flags and the additional four
phase4 graph flags as candidate. The phase5 release contains the exact
measured translation unit/harness.
