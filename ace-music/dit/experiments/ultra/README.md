# ACE-Music DiT native CPU optimization (ultra iteration)

This extends the previous independent strict C++ DiT implementation. The native executable has **no GGML, BLAS, oneDNN or other ML runtime dependency**. It retains the same Q5_K_M GGUF model and original Q8_K activation quantization; no new model quantization is required. The upstream executable is used only for numerical/performance comparisons.

## Changes and experiments

1. **Output-lane VNNI8**: K-major activation panels and tile-local float32 accumulators; K-blocked traversal and output-group macroblocking. Original exact Q5 min/Q6 zero-point corrections reformulated as VNNI16 pair-dot products. Model integer scales and FP accumulation order are unchanged. Tested M=4/6/8/12/16, several K/T block sizes.
2. **Fused Q5 SwiGLU projections**: gate and up share the same input quartet broadcast inside the integer microkernel. Keep both accumulators in local tiles; apply the compatible vector SiLU and multiply before writing one output tensor. Actual 930×2048→6144 gate/up test: **31.62 ms fused median vs 52.91 ms best separate** in one local tuning run, all fused output elements identical.
3. **Token-lane VNNI8**: sixteen tokens per ZMM, Q8 value shifted to unsigned by +128, Q5/Q6 weight codes signed. Exact integer correction for the shift computed at weight packing. SIMD activation transposition, cache macroblocks and 4×4 output transpose. Isolated real Q6 930×6144→2048 showed 17.45 ms median with tuned group/tile settings. This path is configurable, since isolated wins may not translate into full-graph wins.
4. **BF16/F32 exact batched dot products**: multiple input rows share loaded weights but preserve each row's original reduction lanes and order.
5. **GDN**: cache-local state row blocks and depthwise convolution/refiner SIMD with **separate rounded multiply/add**. An alternate value-lane transposed scan is bit-exact, but slower in isolated tests, and is not the recommended default.
6. **RMS/L2**: SIMD FP64 accumulation of exactly FP32-rounded squares. A conservative rounding-error interval proves that the final FP32 cast is identical to the reference ordered reduction; if not, use the original sequential loop. Unit test 131,072 rows with wide dynamic range: 0 mismatches, 1.5–2.25× single-thread reduction speed.
7. Additional experiments: pre-expanded int16 scaled weights, larger register tiles, explicit m32 EVEX broadcasts, thread affinity/9 threads, 4×4 register-tile layout. Raw performance/quality logs retained. These are **not all production improvements**.

## Reproduce and verify

Linux x86-64 native AVX512 VNNI/BF16/F16C, GCC 14.2. Linux OpenMP. Reference harness expects ServeurpersoCom/acemusic.cpp@53bc029db12cd8568658e71c077afa3a62274df2 and its GGML submodule@9b044a1dabb929ba14444fab3fdff5ddebe067ee, built native with AM_CPU_THREADS support. No model, audio, latent or generated binaries included.

```sh
flock /tmp/ace-bench.lock bash build.sh
bash build-reference.sh /path/to/built/acemusic-cpp
python inspect.py /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf > model.idx
bash bench.sh /path/to/model.gguf model.idx /path/to/existing-750-frame.latent.f32 ./reference /path/to/prior-strict-native
```

The fixture harness encodes deterministic test token IDs, sets a fixed source/code/mask window, then evaluates the same existing latent at flow time 0.55. It does **not** run a solver, sample a new latent, generate music or decode audio. It compares every text/velocity float against the upstream reference. Generic C++ API: `Model::encode`, `prepare_window`, `velocity`, via `#define DIT_NO_MAIN` and include native.cpp once.

- `DIT_PAIR=1`: fused SwiGLU gate/up. `DIT_PAIR_M=4`, `DIT_PAIR_KBLOCK=1`, `DIT_PAIR_TBLOCK=192` from measured shape tuning.
- `DIT_TURN=0`: output-lane orientation for Q5/Q6. `DIT_TURN=1`: token-lane orientation for both. `DIT_TURN=2`: token-lane for Q6 only. Do not switch between modes mid-process if memory constrained (packed weights may coexist).
- `DIT_MTILE=8`, `DIT_KBLOCK=2`, `DIT_TBLOCK=96`, `DIT_OC_GROUPS=2`: output-lane tile controls.
- `DIT_TURN_M`, `DIT_TURN_TBLOCK`, `DIT_GROUPS`: token-lane control.
- `DIT_SCAN_VALUES=0`: classic state row blocks; `DIT_SCAN_ROWS=64`. Setting 1 enables slower transposed-state experiment.
- `DIT_NORM_VECTOR=0`: reference sequential normalization fallback.
- `DIT_PROFILE=1` prints per-projection and per-layer timing. Timings include the corresponding output allocation, compute, and any first-call packing; activation sharing outside projection timer is included in full evaluation wall.

**Use the stated compiler flags, not `-ffast-math` or a forced vector width.** In one trial `-mprefer-vector-width=512` changed the exact float reduction order: 27.54 dB output velocity vs reference (and 49.51 dB prompt states). This regression was caught and rejected, despite attractive speed. An opt-in approximation is not presented as an exact replacement.

Microbenchmarks for negative/alternative experiments are under experiments/:
```sh
g++ -O3 -std=c++17 -march=native -fopenmp experiments/pair-tune.cpp -o pair-tune
flock /tmp/ace-bench.lock ./pair-tune /path/to/model.gguf model.idx 930 8
g++ -O3 -std=c++17 -march=native -fopenmp experiments/scan-test.cpp -o scan-test
./scan-test 930 8
g++ -O3 -std=c++17 -march=native -fopenmp experiments/norm-test.cpp -o norm-test
./norm-test
```

These are standalone experimental programs. The mat shape tests use actual stored model matrices and fixed synthetic input tensors; they are not new audio generation.

## Benchmark interpretation

The VM reports Intel Xeon Platinum 8573C, 9 visible vCPU, 9.7 GiB RAM. Tested 8 threads except explicitly marked 9-thread pinning trial. Q5/Q6 backbone matrices total ~2.55 tera multiply-add FLOP equivalents at S=930; integer dot instructions do this work, not literal FP32 FLOPS. CPU affinity and VM load/frequency varied; compare sequential paired medians/ranges rather than cherry-picked best times. Cold calls include weight repacking, so separate them from iterative warm velocity calls.

Initial paired same-session reference warm 4.748 / 4.838 s; previous strict native warm 5.121 / 5.434 s. The first revised native K-blocked kernel warm 4.667 / 4.423 s; batched BF16/F32 variant 4.262 / 4.263 s; fused-pair combined variant 4.388 / 4.092 s. Each of these accepted full-workload variants reproduced every velocity float exactly. The first revised pair profile reduced native matrix section to ~2.75–2.82s; non-matrix work and runtime variability remain substantial.

The explicit goal was 1.5× throughput improvement, **not achieved by the above results**. This document and the final measured summary distinguish the upstream reference, historical native baseline, same-session comparisons and candidate quality regressions. No full music-pipeline speedup or general perceptual audio claim is made.

### Final exact hybrid (first full verification)

The final default combines fused Q5 gate/up, output-lane Q5, token-lane Q6, K/macro blocking, compatible BF16/F32 batched dots, classic cache-row GDN and checked SIMD norms. Use ordinary GCC -march=native (no forced vector-width override).

| Workload (S=930, 8 threads) | Warm velocity s |
|---|---:|
| Earlier same-session GGML reference | 4.7477, 4.83775 |
| Earlier same-session native strict | 5.12111, 5.43387 |
| Final hybrid first verified run | 3.92537, 3.53619, 3.51540 |

Final median 3.53619 s; earlier pair median 4.792725 s GGML, 5.27749 s prior native, giving **1.36× vs GGML / 1.49× vs prior native** comparing these sequential runs. Exact hidden caption, lyric and velocity values (0 RMSE / 0 max error, bit-identical FP32 arrays checked); peak RSS 3,709,788 KiB. First velocity 11.6823 s including first-call packing; the cold result was noisy and does not show an improvement.

### Final paired rerun and additional accuracy check

The full sequential comparison was repeated (four calls per runtime; first call excluded from each warm median). This run had **no speedup**:

| Runtime | Warm times (seconds) | Warm median | Peak RSS KiB |
|---|---|---:|---:|
| GGML reference | 5.09997, 4.85053, 4.86213 | 4.86213 | 3,682,988 |
| Prior strict native | 4.74603, 4.60677, 4.64234 | 4.64234 | 3,536,016 |
| Final hybrid | 4.29716, 5.27921, 4.99316 | 4.99316 | 3,709,916 |

The final rerun's relative throughput is 0.974× GGML and 0.930× prior strict native. The first verified hybrid run achieved 1.36× and 1.49× using the earlier paired reference/native medians, respectively, but the improvement **did not reproduce consistently**. Host/runtime variability and cache/layout interactions mean we must not claim the requested repeatable 1.5× stage-level speedup. The genuine fused-kernel shape improvement remains valid; more controlled repeated tests and profiling are needed to establish a dependable full-stage benefit.

The final 750-frame rerun remained exact byte-for-byte for both text encoders and all 96,000 output velocity floats. An additional test on the same existing latent prefix, **T=200, P=32, L=12, time=0.27**, with reference rebuilt to honor DIT_TIME, also achieved **raw FP32 byte equality** for caption, lyric and all 25,600 velocity floats. A preliminary attempt compared different time values because the old reference executable ignored DIT_TIME; it was corrected and is not a model or kernel regression. For this smaller fixture, upstream was roughly 1.3 s warm, new hybrid ~1.62 s warm; no claim of speedup at smaller length.

**Deployment decision:** Keep the previous proven strict native/upstream runtime as the repository default. Build this directory as a separate experimental optimized backend (it has its own tested internal tuning defaults). This is a completed exact kernel exploration with multiple useful optimizations and negative findings, not a guaranteed 1.5× replacement.
