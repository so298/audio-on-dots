# ACE-Music DiT: standalone, exact C++17 CPU graph

Independent ACE-Music V1 Flash DiT inference implementation; no GGML, BLAS, oneDNN, Torch or external ML library linked by the native executable. GGUF is mapped read-only; a Python stdlib helper indexes file offsets. Q5_K/Q6_K weights are unpacked into byte-stored cache panels in RAM, while activations use the original Q8_K quantization. VNNI accumulates exact int32 group products before float32 scaling. BF16 and float32 projections use the upstream-compatible reduction/rounding order. The optional `reference` executable alone links the original GGML runtime for comparison.

Implemented independently: both 24-layer causal Qwen-style text towers; 24-layer DiT backbone with bidirectional GDN alternating forward/backward scans, GQA with partial RoPE, RMSNorm, SwiGLU, and six refiner layers; input target/source/mask/time/code projections, sinusoidal time token, linear flow-head velocity. No LM, solver integration, tokenization, audio generation, audio decoder or API in this executable. The CLI runs deterministic verification conditions (existing latent prefix, source silence, test IDs and masks) with one or more repeated velocity evaluations at a chosen flow time (default 0.55, set `DIT_TIME` to override). The generalized C++ API accepts arbitrary matching caption/lyrics hidden arrays, source latent, music codes and generation masks; it caches the static projections in a window and evaluates a supplied noisy latent/value at arbitrary flow time. This is the core velocity graph, not a complete song pipeline.

## Build and reproduce
Linux x86-64 AVX512F/AVX512VNNI/AVX512BF16, GCC 14.2, OpenMP.
Pinned original harness: ServeurpersoCom/acemusic.cpp commit `53bc029db12cd8568658e71c077afa3a62274df2`, GGML submodule `9b044a1dabb929ba14444fab3fdff5ddebe067ee`. The reference build expects that checkout built with CMake, GGML_NATIVE=ON and the AM_CPU_THREADS patch. No model, latent or audio files are distributed.

```sh
bash build.sh
bash build-reference.sh /path/to/built/acemusic-cpp
python inspect.py /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf > model.idx
./reference /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf /path/to/existing-750-frame.latent.f32 750 166 12 8 2 ref
DIT_PROFILE=1 ./native /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf model.idx /path/to/existing-750-frame.latent.f32 750 166 12 8 2 custom -
OPENBLAS_NUM_THREADS=1 python compare.py ref.vel custom.vel
OPENBLAS_NUM_THREADS=1 python compare.py ref.prompt custom.prompt
OPENBLAS_NUM_THREADS=1 python compare.py ref.lyric custom.lyric
```

Input is the existing serialized FP32 latent [frames,128], exactly the same bytes for reference and native. A synthetic fixture of finite latent values can also be used for regression testing. Only tensors are produced, not audio. These commands use 8 threads, all available projected model weights resident as packed panels while warm. Do not use this build on CPUs without the required features.

## Results (Dec 25, 2026 JST)

Intel Xeon Platinum 8573C as exposed by VM (9 visible vCPUs); 8 compute threads. Same actual DiT Q5_K_M GGUF and existing 30-second latent (T=750, P=166, L=12; S=930), deterministic token/codes fixture and fixed flow time. Both own text towers run. Two reference/v1 evaluations, three tuned/final evaluations, no solver.

| | GGML reference | Native strict (v1) | Native window-cached (final) |
|---|---:|---:|---:|
| Prompt encode | 0.443 s | 1.085 s | 1.203 s |
| Lyric encode | 0.063 s | 0.587 s | 0.603 s |
| Native fixed-window preparation | — | — | 0.037 s |
| First velocity (includes pack work in native) | 4.038 s | 7.635 s | 8.341 s |
| Second velocity (warm) | 4.199 s | 5.280 s | 5.000 s |
| Third velocity (warm) | not measured | not measured | 4.668 s |
| Peak RSS KiB | 3,685,404 | 3,503,912 | 3,542,156 |
| Caption/lyric/full velocity FP32 error | reference | **all elements bit-identical** | **all elements bit-identical** |

The native graph is still slower than the already highly optimized upstream reference (second-velocity wall 5.000 s vs 4.199 s; final third warm 4.668 s). Do not replace the upstream DiT by default on this performance evidence. The standalone implementation is useful for future optimization and exact regression tests. Real model matrices independently checked versus scalar double arithmetic after Q8_K activation quantization (Q5 ~144 dB, Q6 ~140 dB). Full numerical comparison checks all 96,000 velocity floats and all 182,272 text-hidden floats. One fixture and one sequence length; not a universal exactness guarantee. Measured prefix/fixed conditions are not a benchmark of end-to-end music quality. Shared VM single runs; no controlled median.

## Important numerical lessons

Using mathematically equivalent but differently rounded operations produced only 17.57 dB velocity agreement in the short fixture. Small float differences changed Q8_K rounding bins downstream in deep layers. Debugging intermediate tensors revealed exact Q5 projection but slight differences in vector SiLU/softmax, GDN dot-product reduction order and BF16 dot reduction. Matching those and SSM-convolution separately rounded products produced bit-identical layers 0–17. The refiner's multiply and add were rounding differently due compiler FMA contraction, so round the scale product separately; all 24 layers and final velocity then matched exactly. This is why the strict math path is deliberately not `-ffast-math`.

`compatible.hpp` includes an AVX512 exp/SiLU polynomial adapted from MIT-licensed GGML (license included); no GGML runtime dependency in native. Q5/Q6 parsing and scalar reference/dot primitives are shared with the independently developed native LM experiment. See the numerical profiles and matrix checks in results.

## Final optimization and integration
- Vectorized exact Q8 block argmax (tie picks first absolute maximum, preserving signed scale), share the quantized input buffer across gate/up, q/k/v and GDN qkv/z.
- Cache-local output-channel grouping for BF16 and F32 dot products; keep the final transposed projection weights and static window conditioning across evaluations.
- Actual gate-projection and down-projection matrix tests at T=930 with microtiles of 4/6/8 input rows favored 4 on this machine in a small, noisy benchmark. See `results/tune-m.txt`.
- The strict path is preserved: no extra weight quantization or reduced precision and no fast-math. A separately-rounded refiner multiply is especially important.

```cpp
// Include native.cpp once in an application translation unit:
#define DIT_NO_MAIN
#include "native.cpp"
Model d("decoder-model-DiT.gguf", "model.idx");
auto p = d.encode("prompt_encoder", P, caption_ids);
auto l = d.encode("lyrics_encoder", L, lyric_ids);
auto w = d.prepare_window(p, l, source_latent, music_codes, output_mask);
auto velocity = d.velocity(noisy_latent, w, flow_time);
```
All arrays are row-major token/frame-major float32 except IDs/codes/masks (int32); source/noisy latent width 128; caption and lyric hidden width 1024. Use model-family-specific valid IDs and source rather than fixture tokens. The CLI/reference harness demonstrates condition creation; upstream sampler owns its own conditioning, padding/cropping and solver step policy. The code pins the actual Flash architecture/config: not a generic GGUF engine.

Next steps: packed Q6/VNNI correction and memory layout, exact fused projections beyond current window caching, production solver/pipeline integration, and regression across additional time/length/mask settings. No end-to-end speedup claimed for DiT yet.

## Ultra optimization sprint

Separate experimental hybrid: fused Q5 SwiGLU gate/up, token-lane Q6, cache blocking, exact batched BF16/F32 and checked SIMD normalization. The first final warm median was 3.536 s (1.36× GGML, 1.49× earlier strict native), but a repeated sequential comparison measured 4.993 s (GGML 4.862 s, prior native 4.642 s). Both match reference bytes on T=750 and an additional T=200 fixture. The isolated gate/up fusion improved 52.91→31.62 ms (1.67×). Repeatable full-stage 1.5× **not achieved**; retain the previous default. [Standalone experimental backend, all raw profiles and reproduction](experiments/ultra/README.md).

![DiT ultra results](../profiles/figures/dit-ultra.svg)

[Exact quantized kernel lab](kernel-lab/README.md) — direct assembly, grouped projections, compact Q5 layouts and controlled negative results.

[Phase 3 exact SIMD pack and graph ablations](experiments/ultra3/README.md) — setup/cold gains, warm throughput effectively flat.

[Phase 4 exact write-first allocator/pool and graph fusion](experiments/ultra4/README.md) — poison audit passed, no robust warm gain.

[Phase 5 exploratory Q5-down FFN producer](experiments/ultra5-q5ffn/README.md) — exact local and whole-model A/B, CPU 1.03× but wall uncertain; not E2E default. [Allocator audit](experiments/allocator-audit/README.md) isolates default-construction guard overhead in a synthetic benchmark.

[Strict5 minimal source and exact A/B](experiments/ultra5-strict/README.md) — original std::vector allocation with optional Q5 fusion; neutral, keep fusion off in strict E2E.

[THP on packed weights](experiments/ultra5-thp/README.md) — exact ABBA, faults −28.6%, system CPU −23.1%, no robust wall speedup.
