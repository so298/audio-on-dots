# AVX-512 CPU convolution for the ACE-Music V1 Flash decoder

A self-contained experiment with a handwritten convolution kernel for the **actual ACE spectral VAE**, driven by an already-generated 128-channel latent. This path keeps the upstream GGML graph as the integration and correctness harness; it is **not** the separate GGML-free/oneDNN native graph. No model, latent, WAV, generated binary or private input is distributed.

## What changed

- Single-batch F32 activations with unit stride/dilation, contiguous spatial output, and F16/F32 kernels. Unsupported conditions fall back to GGML. Both kernels use FP32 accumulation. F32 uses AVX-512 FMA; BF16 round-to-nearest-even packs two taps per word and uses `VDPBF16PS`. Inputs and weights are packed in cooperative thread-local work of short batches using the existing work buffer; output stays planar without a transpose. Weight repacking is per convolution call, not cached across decodes.
- The compute register tile is 8 output channels × 32 spatial positions. Padding, source row/channel strides, odd-tap tails, partial output tiles and even-sized phase-convolution filters are handled explicitly. Microtiles are prepared incrementally, **not** a giant unfolded tensor. `ACE_KBLOCK=<positive integer>` enables experimental K-block tiling; default 0. The unit is one K element in F32 or one tap *pair* in BF16.
- The final 7×7, 128→2 spectral head uses a dedicated F32 path in both modes: two sets of eight 16-lane vector accumulators cover 128 time samples at once. Border strips are zero-padded. No im2col or output transpose for this layer; set `ACE_GENERIC_HEAD=1` to disable. Both F32 heads preserve left-to-right tap accumulation ordering. The BF16 path changes the precision of this head if the override is toggled.
- Kernels are compiled only when the compiler enables AVX512BF16/AVX512F/F16C. Runtime guard on BF16. This split prototype is native-x86-64 **only**; for a heterogeneous distribution, compile it in a dedicated ISA translation unit and dispatch to that; a whole `-march=native` binary is not portable. On fallback the stock path (or any separately installed BLAS patch) handles convolutions.

## Reproduction

Pinned upstream: `ServeurpersoCom/acemusic.cpp@53bc029db12cd8568658e71c077afa3a62274df2`; its GGML submodule `9b044a1dabb929ba14444fab3fdff5ddebe067ee`. Linux x86-64; GCC 14.2.0, CMake; CPU exposes AVX512BF16/AVX512F/F16C; no AMX used. Use the official user-supplied or downloaded licensed decoder GGUF and an existing 128-channel F32 latent; no generation needed.

### From an expendable source checkout

```sh
python install-overlay.py /path/to/acemusic.cpp
cmake -S /path/to/acemusic.cpp -B /path/to/acemusic.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build /path/to/acemusic.cpp/build --target neural-codec -j2
python run.py --tree /path/to/acemusic.cpp --model /path/to/decoder.gguf --latent /path/to/8s.latent.f32 --mode f32 --threads 8 --tile 200 --out test.wav
```

`run.py --mode baseline` disables this kernel (unset `AM_BLAS_LIB` when comparing vanilla). Verify the load log reports the requested CPU threads. `ACE_PROFILE=1` (in the runner by default) logs shapes and times. `ACE_GENERIC_HEAD=1` reproduces the first kernel design.

### Non-destructive overlay on an already-built upstream tree

`python build-hook.py /path/to/acemusic.cpp` copies just the ops source to a local build folder, injects its hook, compiles only that object and relinks an **independent** libggml-cpu using read-only original build objects/flags; the upstream tree is unchanged. Needs Makefiles/compile_commands.json, native flags, optional upstream AM_CPU_THREADS support, and a build from the **same source revision**. Use `run.py` as above. If an installed source overlay is already present, use the first method instead. For standalone builds omit work-folder-specific defaults and always pass model/latent/tree explicitly.

### Independent tensor and WAV checks

```sh
g++ -O3 -march=native -std=c++17 -fopenmp microbench.cpp -o microbench
./microbench 2 1 f32
./microbench 2 1 bf16
./microbench 1 3 f32 800 64 128 2 7 7
ACE_GENERIC_HEAD=1 ./microbench 1 3 f32 800 64 128 2 7 7
ACE_KBLOCK=64 ./microbench 1 3 f32 800 16 256 256 3 3
OPENBLAS_NUM_THREADS=1 python pcm-compare.py reference.wav test.wav
```

The C++ checks compare a fixed deterministic subset including image edges and final output address to a double-precision scalar convolution. WAV comparison uses all 768,000 PCM samples, no alignment, scaling or dithering. No listening or perceptual-quality conclusions from SNR alone.

## Measured results

CPU as reported by the VM: Intel Xeon Platinum 8573C, 9 visible vCPUs. Workload: existing 200-frame latent (8.0 s output, 48 kHz stereo). One full tile, same F32 decoder GGUF, upstream F16-staged weights, PCM16, 8 CPU threads. 50 conv nodes, ~7.796 TFLOP (multiply + add counted as 2, including padded positions). V1 was an earlier revision; its reproducibility settings are `ACE_GENERIC_HEAD=1 ACE_KBLOCK=0`. The V1 per-layer timings and complete PCM metrics are in `results/`.

| Runtime | Decode s | Wall s | Max RSS KiB | PCM SNR vs stock | Max PCM16 difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock GGML (previous baseline) | 80.310 | 83.501 | 3,862,916 | reference | 0 |
| OpenBLAS SGEMM (previous baseline) | 53.003 | 56.446 | 3,907,472 | 101.25 dB | 1 |
| V1 native BF16 dot, generic spectral head | 51.360 | 54.063 | 3,862,244 | 43.59 dB | 429 |
| V1 native F32 FMA, generic spectral head | 43.471 | 47.560 | 3,894,952 | 95.05 dB | 1 |
| V2 F32, direct head, K block 192 | 39.258 | 42.481 | 3,894,660 | 95.05 dB | 1 |
| V2 F32, direct head, K block off | 46.848 | 49.858 | 3,894,744 | 95.05 dB | 1 |

F32 V1 completed in 54.1% of original GGML decode time and 82.0% of the preceding BLAS decode time on this latent. 98.87% of PCM samples were *identical* to the GGML WAV, the rest differed by one PCM16 unit. The BF16 run was slower than F32 and less faithful: reducing operand precision did not guarantee faster decoding. These are single 8-thread measurements on a shared VM, not controlled repeat medians or general model claims. No AMX, no GPU. Cold wall includes process startup, staging, and file I/O. Decode includes graph execution + iSTFT, not LM/DiT.

Profiles motivated a specialized output head: the F32 generic 7×7,128→2 used 4.30 + 4.20 = **8.50 s** (19.6% of entire decode). In a one-thread synthetic benchmark with the same T=800, kernel/IC/OC, but reduced F=64, direct FP32 took median **26.73 ms** vs generic **243.84 ms** (3 runs), both 116.46 dB against sampled double-precision reference. Profile: `results/v2-head-micro.txt`. This is not a 9× whole-decoder claim.

**Full V2 validation:** On the entire 8 s latent, direct/head+K192 took **39.258 s** for decoding, compared with 80.310 s stock and 53.003 s SGEMM (historical measurements; 2.05× / 1.35× respectively). Its actual head timings were **0.419 + 0.353 = 0.772 s** versus V1’s 8.504 s; equivalent final PCM output verified byte-for-byte with `cmp` and checksums. K=0 on a separate sequential run took 46.848 s despite the faster head: other convolution times varied, so do not generalize or infer a controlled K-block A/B from one run. On this input use F32 with `ACE_KBLOCK=192` for this experiment; test your intended lengths, machines and memory limits before choosing a backend. More aggressive approaches (changing layout, primitive caching or native graphs) are separate experiments, not capabilities claimed by this kernel.
