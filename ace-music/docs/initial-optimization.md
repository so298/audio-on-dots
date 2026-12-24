# ACE-Music CPU inference: optimized VAE study (2026-12-25 JST)

## Result
A separate native engine and two small source patches substantially improved memory and speed without appreciably changing decoded samples on a matched latent. Full scratch reimplementation is not justified yet: optimize decoder convolution kernels first.

Dot VM: Intel Xeon Platinum 8573C, 9 logical CPUs visible, 8 inference threads, 9.7 GiB RAM, no GPU or swap. AVX512F/AVX512_BF16/AVX512_FP16 visible; no AMX flags and earlier runtime reports AMX not ready. OpenBLAS is prebuilt SciPy OpenBLAS 0.3.30, DYNAMIC_ARCH, selected SkylakeX, one BLAS thread per GGML thread. No AVX512_BF16/FP16 specialized path benchmark yet.

## End-to-end trials
| Runtime & weights | Duration | DiT steps / LM loop depth | VAE tile/overlap | Wall | Peak RSS | Result |
|---|---:|---|---|---:|---:|---|
| audio.cpp Q4_0 | 8 s | 4 / 1 | 64/32 | 85.85 s | 8253480 KiB | SIGKILL during decoder (likely OOM) |
| audio.cpp Q4_0 | 8 s | 4 / 1 | 48/32 | 86.63 s | 8247704 KiB | SIGKILL during decoder (likely OOM) |
| audio.cpp Q4_0 | 3 s | 2 / 1 | 36/32 | 186.35 s | 7173432 KiB | WAV complete |
| acemusic.cpp Q5_K_M | 8 s | 4 / 2 | 64/16 | 140.98 s | 3810128 KiB | WAV complete |

These end-to-end trials differ in quantization, duration, steps and loop depth; not a controlled speed comparison. acemusic.cpp Q5 trial: music token autoregression 200 tokens/11.4 s (17.5 tok/s); DiT 8.018 s (5 model evaluations); decoder 96.970 s. Plan and model loading account for remainder. Offload policy STRICT unloads previous stage. 48kHz stereo PCM16 verified.

## Controlled decoder-only trial, same 200x128 F32 latent (8 s)
| Configuration | Decode | Wall incl load | Peak process RSS | Compare to full-200 native |
|---|---:|---:|---:|---|
| Original engine 64/16 (from complete generation) | 96.970 s | n/a | n/a | SNR 103.74 dB, max abs 3 counts |
| Original GGML conv, one 200-frame tile | 80.310 s | 83.501 s | 3862916 KiB | reference |
| Patched blocked FP32 SGEMM, one 200-frame tile | **53.003 s** | 56.446 s | 3907472 KiB | SNR **101.25 dB**, max abs 1 count |

VAE speed-up 1.515x on same latent and tile, memory increase ~43.5 MiB peak. The clipped sample fraction of both full-200 files 0.00078125%; RMS identical to shown precision. Single data point, not proof across all songs. Quality comparisons are waveform numeric differences, not listening tests. Whole 8s test achieved RTF 6.63 decoder-only, versus 10.04 baseline, still not real time. Full pipeline with SGEMM not yet retimed; standard 15-step and long songs not tested. Extrapolation uncertain.

## What changed
- `backend-threads.patch`: optional AM_CPU_THREADS environment override to avoid heuristic halving VM's vCPU count.
- `ggml-sgemm-conv.patch`: optional `AM_BLAS_LIB` dynamic library; use `scipy_cblas_sgemm` or `cblas_sgemm` LP64; set BLAS threads=1 and maintain existing GGML workers. Per convolution, convert FP16 weights to FP32 once and share them across workers. Process a bounded 16 MiB im2col + GEMM workspace in batches; each GGML worker calls SGEMM over disjoint patch rows. OP fallback is unchanged if external BLAS isn't loaded. No model weight modification. Linux experiment, not production-ready code for all platforms or library ABIs.
- The Serveurperso implementation already substitutes tiled im2col for full im2col, plus fusions for Snake and stage release. Tile 64/overlap 16 is close to full 200 output on this latent. Increasing tile to 200 eliminates overlap and holds memory under 4 GiB for this test.

## Reproduce
Source: [acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp) commit `53bc029db12cd8568658e71c077afa3a62274df2`; GGML fork submodule `9b044a1dabb929ba14444fab3fdff5ddebe067ee`.

Model repository: [Serveurperso/ACE-Music-V1-Flash-GGUF](https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF) revision `ecafd84bdfeb3335ef97736c56b1cd21bada8000`. Download `ACE-Music-V1-Flash-lm-Q5_K_M.gguf` (1,451,769,184 B), `ACE-Music-V1-Flash-dit-Q5_K_M.gguf` (2,213,216,672 B), `ACE-Music-V1-Flash-decoder-F32.gguf` (724,339,840 B). Keep in models/.

```sh
git clone --recurse-submodules https://github.com/ServeurpersoCom/acemusic.cpp.git
cd acemusic.cpp
git checkout 53bc029db12cd8568658e71c077afa3a62274df2
git submodule update --init --recursive
git apply ../backend-threads.patch
git -C ggml apply ../../ggml-sgemm-conv.patch
cmake -S . -B build -DGGML_BLAS=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target am-synth neural-codec -j 6
# Copy smoke-request.json into this repo directory; generate same short test.
AM_CPU_THREADS=8 build/am-synth --lm models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf --dit models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf --device CPU --request smoke-request.json --duration 8 --steps 4 --lm-seed 42 --seed 42 --low-vram --vae-chunk 64 --vae-overlap 16 --out test.wav --latent test.latent.f32
# Baseline, env variable unset.
AM_CPU_THREADS=8 build/neural-codec --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf --decode -i test.latent.f32 --device CPU --vae-chunk 200 --format wav16 -o native.wav
# Explicitly supply LP64 (32-bit BLAS integers) shared library path with cblas_sgemm or scipy_cblas_sgemm symbol.
AM_CPU_THREADS=8 AM_BLAS_LIB=/path/to/libopenblas.so OPENBLAS_NUM_THREADS=1 build/neural-codec --decoder models/ACE-Music-V1-Flash-decoder-F32.gguf --decode -i test.latent.f32 --device CPU --vae-chunk 200 --format wav16 -o patched.wav
```

## Next optimization directions
1. Profile convolution/GEMM vs scalar im2col vs Snake/interleave; select high-cost shapes. Compare blocked channel-last oneDNN convolution or custom AVX512-BF16/FP16 packing and GEMM, retaining FP32 accumulation. Evaluate waveform SNR and longer sample. AMX would be promising if actually exposed, but not on current VM.
2. Avoid full-patch materialization, prepack weights for each layer, vectorize im2col/padding and tune tile workspace/cache. Retain stage release. Check memory/accuracy on same latent and 200-frame tile.
3. Establish long-song end-to-end benchmark (15 steps default, loop depth 2, varied vocal/instrumental prompts) before making performance claims. Full scratch implementation of the model is a poorer first use of effort than verifying individual optimized kernels.

Model attribution: [ACE Music](https://acemusic.ai) by TimeDomain, Inc.; [community license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE). Private research only. No model redistribution.
