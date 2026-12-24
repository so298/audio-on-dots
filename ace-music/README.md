# ACE-Music V1 Flash — CPU optimization

Decoder inference on the Dot VM: Xeon Platinum 8573C, 8 workers, 9.7 GiB RAM, CPU only. AVX-512F/BF16/FP16 available; AMX not exposed. No model weights or generated audio included. Current best decoder is **native-fast**.

[**ACE Music V1 Flash アーキテクチャ解説（日本語）**](docs/architecture.md)

[**Profile gallery: layer timing, throughput, memory and numerical error**](profiles/README.md)

![VAE speed and memory overview](profiles/figures/vae-overview.svg)

## Results (same latent, same 8 threads)

| Implementation | 8s decoder, full 200-frame tile | PCM16 SNR vs GGML | Max error |
|---|---:|---:|---:|
| Stock GGML | 80.310 s | reference | 0 |
| Blocked OpenBLAS SGEMM | 53.003 s | 101.25 dB | 1 LSB |
| Custom AVX-512 FP32, direct head + K192 | 39.258 s | 95.05 dB | 1 LSB |
| Native strict FP32, warm | 33.376 s | 97.24 dB | 1 LSB |
| Native-fast FP32, cold | 25.021 s | see warm | — |
| Native-fast FP32, warm | **21.040 s** | **97.25 dB** | **1 LSB** |

30 s (750 latent frames, 128/16 windows): patched SGEMM **279.761 s** → native-fast **92.582 s**, including setup, **3.02× faster**, peak RSS 2.687 GiB, 96.04 dB SNR, max 1 LSB. Around all six window joins: 96.88 dB, max 1 LSB. This is a matched-latent decoder benchmark, not a new end-to-end generation run. No claim of real-time inference or quality across all songs.

Full pipeline historical Q5_K_M test (30s, 15 DiT steps, loop depth 2) took 503.06 s: LM music tokens 84.7 s, DiT 70.8 s, VAE 279.76 s. Replacing only the measured decoder time gives an estimated ~316 s, not a measured integrated speed.

## LM and DiT (independent runtime experiments)

Both native forward graphs now run without linking GGML or another ML runtime. LM has an opt-in upstream API adapter validated for cache operations. Tokenization, stage sampling and DiT flow solver remain upstream; the full all-native pipeline has not been tested.

| Stage / test fixture | GGML | Native | Accuracy |
|---|---:|---:|---|
| LM 233-token prefill + 32 teacher-forced steps, cold total | 7.258 s | 4.191 s (tile8) | logits Pearson mean 0.999277; argmax 30/33 |
| LM steady decode | 14.776 tok/s | **17.264 tok/s** (tile4) | not bit-exact; sampling may differ |
| DiT velocity, 750 frames + 166/12 text tokens, warm | 4.038–4.199 s | 4.668–5.000 s | all 96,000 velocity floats bit-exact; both text encoders bit-exact |

Native LM peak RSS 2.035 GiB (GGML 2.721 GiB); native DiT 3.378 GiB (GGML 3.515 GiB). These are preliminary controlled fixtures, not end-to-end timing. LM steady decode improved 1.17×; prefill remains slower and logits not bit-exact. Native DiT is still slower than optimized GGML. Keep upstream DiT default.

## Layout

- [lm/](lm/README.md): independent Qwen3.5 LM graph and custom quantized AVX-512 VNNI kernels; teacher-forced test harness.
- [dit/](dit/README.md): independent strict DiT velocity and text encoder graph, native quantized kernels, exact numerical comparisons.
- [native/](native/README.md): standalone GGML-free decoder (explicit NHWC graph, oneDNN FP32 JIT conv, prepacked weights, fused phase gather and residual, in-place vector Snake). Fast variant requires AVX-512F and glibc libmvec.
- [simd/](simd/README.md): alternative GGML convolution overlay, custom AVX-512 FP32/BF16, direct small-channel output head, numerical tests. Not integrated into native decoder.
- [pipeline/](pipeline/README.md): verified bridge from upstream DiT latent-only CLI to native-fast VAE; no LM sampling in replay test.
- [patches/](patches/): original threading and optional blocked SGEMM patches.
- [benchmarks/](benchmarks/README.md): baseline logs and smoke request.
- [docs/initial-optimization.md](docs/initial-optimization.md): historical setup, pinned upstream source/model revisions (initial log, superseded by later benchmark notes).
- [docs/graph-cost.md](docs/graph-cost.md): shape/FLOP analysis.
- [docs/second-optimization.md](docs/second-optimization.md): matched-input benchmark interpretation and next steps.

[ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) by TimeDomain, Inc. Model files remain subject to the upstream [Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE); [acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp) and its GGML fork are separate upstream projects. No affiliation implied.

Original code here is MIT; [third-party notices](../THIRD_PARTY_NOTICES.md) cover adapted code and separately licensed external assets.
