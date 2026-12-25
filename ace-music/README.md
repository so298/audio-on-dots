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

[Dec 25 sprint summary: measured results, bottlenecks, recommendations](docs/sprint-2026-12-25.md)

## Current recommended application configurations (Dec 25)

- **Exact within 383/16 VAE ownership:** previous exact DiT + VAE V2 arena, 30.00s in **198.75 s** (one observation). Plan/codes/latent match original GGML; same-partition float PCM matches prior exact VAE. [Measured strict hybrid](pipeline/full-e2e/hybrid-results.md).
- **Tiny numerical error allowed:** same 30.00s request and identical plan/codes/latent, F4 group2048 **166.26 / 190.85 s** (mean 178.56 s), max 1 PCM16 LSB vs exact 383/16 and SNR 95.416 dB; VAE peak RSS 2.715 GiB. [Repeated complete pipeline](pipeline/full-e2e/f4-application-results.md).
- **Experimental native LM:** V1 interleaved static + exact DiT + F4, **181.32 s** at actual output 29.08 s; matching previous native plan/codes/latent but not the GGML 30 s output. [Separate native result](pipeline/full-e2e/native-f4-results.md).
- **Memory first:** standalone exact 383/16 offline planned arena 1.546 GiB peak decoder RSS, separate opt-in. [Memory plan](benchmarks/vae-arena-plan/README.md).

All figures above use real model execution on the CPU VM. Do not compare the different native LM output as if it were the same 30 s song. No universal speedup or listening-equivalence guarantee. [Full quick start and configuration details](pipeline/full-e2e/README.md).

## Windowed long generation (90 s request)

89.24 s actual output, natural EOS at 2,231 codes; 4 DiT windows (768/768/768/695 frames, 64 evaluations), VAE 7 partitions. **545.02 s total** = LM 176.66, DiT 234.41, F4 decoder+format 118.53, other 15.40. Peak synthesis 3.689 GiB. This uses a separate windowed-latent path followed by tiled VAE, not the official waveform streaming crossfade. Same latent exact V2 replay 203.96 s vs F4 118.53 s (1.72×, PCM16 max 1 LSB vs same partition, SNR 94.169 dB).

A further **last-suffix crop** replays that latent in 108.73 s, final partition 16.82→3.99 s, all 34,268,160 F32 PCM bytes equal to prior F4. Extra peak RSS 2.736→2.906 GiB; this is a decoder replay, not a newly measured full E2E. [Long actual result](pipeline/full-e2e/long90-results.md) · [Safe opt-in crop](pipeline/full-e2e/long90-tail-results.md).

## 30 s end-to-end (measured)

![Full 30-second inference timing](profiles/figures/e2e-30s.svg)

| Stage | GGML + SGEMM VAE | GGML + native-fast VAE |
|---|---:|---:|
| LM plan, including prefill | 48.40 s | 16.80 s |
| LM music, including prefill | 84.70 s | 105.10 s |
| DiT denoise | 70.812 s | 63.835 s |
| VAE incl. setup | 282.162 s | 85.622 s |
| Other incl. LM/DiT load | 16.990 s | 17.562 s |
| **Total wall** | **503.064 s** | **288.919 s** |
| Peak process RSS | 3.664 GiB | 3.631 GiB |

**1.74× measured E2E speedup**, same request, seeds 42, 750 frames, 15 DiT steps/16 evaluations, loop depth 2, 128/16 decoder tile, 8 worker threads. Optimized run starts from the original text request and uses GGML for LM/DiT, then the native-fast decoder bridge. Both runs produced complete 30 s stereo WAVs. Latents are byte-identical; PCM16 SNR 96.04 dB, max 1 LSB. VM timing varies across runs, so LM/DiT timing changes are not independently attributable to optimization. Fully native LM/DiT integration is not included in this measurement. [Detailed breakdown](docs/architecture.md#54-30秒のe2e推論時間実測) · [reproduce](pipeline/README.md#30-second-end-to-end-benchmark).

### New integrated 30 s benchmark (actual generation, matched recent baseline)

[Full E2E integration and results](pipeline/full-e2e/README.md) — GGML LM + new native DiT + native VAE 383/16: 238.062 / 243.204 s; fresh GGML LM/DiT + previous native VAE 128/16: 257.684 s. Mean 240.633 s (1.071× wall, 12.6% lower CPU-seconds); same plan, 750 music codes and 96,000 latent floats. Same-partition PCM exact; original 128/16 reference vs new 383/16 max 7 PCM16 LSB. Single fresh baseline, no attribution of unchanged LM variation to optimization.

![New E2E measured breakdown](pipeline/full-e2e/e2e-chart.svg)

**Later 30 s E2E (same original GGML plan/codes/latent):** final C/D 203.023 and 234.129 s (mean 218.576 s), vs interleaved previous configuration 219.471 s and earlier fresh baseline 257.684 s. The final VAE (383/16, shared packed weights, reusable THP-advised arena) averaged 66.76 s vs 74.69 s, peak VAE RSS 2.617 → 1.954 GiB, minor faults 10.07M → 0.228M. All same-partition PCM bytes match; vs the old 128/16 partition, max 7 PCM16 LSB. Whole-pipeline improvement over the interleaved anchor is not established; the 203 s best is not the typical result. DiT timing also varies substantially. [Full measurements and reproduction](pipeline/full-e2e/final-results.md).

![Final six-run E2E comparison](pipeline/full-e2e/final-e2e.svg)

## Compute / bandwidth context

[**FLOPs・帯域とrooflineの見通し（日本語）**](docs/performance-ceilings.md)

![Model operation and bandwidth context](profiles/figures/compute-bandwidth.svg)

8-worker synthetic VM medians: 640.5 FP32 GFLOP/s, 2,785 INT8 VNNI GOP/s, 54.01 GB/s read, 51.67 GB/s logical triad. Shape-derived model estimates at the measured 30 s E2E rate: LM 9.90 logical weight GB/s, DiT 640 nominal matrix GOP/s, VAE 409 nominal GFLOP/s (465 in Conv bucket). These are not hardware-counter utilization.

## LM and DiT (independent runtime experiments)

Both native forward graphs now run without linking GGML or another ML runtime. LM has an opt-in upstream API adapter validated for cache operations. Tokenization, stage sampling and DiT flow solver remain upstream; the full all-native pipeline has not been tested.

| Stage / test fixture | GGML | Native | Accuracy |
|---|---:|---:|---|
| LM 233-token prefill + 32 teacher-forced steps, cold total | 7.258 s | 4.191 s (tile8) | logits Pearson mean 0.999277; argmax 30/33 |
| LM steady decode | 14.776 tok/s | **17.264 tok/s** (tile4) | not bit-exact; sampling may differ |
| DiT velocity, 750 frames + 166/12 text tokens, warm | 4.038–4.199 s | 4.668–5.000 s | all 96,000 velocity floats bit-exact; both text encoders bit-exact |

Native LM peak RSS 2.035 GiB (GGML 2.721 GiB); native DiT 3.378 GiB (GGML 3.515 GiB). These are preliminary controlled fixtures, not end-to-end timing. LM steady decode improved 1.17×; prefill remains slower and logits not bit-exact. Native DiT is still slower than optimized GGML. Keep upstream DiT default.

### Matched long music-stage replay

A separate ABBA experiment replayed the same 234-token prefix and all 749 teacher-forced steps from the previous 30-second fixture. GGML mean decode 44.52 s vs native 43.67 s (1.019×, overlapping variation); peak RSS 2.721 vs 2.103 GiB. Native prefill remained slower; cold total averaged 51.72 vs 46.29 s. This does not demonstrate the short 1.17× speedup at full length. [Details and per-token plot](lm/README.md#matched-30-second-music-token-replay-2026-12-25).

### Ultra optimization sprint (additional 1.5× goal)

The second sprint did not establish repeatable 1.5× improvements for LM/DiT at the same precision. LM's best screened persistent worker alternative was 16.000 tok/s vs 16.818 prior native in repeated ABBA; preserve the proven default. DiT's exact hybrid hit 3.536 s median initially but 4.993 s in the paired rerun (GGML 4.862 s). Isolated fused gate/up achieved 1.67×. All verified experimental source and negative benchmark data are retained separately: [LM](lm/experiments/ultra/README-ultra.md) · [DiT](dit/experiments/ultra/README.md). Neither experimental backend replaces the default or measures a new E2E generation.

### VM-aware worker sweep

[**全stageの4/6/8 worker比較・考察**](docs/vm-scaling.md): 18 DiT processes, LM screen+long 18 trials, VAE 8+30s runs. Native8 LM 16.394 tok/s, GGML6 14.171 vs GGML8 13.877; DiT Ultra8 3.686s median vs 4.150s GGML, exact outputs. CPU sharing impacts tail latency but does not erase all kernel gains.


[Native-fast VAE thread count](profiles/vm-scaling/vae/README.md): all output arrays bit-identical; 8 s wall medians 26.30/23.34/20.13 s (4/6/8 workers), 30 s wall 107.94/88.58 s (6/8). Under the measured shared-VM conditions 8 workers favor latency, with a higher CPU-time cost. [Guest CPU monitor](profiles/vm-scaling/monitor.py).

### LM: DSpark speculative decoding on CPU

[Experimental draft/verify implementation](lm/experiments/speculative/README.md): selective official BF16 draft payload (~532 MiB), exact batched target verification and recurrent/KV rollback. Known-future target-only width 8 gives 54.42 tok/s (3.42×), but this excludes draft computation and rejection. The best real-proposal audit on 32 fixed contexts gave 12.17 equivalent tok/s warm vs 13.80–15.60 sequential; no demonstrated speedup. A draft-only RMSNorm convention test improved first probability overlap from .169 to .622 on 12 matched contexts. Retain sequential default; free-running speculative generation is not integrated.

![Speculative decoding performance](profiles/figures/lm-speculative.svg)

### DSpark: exact BF16 drafter and verifier optimizations

[BF16 fusion, row-block kernels, and GDN rollback optimization](lm/experiments/speculative-bf16/README.md): actual K4 proposal 38.12 → 26.88 ms (1.42×), matched-steal K1 20.12 → 17.56 ms (1.15×), identical proposal trace/acceptance and target logits. Verifier rejected-prefix restore is 1.83–4.03× faster with ~25 MiB less snapshot storage; numerical and retained-cache traces match across widths 2/3/5. Overall speculative throughput is not consistently faster than sequential. Keep changes opt-in.

![BF16 draft and target profile](lm/experiments/speculative-bf16/results/summary.svg)

### DSpark: INT8/INT4 draft and exact width-2 target

[Draft quantization and combined verification](lm/experiments/speculative-quant/README.md): aligned W8A8 draft 19.87 → 11.84 ms warm proposal (1.68×), first p/q overlap .581 → .583, 23 → 22 accepted out of 32. INT4 and hybrid are faster per proposal but less accepted. Exact target B=2 packed matrix reuse improves known-token verification 23.23 → 26.17 tok/s (1.13×). Combined INT8 + width-2 + snapshot/restore reaches 16.45 equivalent tok/s warm vs nearby sequential controls 12.98–15.17 (1.17× vs mean), but earlier sequential reached 16.39 tok/s. Accepted and rejected branches match target logits/taps exactly; no robust free-running speedup or new E2E measurement. Sequential remains fallback.

![Quantized drafter and actual round profile](lm/experiments/speculative-quant/results/summary.svg)

### LM: exact load-interleaved Q5_K / Q6_K

[New stream-layout kernel](lm/experiments/stream-exact/README.md) — reuse high/low weight vectors across integer groups and batch columns. 128-step ABBA 12.966→15.405 tok/s (1.188×); 749-step 11.6665→16.9295 tok/s (1.451×), mean CPU/token 642.66→457.08 ms, all logits bit-identical to prior native. Steal varied, prior stable native ~17.2 tok/s; not a universal 1.45× claim. Further experiments and actual E2E ongoing.

![Exact native LM stream layout](lm/experiments/stream-exact/results/benchmark.svg)

[Dynamic projection scheduling](lm/experiments/stream-exact/README-schedule.md): verified V1, static vs dynamic,8 (8 tiles/chunk). Full 749-step ABBA 14.62→18.27 tok/s (1.250×), CPU/token 524.70→431.76 ms (1.215×); all four 750×32,801 logits byte-identical to historical native. Paired 128-step same-model, same-address controls 1.182× wall, 1.163× CPU; instrumented projection completion imbalance fell by 45.7%. This is consistent with dynamic balancing under VM scheduling variance, not a measured host entitlement. Opt-in.

[Compact KV cache](lm/experiments/stream-exact/README-kv-half.md): store values that were already rounded to FP16 directly in 16 bits, preserving F32 computations and rollback semantics. Logical KV bytes halved (32 → 16 KiB/token). Actual P749+128 paired replay 17.50→18.04 tok/s and exact logits/cache; P234+128 similarly +2.7%. ~238 MiB estimated saving at 15,234 context tokens, not a measured RSS claim. Independent opt-in; not combined with dynamic scheduling in these measurements.

The [native LM-only real sampler ABBA](pipeline/full-e2e/lm-only-results.md) also verified the same plan/727 codes across stream OFF/ON/ON/OFF: 1.275× music-stage wall, 1.274× CPU ratio. This is a 29.08 s native output, not the original 30 s GGML result; ON trials had lower steal.

### DiT: exact phase 2 kernels

[Second Ultra kernel optimization](dit/experiments/ultra2/README.md) — direct activation panels, FFN packing fusion, query batching, register accumulation and invariant BF16 window cache. Fixed 750-frame velocity fixture: warm median 4.186→3.652 s (1.15×), exact prompt/lyric/velocity arrays. A reversed tuned pair showed 4.807→3.871 s (1.24×), exact; VM steal differs. Local attention batch4 1.87×. The first all-on path now passed both 8 s and 30 s real AB3 parity. All options off by default.

### DiT: real solver integration

[Optional Ultra backend overlay](pipeline/dit-ultra/integration/README.md): the existing request-to-latent AB3 solver unchanged. For 30 s, 16 evaluations, same Q5_K_M/8 workers and compiler flags, solver **77.181 → 63.090 s (1.22×)**; process **82.843 → 65.273 s**; all 96,000 FP32 latent values identical. Single paired runs, different guest steal rates. A separate rebuild using original generic upstream solver flags with native SIMD kernel flags also matched the original historical 30 s latent exactly. Full application targets provided but not independently tested; no new E2E measurement.

![Actual solver comparison](profiles/figures/dit-solver.svg)

### VAE: further output-head and window optimizations

[New opt-in VAE head / tiling experiments](benchmarks/vae-head-and-tiling/README.md): direct 2-channel spectral head and downstream owned-row trimming preserve the original 128/16 ownership schedule. 30 s decoder observed 80.65 s at 2.68 GiB; trimmed vs direct-head-only identical float PCM, direct-head vs prior native ≤1 PCM16 LSB. Larger 383/16 tiles gave 71.85/76.59 s at 5.01/5.20 GiB, with up to 7 LSB difference against the prior windowing (local seam reference shows differences in both directions). All changes opt-in; no default or E2E speedup claim.

### VAE: large-tile memory optimization

[Exact temporal striping and in-place phase compaction](benchmarks/vae-memory/README.md) preserve the 383/16 ownership partition and match all 2,880,000 FP32 PCM samples. Four-band serial variant 71.28/89.70 s across two runs, peak RSS 2.617/2.612 GiB (previous same partition 5.01–5.20 GiB). Three-band parallel 68.65 s / 2.883 GiB (single observation). VM scheduling varies. Opt-in flags, previous partition and default behavior retained.

![VAE memory and speed tradeoff](benchmarks/vae-memory/memory-speed.svg)

### VAE: exact v2 arena and spatial striping

[VAE exact v2](benchmarks/vae-exact-v2/README.md): 30 s, same 383/16 latent partition, **62.72 s / 1.954 GiB**, all 11,520,000 FP32 PCM bytes identical to both earlier 383/16 references. 2D strips, direct weight packing/share, file-backed advice, final phase view and 1280 MiB THP arena. Prior same-partition samples 71.85/76.59 s at 5.01/5.20 GiB. Single 30 s candidate with 7.64% steal; no universal wall guarantee. Defaults remain opt-in, actual full pipeline repeat pending.

Optional [Winograd F(4,3) 30 s experiment](benchmarks/vae-winograd-v2/README.md) reduces transform-domain products but did not improve measured total CPU work. Same-partition PCM16 max 1 LSB vs exact V2; default remains strict.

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


[DiT global-option write-first allocator](dit/experiments/ultra5-alloc-opt/README.md): restored synthetic allocator overhead, but two fresh warm pairs were 0.900× and 0.923× wall with no CPU win. Exact including NaN poison. Retain strict5 initialized allocation for actual inference.


[DiT final optimization report](dit/experiments/final-report/README.md): precise per-velocity projection count (2.553 TOP; 40.852 TOP for 16 evaluations at S930), paired ABBA and negative results with CPU/steal. No established 1.5× warm speedup; retain the exact baseline and reproducible feature toggles.


[Offline VAE activation placement](benchmarks/vae-arena-plan/README.md): trace 426 allocations, solve non-overlapping lifetime intervals in advance, and validate every placement at runtime with dynamic-fit fallback. 30 s exact V2 replay peak RSS **1.954 → 1.546 GiB**, arena retained high-water 1,247 → 829 MiB (= live floor). 62.718 → 63.171 s decoder wall, all 11,520,000 float PCM bytes exact; not a speed improvement. Separate opt-in for the fixed graph.


[Winograd F4 tile-group 2048 verification](benchmarks/vae-winograd-v2/tilegroup-followup/README.md): two 30 s exact-reference replays averaged 61.708 s vs F4 39.751 s (1.552×); process CPU 431.901→263.740 s, peak RSS 1.955→2.715 GiB. F4 repeats match each other byte-for-byte; vs same-partition exact V2, max 1 PCM16 LSB and SNR 95.416 dB. This is not bitwise-exact to direct convolution. Use only as opt-in when the tiny measured error and additional memory are acceptable.
