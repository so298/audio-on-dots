# Experimental FP32 Winograd transform with batched oneDNN matrix products

This is deliberately separate from the byte-exact memory optimization. It preserves the mathematical learned correlation and the original FP16-roundtrip weight staging, uses strict FP32 for all activations and matrix operations, but changes floating-point summation order. **Do not advertise bitwise parity with the direct convolution.** No model, latent or waveform is included.

## Algorithm

For an ordinary 3×3 correlation:
- F(2×2,3×3): 16 channel-matrix products per 2×2 output tile instead of 36 dense spatial products.
- F(4×4,3×3): 36 channel-matrix products per 4×4 output tile instead of 144.

The phase-packed transposed correlation has a reversed temporal 3-tap kernel and reversed 2-tap frequency kernel for each output phase. Separable F(4,3) × F(2,2) needs 18 products per 4×2 output tile instead of 48. Output groups remain in the prior phase-channel layout and follow the exact existing crop/residual-add schedule.

These are nominal multiplication counts, not hardware FLOP counter measurements. Input/weight transforms and inverse output transforms cost additional memory traffic and arithmetic.

The prototype uses oneDNN batched matmul, shape [transform-domain-index, tile-group, output-channel]. Transformed weights use the primitive's preferred memory layout and are reordered once. Tile groups are balanced for a fixed-size primitive; the last group is zero padded as needed, and only real output tiles are written. Matrix products use the AVX-512 BRG matmul implementation on this guest.

## Model-free shape micros

The synthetic numeric inputs are deterministic random floating arrays, not a song. The large shape is 192×512 spatial, input=256, output=256 (phase variant packs 512 output channels). Warm times from repetitions 1 and 2 (separate per-process measurements), all 8 workers under the shared lock. Cold setup and transform costs are also in the raw logs.

| Kernel | Direct warm s | F2 warm s | F4 warm s | F4 vs direct output SNR |
|---|---:|---:|---:|---:|
| ordinary 3×3 | 0.2172 / 0.2164 | about 0.147 / 0.135 | 0.1229 / 0.0890 | 111.42 dB |
| phase 3×2 | 0.3086 / 0.3328 (F2 run), 0.2946 / 0.4607 (F4 run) | 0.2629 / 0.2337 | 0.2271 / 0.1883 | 116.34 dB |

The direct baseline and transform variants are inside the same process, but host scheduling and cache behavior vary. These are leaf timings, not full VAE or E2E. The transform output errors are not PCM errors. The F4 weight transform is less well-conditioned than F2, so numerical acceptance requires testing decoded existing latents.

## Reproducibility and use

winograd-v2.patch is against source commit f4f7b673 (the verified exact VAE V2 decoder). It adds optional native experimental flags while preserving ordinary direct convolutions by default. Use the same model revision and existing authorized latent from the prior benchmark. Do not redistribute weights or rendered data. Numerical comparison scripts from the memory benchmark can compare complete outputs with no lag fitting.

## Existing-latent 8-second probes

The earlier late-only prototype and the broader THP-arena variant were both replays of the same previously authorized 200-frame latent, not new model generation. PCM16 error computed with exact clipping/quantization and no fitting.

| Variant | Decoder wall | Peak RSS | Guest steal | Max PCM16 LSB vs exact | SNR vs exact | Max LSB vs original upstream | SNR vs upstream |
|---|---:|---:|---:|---:|---:|---:|---:|
| F4 stream 5–6 only, prior time strip | 20.17s | see JSON | 12.75% | 1 | 99.78 dB | 1 | 97.28 dB |
| F4 stream 2–6, THP arena, time-only tail | 18.54s | 2.603 GiB | 10.82% | 1 | 96.46 dB | 1 | 96.62 dB |

Exact V2 THP arena + 2D strip reference: 15.96s at 6.34% steal, 1.606 GiB. The broader F4 run consumed about 100.17 aggregate user+system CPU seconds, versus about 110.44 for exact V2, but its first stage-5 output transform had a large scheduling/first-pass spike and its observed total wall was slower. The two schedules also differ internally. A leaf's multiplication reduction is not a guarantee of equal full-decoder wall speed.

This is an optional non-bitwise route. These PCM16 errors are numerical results only, not a listening test or a claim about future latent distributions.

### Rebuild and replay the model route

```sh
# On the exact V2 source revision, from repo root:
git apply ace-music/benchmarks/vae-winograd-v2/winograd-v2.patch
make -C ace-music/native native-fast
ace-music/benchmarks/vae-winograd-v2/tools/replay.sh f4 \
  ./ace-music/native/native-fast "$MODEL" "$INDEX" "$EXISTING_LATENT" 750 /tmp/ace-wino
python3 ace-music/benchmarks/vae-exact-v2/tools/quality.py "$EXACT_REFERENCE" /tmp/ace-wino/f4.f32 --partition 383 16
```

The 8s test additionally sets `NATIVE_CHUNK=200 NATIVE_ARENA_MIB=1536` and uses 200 frames. The full clip uses 383/16 latent ownership and a larger arena capacity. The script selects the broad stream-2-to-6 experimental F4 route. No changed default precision or third-party model implementation is implied.

## 30-second whole-decoder replay

Same previously fixed authorized 750-frame latent and **383/16 ownership** in both routes. Both use strict FP32 and the same original model revision. The exact reference uses time × frequency strips from stage 4 and a 1280MiB THP arena; the broad F4 route uses time-only strips from stage 2 and a 2048MiB arena. Both include the full VAE decoder graph and inverse STFT, with lazy setup. Process wall includes loading/index writing overhead separately in the JSON monitor records.

![F4 vs exact 30s](f4-30s.svg)

| 30s replay | Exact V2 | F4 stream 2–6 |
|---|---:|---:|
| Decoder wall | 62.718s | 69.302s |
| Monitored process wall | 63.019s | 69.701s |
| User + system CPU | 436.102s | 442.845s |
| Guest aggregate steal | 7.638% | 20.961% |
| Process peak RSS | 1.954GiB | 3.040GiB |
| Arena high-water | 1247MiB | 1950MiB |
| Nominal dense-equivalent work | 31.634TF | 30.787TF |
| Nominal matrix-product work (includes unaffected layers) | 31.634TF | 12.661TF |

Against the exact same-partition native reference, the F4 path differed in 22,873 of 2,880,000 int16 samples, maximum 1 LSB, SNR 95.416dB, floating maximum absolute error 4.09e−6. The 15s ownership join's ±20ms band was also at most 1 LSB (SNR 100.82dB). Against upstream *128/16* partition PCM16, the full result was maximum 7 LSB/SNR94.583dB; that comparison includes shifted partition joins (even exact 383/16 already differs by up to 7 LSB, SNR95.482dB). Numerical checks are not listening tests and do not prove error bounds on arbitrary latent inputs.

**Do not claim a decoder speed-up from these results.** The transformed matrix products reduce the counted multiplication work by about 60% relative to the direct-reference total, excluding transform arithmetic, padding of the final group, transformed storage overhead, and additional traffic. In this run the guest was heavily contended, wall was slower, and aggregate CPU time was nearly the same (+1.55%). Memory grew around 1.09GiB. This motivates reducing transform-buffer traffic and execution setup; it does not replace the faster verified exact V2 path by default.


## Follow-up: tile group 2048

The later [repeated 30 s F4 2048 comparison](tilegroup-followup/README.md) observed 61.708→39.751 s (1.55×) and 431.901→263.740 CPU seconds across two runs per path, with F4 output byte-identical to the earlier F4 512 route. This supersedes the earlier negative latency observation for group512, but the bitwise distinction and higher RSS remain. See the later report for the shape/flag differences and limits.
