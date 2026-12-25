# Winograd F4 tile-group follow-up

The prior F4 experiment used target group cap512. Each transform-domain matmul batch required three separate parallel phases (input transform, batched matrix multiply, output transform), repeated many times per late-stage convolution. VM scheduling and barriers motivate testing a larger cap2048. This does not change the transform, original learned weight staging, model, latent partition, or strict FP32 arithmetic. The old F4 source already supports this flag; no change to default native V2 or the strict E2E configuration is made.

## 8-second existing-latent replay

| Metric | Exact V2 (no F4) | F4 group512 | F4 group2048 |
|---|---:|---:|---:|
| Decoder wall (s) | 15.965 | 18.541 | 15.773 |
| Process wall (s) | 16.075 | 18.634 | 15.874 |
| Aggregate CPU (s) | 110.444 | 100.168 | 92.538 |
| Peak RSS (GiB) | 1.606 | 2.603 | 2.343 |
| Guest steal (%) | 6.34 | 10.82 | 13.30 |
| F4 setup bucket (s) | — | 0.505 | 0.081 |
| F4 input transform bucket (s) | — | 1.160 | 1.416 |
| F4 matrix product bucket (s) | — | 6.164 | 7.209 |
| F4 output transform bucket (s) | — | 3.002 | 1.215 |

All float32 decoded bytes match the prior F4 group512 output. Relative to the exact same-partition native V2 reference, PCM16 maximum error remains 1 LSB, SNR96.4566dB, float max abs error4.20e−6. Relative to same-partition upstream GGML `decode-200.wav`, PCM16 maximum1 LSB and SNR96.6165dB. These are one-clip numeric comparisons, not listening tests.

The 2048-group run used the same time-only broad-F4 tail as group512, with virtual arena capacity 2048MiB versus previous 1536MiB. Despite larger caps, actual arena high-water was 1263MiB versus 1528MiB; the packing and reuse sequence changed. No overflow. It consumed about 7.6% fewer aggregate CPU seconds and 14.9% lower decoder wall than previous F4 group512, even though measured guest steal was higher. That is a promising observation, not a repeated controlled proof or an exact-FP32 speed claim. Transform matmul wall itself increased, output-transform and lazy setup decreased. Causal attribution to synchronization alone is not established.

Reproduce with the F4 optional source patch already documented in the parent benchmark. Export `NATIVE_WINO_TILES=2048` instead of 512, 200-frame latent, `NATIVE_CHUNK=200 NATIVE_ARENA_MIB=2048 NATIVE_TAIL_FROM=2 NATIVE_TAIL_STRIP=768 NATIVE_FREQ_STRIP=0`. Keep all other F4 replay flags unchanged (strict FP32, stream2–6 ordinary+phase F4, oneDNN matmul, eight workers). The earlier `tools/replay.sh` fixes the group to512; use the follow-up script or edit that flag for this experiment.

## 30-second follow-up with same latent ownership

The 8s observation warranted a single full-length replay. Both F4 configurations run the same fixed 750-frame latent using chunk383/overlap16, time-only tail from stream2, max768 STFT rows (three slabs of 528 rows), ordinary and phase F4 in streams2–6, strict FP32, and unchanged native pre-split/ISTFT paths. Target tile group2048 used a virtual arena capacity2560MiB to avoid a scratch-space overflow; actual high-water remained well below capacity. Exact V2 uses a different internal 2D strip geometry, but the same 383/16 ownership and weights.

![Measured 8s and 30s model-stage comparison](f4-tilegroups.svg)

| 30s metric | Exact V2 | F4 group512 | F4 group2048 |
|---|---:|---:|---:|
| Decoder wall | 62.718s | 69.302s | **44.473s** |
| Process wall | 63.019s | 69.701s | 44.790s |
| Aggregate CPU | 436.102s | 442.845s | **278.226s** |
| Guest aggregate steal | 7.64% | 20.96% | 11.26% |
| Peak RSS | 1.954GiB | 3.040GiB | 2.714GiB |
| Arena capacity/high-water | 1280/1247MiB | 2048/1950MiB | 2560/1614MiB |
| F4 setup buckets | — | 0.146s | 0.327s |
| F4 input transform buckets | — | 6.028s | 3.682s |
| F4 matrix product buckets | — | 33.631s | 20.166s |
| F4 output transform buckets | — | 7.402s | 2.992s |

The entire 11,520,000-byte float32 PCM buffer is **bitwise identical between both F4 group sizes**. No bitwise parity is claimed with exact V2: max1 PCM16 LSB, SNR95.416dB, float maximum absolute error4.09e−6; 15s ownership-join band max1 LSB and SNR100.816dB. Comparison to original upstream *128/16* reference gives max7 LSB/SNR94.583dB, including the earlier shifted-join difference. See numeric quality JSONs; the waveform itself is not included.

Relative to exact V2, this observed decoder wall is 1.410× the decoder throughput, with 1.567× as much output per aggregate CPU-second (36.2% CPU reduction); RSS is 0.760GiB higher. Relative to F4 group512, wall is 35.8% lower and CPU 37.2% lower. In the 30s pair the older run experienced substantially more guest steal (20.96%→11.26%), so neither percentage establishes a controlled independent group-size speedup; however the aggregate CPU work also fell substantially, and the 8s target-group test improved under higher measured steal. A broader repeated benchmark would be needed for a default recommendation. This supports the optional **faster, non-bitwise** F4 route, separate from the stricter low-memory exact variants and any completed E2E measurement. No new music generation or listening assessment was performed.

### Reproduce

Apply the optional F4 patch and build as in the parent benchmark, then run the `tools/replay.sh` here (fixed target group2048, default virtual arena2560MiB and chunk383):

```sh
P=ace-music/benchmarks/vae-winograd-v2/tilegroup-followup
"$P/tools/replay.sh" f4-group2048 ./ace-music/native/native-fast "$MODEL" "$INDEX" "$EXISTING_LATENT" 750 /tmp/ace-wino2048
cmp "$PRIOR_F4_512_OUTPUT" /tmp/ace-wino2048/f4-group2048.f32
python3 ace-music/benchmarks/vae-exact-v2/tools/quality.py "$EXACT_383_REFERENCE" /tmp/ace-wino2048/f4-group2048.f32 --partition 383 16
```

The 8s replay instead exports `NATIVE_CHUNK=200 NATIVE_ARENA_MIB=2048`. Changes to model, latent partition, math precision, or shape require fresh numerical checks. The default non-F4 native code remains unchanged.

## Repeated 30s comparison: F4 → exact → F4

A single faster measurement can reflect VM scheduling. We therefore ran exact V2 reverse B and then F4 group2048 reverse A2, unchanged inputs/configuration within each route. All subprocesses held the same exclusive cooperative benchmark lock individually; other workers could use the lock between runs. Exact B compares byte-identically to the earlier clean V2 reference. F4 A1/A2 and F4 group512 are all byte-identical to each other. F4 A2 vs exact B remains maximum1 PCM16 LSB/SNR95.416dB on the same 383/16 partition. Full raw numeric logs, monitoring data and quality summaries are included.

![Two clean standalone timings per route](f4-paired-30s.svg)

| Measured clean 30s run | Decoder wall | Process wall | Aggregate CPU | Peak RSS | Guest steal |
|---|---:|---:|---:|---:|---:|
| Exact V2 earlier | 62.718s | 63.019s | 436.102s | 1.954GiB | 7.64% |
| F4 group2048 A1 | 44.473s | 44.790s | 278.226s | 2.714GiB | 11.26% |
| Exact V2 reverse B | 60.698s | 60.881s | 427.700s | 1.955GiB | 7.41% |
| F4 group2048 reverse A2 | 35.028s | 35.331s | 249.255s | 2.715GiB | 5.93% |
| **Exact mean** | **61.708s** | **61.950s** | **431.901s** | **1.955GiB** | **7.52%** |
| **F4 mean** | **39.751s** | **40.061s** | **263.740s** | **2.715GiB** | **8.60%** |

Within this fixed workload, the F4 group2048 route has **1.55× mean decoder throughput and 1.64× mean throughput per aggregate CPU-second** relative to the exact V2 route (mean CPU work reduced 38.9%). Both F4 runs used less CPU despite different scheduling, and the mean observed steal was higher for F4. The F4 group2048 arena high-water and peak-live values were identical across repeats (1614.18MiB and 1281.98MiB); both had zero overflow. Higher process peak RSS (+0.76GiB vs exact V2) and changed summation order are the trade-offs. This is still a small set of same-latent observations, not a guarantee for arbitrary model inputs, durations, or shared VM load.

**Recommendation:** for this tested workload, when RAM is sufficient and numerically near-identical (not bitwise) output is acceptable, choose optional F4 group2048 as the faster candidate; keep V2 exact for bitwise-sensitive work, and the separately validated 830MiB planned-arena route when memory is the priority. Do not change existing defaults or claim this is a strict E2E improvement until an actual application pipeline has separately been measured.
