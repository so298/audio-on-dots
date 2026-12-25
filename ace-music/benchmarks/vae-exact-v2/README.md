# VAE exact v2: spatial strips, weight preparation and page-aware activation storage

The goal is to reduce CPU time and memory while preserving the existing 383/16 latent partition and the exact FP32 native-direct PCM. All tests use the existing authorized Flash latent inputs. No new latents, model files or audio are included. These switches are experiments/opt-ins, not changed defaults.

<!-- MEASURED_BEGIN -->
## 実測結果

| Clip | 設定 | VAE wall | Peak RSS | Minor faults | System CPU | Guest steal | Float32一致 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8s | time-only reference | 20.97s | 2.399 GiB | 2.867M | 18.75s | 9.6% | 一致 |
| 8s | time × freq strips | 19.45s | 2.082 GiB | 2.893M | 10.51s | 9.4% | 一致 |
| 8s | pool experiment reference | 21.06s | 2.399 GiB | 2.864M | 21.49s | 8.4% | 一致 |
| 8s | pool 768 MiB | 20.39s | 2.797 GiB | 1.901M | 14.16s | 10.9% | 一致 |
| 8s | direct packing + page advice | 18.68s | 1.724 GiB | 2.726M | 12.56s | 7.9% | 一致 |
| 8s | combined exact, no pool | 32.74s | 1.406 GiB | 2.714M | 21.38s | 22.5% | 一致 |
| 8s | combined exact + pool | 20.11s | 1.723 GiB | 1.324M | 9.62s | 11.1% | 一致 |
| 8s | exact + THP direct + final phase view | 25.02s | 1.340 GiB | 0.207M | 7.57s | 13.1% | 一致 |
| 8s | exact + THP arena + final phase view | 15.96s | 1.606 GiB | 0.202M | 1.33s | 6.3% | 一致 |
| 30s | exact + THP arena 383/16 | 62.72s | 1.954 GiB | 0.216M | 3.10s | 7.6% | 一致 |

![8s memory, time, page faults](exact-8s.svg)

![30s memory, time, page faults](exact-30s.svg)

**主な観測**
- 8秒：20.97→15.96秒、2.399→1.606 GiB、minor page fault 2,866,756→202,136回、system CPU 18.75→1.33秒。Arena＋THP版の出力は全float32一致。VM stealが9.6→6.3%と変わっているので速度倍率は単発の観測とし、全曲の保証値にしない。
- 30秒383/16：62.72秒、1.954 GiB、guest steal 7.6%、元の383/16参照との比較で 全float32一致。

比較対象が8秒か30秒か、同一partitionかを明確に分ける。RSS差の一部はファイルマッピングのresident量であり、匿名activationとは区別する。THP版はVM上で有効になったhintであって別カーネルでの効果を保証しない。

<!-- MEASURED_END -->

## What changed

### Two-axis exact receptive-field strips

The earlier implementation limited late activations along the time dimension, preserving the original latent windows and single inverse STFT for each window. The new version can also limit the frequency dimension. After a chosen stream, the prefix tensor remains at its original spatial resolution. Later blocks operate on smaller rectangles with full-context halos and the exact same local graph. Their owned spectrum rectangles are copied into the full-sized planar spectrum before inverse STFT.

Time halo starts at 3 rows for the 7-tap spectrum head and expands by 2 rows for each remaining time-stride-one stream block. Frequency halo is computed in integer coordinates. If an output frequency index is j, the phase group index for the preceding transposed correlation is floor((j + sf/2) / sf). Reverse that mapping over the required output interval, then expand by the phase filter padding/support and the preceding 3-tap conv1. The Flash frequency hierarchy's input-grid halo is 3 bins for all tested post-stride start blocks. This bound retains *all* required inputs for owned output cells, without extra PCM joins.

The learned Snake activations are frequency-indexed, not spatially invariant. Each sliced tensor therefore carries its **global frequency origin and full model frequency extent**; coefficients are loaded using the global index rather than renumbering each crop. The phase upsample multiplies the origin by its stride. The model-free bounds unit checks the exact discrete support (63,180 geometry/rounding cases). The 32-frame and 200-frame actual replays compare all float32 bytes to the existing exact direct decoder.

Switches: NATIVE_TAIL_STRIP=512 (time cap in STFT rows), NATIVE_TAIL_FROM=4, NATIVE_FREQ_STRIP=80 (frequency cap at that start block), NATIVE_STRIP_ALIGN=1 (default).

### Direct weight placement, reuse and read-only mapping residency

The old path rounded original F32 weights through F16 staging, expanded back to F32 in a large temporary contiguous OHWI buffer, then used a oneDNN reorder to produce its chosen blocked layout. The new optional direct pack reads the oneDNN weight descriptor's outer strides and inner block indices. Four small per-dimension offset tables map each logical weight coordinate to its exact packed-memory address. The same FP16 rounding and phase reversal are applied while writing the packed destination. Any padded locations are zeroed; unsupported descriptors fall back to the library reorder.

Model-free unit tests compare both the complete packed memory and complete convolution output against the existing reorder on seven actual oneDNN blocked layouts, including odd channel counts and transposed phase kernels. A same-model logical weight can be reused by a new time/frequency shape only when its complete oneDNN weight descriptor is exactly equal.

After a persistent pack is complete, the original read-only mmap's fully contained weight pages can be given MADV_DONTNEED. It never changes the model file or the prepared weight bytes. If another shape later needs original values, Linux faults pages in again. **This lowers file-backed process residency; file cache may remain reclaimable in the guest**, so it must not be confused with removing live anonymous activations. The separate process RSS samples show both RssAnon and RssFile.

Switches: NATIVE_PACK_DIRECT=1, NATIVE_SHARE_PACKED=1, NATIVE_DROP_PACKED_WEIGHTS=1.

### Why allocation reuse and THP matter in this VM

The original 8-second time-strip run incurred approximately 2.86 million minor page faults and 18.7–21.5 system CPU seconds aggregated over the workers. Even tensors that skip serial zero-initialization still first-touch large anonymous pages on writes. A capped pool retains compatible sizes and evicts idle entries before exceeding its live-plus-idle soft budget. An anonymous coalescing arena can reuse the same physical pages across different tensor shapes, rather than requiring a size-class match.

The guest kernel **actually supports transparent huge pages on advised anonymous memory**. A model-free 256 MiB, 2 MiB-aligned mapping with MADV_HUGEPAGE showed all 262144 KiB resident as AnonHugePages, and 166 touch-path minor faults versus 65,581 without the hint. Wall times 0.035 and 0.226 s were at different guest steal levels; this is proof of page-size behavior, not a controlled latency ratio. The hint applies to private allocations in this process, does not modify system settings or host resource limits, and the kernel may ignore it under different memory pressure.

Allocation choices are optional and mutually prioritized (arena if enabled, otherwise huge-direct if enabled, otherwise pool):
- NATIVE_POOL_MIB=512, NATIVE_POOL_TOTAL_MIB=1000: retain cached activation slots; a soft cap, **not total process RSS**.
- NATIVE_ARENA_MIB=1024, NATIVE_ARENA_HUGE=1: page-aligned anonymous arena, best-fit allocations and adjacent range coalescing. Overflow uses ordinary allocation; the virtual arena capacity is not a hard RSS limit.
- Experimental alternative in experiments/huge-direct/: per-allocation NATIVE_HUGE_ALLOC=1 hugepage hint for tensors at least 2 MiB, immediately unmapped on release; no arena retention. The selected native main uses the coalescing arena.

### Last-block packed-phase view

The final stream's phase-packed output already contains the expanded frequency samples in order, with a one-column alignment shift. The dedicated two-channel spectrum head can read this layout itself. It is unnecessary to compact every final activation row first. Optional mode 2 adds the skip residual in phase storage and reads that view; optional mode 1 adds the same FP32 residual in each head tap load. Both arithmetic paths are byte-checked in model-free head tests. The head must be the dedicated direct AVX-512 leaf; oneDNN is not given an invalid/nonstandard descriptor.

## Measurement and numerical limits

Same existing 8-second or 30-second latent and matching Flash model revision as the prior reports. No new latent generation. Strict FP32, prior FP16-roundtrip weight staging, 8 OpenMP workers unless explicitly specified. Every child process is serialized through the cooperative benchmark lock; the host is still shared with unknown workloads. Process RSS, page faults, system and user CPU seconds and guest aggregate steal accompany timestamps. Wall time includes lazy prepare and computation, not a hardware-counter measurement.

The exact reference is the previous native-direct decoder **at the same latent partition**. A different partition (e.g. one full context instead of two 383/16 windows) is a separate waveform-conditioning experiment, not an exactness failure. A numeric comparison on one latent per duration does not establish perceptual equivalence on all clips.

See raw numeric logs and quality JSON files in data/, timings.csv, and the prior memory/head benchmarks. No protected recordings, checkpoints, prompts, PCM or latent data are distributed.

## Verified 30-second exact recipe

Build native-fast from ace-music/native. With the trusted matching model index and original fixed latent:
```sh
tools/replay.sh candidate ./native-fast "$MODEL" "$IDX" "$LATENT" 750 /tmp/ace-exact
cmp /tmp/old-383-reference.f32 /tmp/ace-exact/candidate.f32
python3 tools/quality.py /tmp/old-383-reference.f32 /tmp/ace-exact/candidate.f32 --partition 383 16
```
This uses the 1280 MiB virtual activation arena and the selected exact flags (no reduced-precision convolution). Reproducing the same partition matters. The prior 128/16 upstream reference differs at moved join locations by up to seven PCM16 LSB; the new 383/16 output has the exact same 11,520,000 bytes as the previous 383/16 routes.

The included nominal_work.py computes dense reference work from tensor shapes and operation logs, including padded positions, halo repeats, and phase-expanded channels. It is not a measurement of hardware FMA events or memory bandwidth. Keep that distinction when interpreting achieved GFLOP/s.

The direct-pack, arena, phase-head and bounds unit results are included. The parallel inverse STFT test was byte-exact but the serial transform was already negligible (roughly 0.028s at 1,532 frames); do not enable it for performance without another measurement. A separate arbitrary-strided oneDNN probe was abandoned when generic execution did not complete promptly; it was not used in the selected path.
