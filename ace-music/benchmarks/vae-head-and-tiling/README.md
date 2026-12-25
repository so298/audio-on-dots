# ACE Music Flash: specialize the 2-channel output head; avoid redundant time rows

Decoder-only, CPU-only, 8 OpenMP workers. Replays two *existing* 8 s/30 s latents from the repository's earlier experiments. The LM, DiT, conditioning, sample rate and input latents are not changed. These experiments do not generate new latents. Do not mistake a per-leaf or decoder speedup for a full-pipeline speedup.

<!-- BEGIN MEASURED TABLE -->
## Measured decoder replays

| Clip | Configuration — individual run | Decoder time | Head bucket | Peak RSS | Guest steal | Accounted CPUs |
|---|---|---:|---:|---:|---:|---:|
| 30s | Prior oneDNN · 128/16 | 88.49s | not recorded | 2.69 GiB | 8.0% | 6.38 |
| 8s | oneDNN · A1 | 19.56s | 1.157s | 3.41 GiB | 7.6% | 6.49 |
| 8s | direct · B1 | 32.09s | 0.626s | 3.41 GiB | 18.1% | 5.11 |
| 8s | direct · B2 | 42.49s | 0.845s | 3.41 GiB | 24.4% | 4.98 |
| 8s | oneDNN · A2 | 33.89s | 2.690s | 3.41 GiB | 15.0% | 4.92 |
| 30s | Direct head · 128/16 | 134.53s | 2.282s | 2.69 GiB | 17.1% | 5.23 |
| 30s | Direct + trim · 128/16 | 80.65s | 1.373s | 2.68 GiB | 11.6% | 6.27 |
| 30s | Direct head · 383/16 · 1 | 71.85s | 1.437s | 5.01 GiB | 8.4% | 6.47 |
| 30s | Direct head · 383/16 · 2 | 76.59s | 1.302s | 5.20 GiB | 8.3% | 6.49 |

![Individual VAE runs, with guest steal](timing.svg)

同じ8秒latent・同じ窓の4実行では、ステレオ合計の出力層が oneDNN の **1.157 / 2.690 秒**に対し、専用カーネルは **0.626 / 0.845 秒**。出力層自体は4回の全範囲で短くなったが、ゲストのstealが7.6–24.4%まで変動し、デコーダ全体が常に短くなるとまではいえない。専用カーネルの30秒128/16は元のnative出力に対し最大1 PCM16 LSB / 100.60 dB。

**元の窓を維持する案**：128/16のまま専用head＋所有区間のcropで **80.65秒 / 2.68 GiB**（steal 11.6%）。同じheadのcropなしと、全2,880,000個の**float32値がバイト単位で一致**した。旧oneDNN出力との差は最大1 PCM16 LSBで、差はcropではなく出力層の加算順によるもの。対象はこの30秒latentであり、他の形状までbitwise一致を保証するものではない。

30秒で383/16に広げた2回は **71.85 / 76.59秒、ピーク5.01 / 5.20 GiB**。出力float32は2回で全バイト一致。旧128/16の過去の測定は **88.49秒 / 2.69 GiB**（3回ともsteal約8%、約6.4–6.5 CPU相当）。個別には1.23× / 1.16×、平均74.22秒に対して1.19×。旧設定は1試行だけで、曲生成全体の値でも、繰り返し保証される倍率でもない。128/16の同条件コードでも、CPU競合の強い測定では大きく時間が延びた。

30秒の128/16旧native対383/16は全体98.55dB・最大7LSB。4.80秒の旧継ぎ目前後20msを、左右に24 latentフレームずつある独立の中央参照と比較すると、383/16の3,840個のPCM16値は全て一致し、128/16のほうが最大7LSBずれていた。元の出力との差がそのまま劣化とは限らない。逆に新しい15.00秒継ぎ目では128/16が中央参照にPCM16完全一致、383/16は最大3LSBずれた。窓を移動させると誤差が出る場所も動く。別の曲の可聴性までは判断できない。

<!-- END MEASURED TABLE -->

## Why the previous head was slow

This last correlation is unusual: NHWC with 128 input channels, a 7×7 filter, but just two output channels (real/imaginary). An ordinary oneDNN BRGEMM is excellent on the larger internal channel matrices but doesn't have broad output-channel parallelism here. The Flash-only AVX-512 leaf evaluates **eight adjacent frequency bins × both outputs** in one span. It loads each 16-channel pair of weight vectors once, reuses them at eight positions, then reduces the channel-lane accumulators after all 49 taps. No im2col, planar activation copy, lower precision, or model retraining. The boundary path clips taps explicitly. The model's F32 container and existing FP16-roundtrip weight staging are unchanged; FP32 FMA accumulation order changes. Not bit exact.

The alternate output head is **opt-in** (`NATIVE_HEAD=direct` in `native-fast`). The default / `NATIVE_HEAD=onednn` follows the older path; the portable non-AVX512 build does not enable the new leaf.

## Two ways to change time tiling (not equivalent!)

- **Change partition**: for the 750-frame latent, seven 128-frame input windows with 16-frame overlap evaluate 896 frame-equivalents. Two 383-frame windows with the same overlap evaluate 766. Jumps in the ownership schedule shift from 4.80, 9.28, 13.76, 18.24, 22.72 and 27.20 s to 15.00 s. Fewer repeated rows cost more peak memory. This option changes padding context near the joins even at unchanged precision; see the old *and* new 20 ms seam bands.
- **Keep partition, trim unused rows**: after stream 1 the time lattice already has four STFT frames per latent. Each remaining stream block has two non-pointwise ops, each with temporal radius one. The learned 7×7 spectrum head has radius three; the centered 4096-point inverse STFT, hop 480, needs at most five more frames on either side. After streams 1 and 4 we can keep the original window's ownership interval with guard `5 + 3 + 2*(6-i)` on each side, clipped to its original boundaries. Slicing is a contiguous NHWC row view (no copy), not a second audio crossfade. On the original 750-frame run this removes ~10.3% of input time rows at streams 2–4 and ~12.3% at streams 5–6, **not** percentages of total wall time. Cropping must be disabled for different temporal kernel sizes or stride schedules.

## Measurement

Use the exact release decoder weights for ACE Music V1 Flash ([GGUF revision](https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF/tree/ecafd84bdfeb3335ef97736c56b1cd21bada8000)); upstream graph revision `ServeurpersoCom/acemusic.cpp@53bc029`. The guest exposes Xeon Platinum 8573C AVX-512; no GPU or AMX is assumed. Each row is a separate fresh process, using warm filesystem cache; decoder wall times include lazy primitive/weight setup, exclude opening the model and saving the PCM. No benchmark runs are intentionally concurrent. The monitor acquires a per-VM cooperative lock for each run and samples /proc/stat plus child resource counters. Guest steal is a scheduling observation, not proof of how the host is shared.

Raw per-op logs, per-child and per-guest counters, and quantized whole-wave/seam error measurements are in [data/](data/). Plot-ready measurements: [timings.csv](timings.csv). A retained high-steal trial is not substituted away or used as evidence for a speedup. There are too few trials to estimate a production distribution.

## Reproduction

Build `ace-music/native/native-fast` as documented in its README. Use the trusted matching `model.idx` and local planar latent (128 float32 channels at 25 Hz); never commit checkpoints, audio, or latents. From this directory:

```sh
tools/replay.sh base ./native-fast "$MODEL" "$IDX" "$LATENT" 750 128 onednn /tmp/ace-test
tools/replay.sh head ./native-fast "$MODEL" "$IDX" "$LATENT" 750 128 direct /tmp/ace-test
NATIVE_TRIM=owned tools/replay.sh trim ./native-fast "$MODEL" "$IDX" "$LATENT" 750 128 direct /tmp/ace-test
tools/replay.sh large ./native-fast "$MODEL" "$IDX" "$LATENT" 750 383 direct /tmp/ace-test
python3 tools/quality.py /tmp/ace-test/base.f32 /tmp/ace-test/large.f32 \
    --partition 128 16 --partition 383 16
```

Compare with the previously generated matching upstream PCM16 WAV using the same quality script. PCM16 is clipped to ±1, multiplied by 32767 and converted toward zero, without gain/lag fitting. For these non-silent clips, null SNR means identical PCM16 samples (zero mean-squared error). Maximum PCM error and seam windows accompany SNR; waveform checks on one latent per duration are not a listening test or a general quality guarantee.

### Checking a seam against its local full context

A direct comparison against the older chunked baseline only establishes a *difference*. It does not by itself show which schedule is closer to the untruncated graph. Extract a 48-latent-frame slice centered on one join, decode it as a single window, then inspect the central 40 ms (±20 ms). The 24-frame margins exceed the Flash decoder's temporal receptive field for the tested center. Keep the head implementation fixed in all three paths.

```sh
python3 tools/seam_probe.py cut --latent "$LATENT" --center 120 --out /tmp/local.latent.f32
tools/replay.sh local ./native-fast "$MODEL" "$IDX" /tmp/local.latent.f32 48 48 direct /tmp/ace-test
python3 tools/seam_probe.py score --center 120 --oracle /tmp/ace-test/local.f32 --output /tmp/ace-test/large.f32
```

This is a local interior check, not a full 30-second untiled benchmark, perceptual test or bitwise guarantee for every seed. The separate [experimental Winograd variant](experiments/winograd/README.md) is not enabled by either production switch.
