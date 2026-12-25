# ACE Music Flash: low-memory large-window decoder

The previous FP32 direct-spectrum-head implementation could decode the 30 s existing latent in two 383-frame windows, with a 16-frame overlap. That used roughly 5.1 GiB process RSS. The goal is to keep exactly the same two latent windows and their 15.00 s PCM ownership boundary while reducing transient activation memory. No new latents, weights, or audio are included. All variants continue to use FP32 convolutions and the prior FP16-roundtrip staging of stored F32 weights.

<!-- MEASURED_BEGIN -->
## 実測結果（30秒の固定latent・8 workers）

| 設定 | VAE wall | peak RSS | steal | CPU相当 | 同一383/16 PCM |
|---|---:|---:|---:|---:|---:|
| Prior direct, 383/16 (1) | 71.85s | 5.013 GiB | 8.4% | 6.47 | 全float32一致 |
| Prior direct, 383/16 (2) | 76.59s | 5.204 GiB | 8.3% | 6.49 | 全float32一致 |
| Matched direct baseline | 81.46s | 5.204 GiB | 10.1% | 6.49 | 全float32一致 |
| Four stripes, stage 4 | 87.22s | 2.803 GiB | 12.6% | 6.01 | 全float32一致 |
| Serial compaction | 70.43s | 4.406 GiB | 8.2% | 6.57 | 全float32一致 |
| Four stripes + serial compact (1) | 71.28s | 2.617 GiB | 7.5% | 6.39 | 全float32一致 |
| Four stripes + serial compact (2) | 89.70s | 2.612 GiB | 11.6% | 5.83 | 全float32一致 |
| Parallel compaction | 84.94s | 4.427 GiB | 11.4% | 5.77 | 全float32一致 |
| Three stripes + parallel compact | 68.65s | 2.883 GiB | 8.2% | 6.58 | 全float32一致 |
| Two stripes + parallel compact (1) | 71.93s | 3.089 GiB | 8.9% | 6.40 | 全float32一致 |

![Measured memory-speed tradeoff](memory-speed.svg)

**実用候補**：元の383/16 partitionを保ったまま NATIVE_TAIL_STRIP=512 NATIVE_TAIL_FROM=4 NATIVE_INPLACE_PHASE=1。以前の383/16で5.0–5.2 GiB必要だったpeak RSSを約2.62 GiBへ。71.28秒の測定で従来の71.85–76.59秒帯を維持し、PCMは全float32一致。CPU競合条件の差も併記した。

- 4帯に分割：87.22秒、2.803 GiB。対照よりRSS 46.1%削減（単発wall比 0.93×、割当変動あり）。
- serial compactionのみ：70.43秒、4.406 GiB。対照よりRSS 15.3%削減（単発wall比 1.16×、割当変動あり）。
- parallel compactionのみ：84.94秒、4.427 GiB。対照よりRSS 14.9%削減（単発wall比 0.96×、割当変動あり）。
- 4帯＋serial compaction：71.28秒、2.617 GiB。対照よりRSS 49.7%削減（単発wall比 1.14×、割当変動あり）。
- 3帯＋parallel compaction：68.65秒、2.883 GiB。対照よりRSS 44.6%削減（単発wall比 1.19×、割当変動あり）。
- 2帯＋parallel compaction：71.93秒、3.089 GiB。対照よりRSS 40.6%削減（単発wall比 1.13×、割当変動あり）。
- 同じ4帯＋serial設定の2回：71.28/89.70秒（平均80.49秒）、2.617/2.612 GiB。

同一計算・同一partitionのPCMを比較し、1,440,000 samples × 2ch の全float32値を評価した。メモリ削減は所有する大きなactivationを減らした結果であり、精度の削減ではない。guest stealと子プロセスCPU時間が変動するので、これらは記録された実行時間であって、必ず速くなることを保証しない。

<!-- MEASURED_END -->

## Two independent methods

### 1. Exact temporal striping of the late graph

After stream 1, the output time lattice expands to four STFT frames per input latent frame, and does not grow further. At this point frequency still expands up to 2,048 bins. The original native graph retained all time rows through this expansion. A 383-latent-frame window reaches 1,532 STFT time rows, so even a single 128-channel output occupies approximately 1.50 GiB (1,532 × 2,048 × 128 × 4 bytes).

We can keep the earlier low-frequency tensor, then run downstream blocks in time strips. For the Flash graph, each remaining stream block uses two 3-tap temporal correlations; its local temporal radius is two rows. The final spectrum head uses seven taps (radius three). To run from block `first` onward we therefore use per-side halo

```
R = 2 * (7 - first) + 3
```

within that original window. All strips retain the full frequency axis. We copy only the owned output spectrum rows, and run **one inverse STFT on the reconstructed complete spectrum**. This does not add another waveform join or move the latent window boundary. Halo rows are recomputed; balanced strip widths let the oneDNN primitives and packed weights be reused for every strip, including the first and last. A 512-row cap with first=4 and input_time=1532 generates four 397-row strips, each with a 9-row halo. The memory tradeoff is controlled without changing model precision or waveform ownership.

### 2. In-place phase-output compaction and skip addition

For the post-stride blocks with time stride 1, the phase-packed transposed-convolution output already contains the next spatial frequency row in order, plus an extra boundary group. Instead of materializing both that tensor and the next upsampled residual-output tensor, compact each row toward its lower address while adding the skip projection. The new output row may be shorter than its source. The scalar ordering used by the older disjoint-buffer addition is preserved.

Two implementations are available:
- `NATIVE_INPLACE_PHASE=1`: parallel residual addition on the old buffer, ascending serial row compaction.
- `NATIVE_INPLACE_PHASE=parallel`: divide rows among OpenMP workers. A worker's destination addresses are never higher than its source, but another worker can overwrite its trailing source rows. Snapshot just the vulnerable row suffix before a barrier, then walk each local row low-to-high, fusing the skip addition and copy. Output ranges do not overlap between workers. No extra full-sized activation is required.

For original and new per-row lengths $L_o$ and $L_n$, let the contiguous source start of row $r$ be $rL_o+s$ for nonnegative phase shift $s$, destination start $rL_n$, with $L_o\ge L_n$. An OpenMP worker owns rows $[a,b)$, and later workers can only write at addresses $\ge bL_n$. Save its suffix of rows satisfying $rL_o+s+L_n>bL_n$ before any writes. Earlier workers cannot affect this worker's inputs because their destination ends at or below $aL_n$, while this worker's source addresses start at or above $aL_o+s$. Unprotected rows therefore cannot be modified by other workers; ascending local traversal prevents same-worker overwrites. This is a restricted in-place layout transform, not a general convolution aliasing trick.

The exact implementation is independent of oneDNN's JIT. The model-free unit test checks both compactors against a disjoint-buffer reference, and the strip bounds test checks the complete receptive-field halo.

### Defaults and safety

Both options are disabled by default. Set `NATIVE_TAIL_STRIP=0` and `NATIVE_INPLACE_PHASE=off` for the previous graph. Strip start is `NATIVE_TAIL_FROM=4` by default; valid range 2–6. The stripe limit must exceed twice the halo. Smaller limits reduce peak memory but add repeated convolution work, copying and dispatches. The implementation rejects unsupported temporal kernel shapes. The existing separate latent-ownership crop (`NATIVE_TRIM`) is not required; timing comparisons use trim off.

## Benchmark protocol

Same authorized 750-frame latent, model revision, stereo output, two 383/16 latent windows, native-direct spectrum head, 8 OpenMP workers, FP32 convolution, one CPU-only Xeon Platinum 8573C guest. Every independent process measures the decoder including lazy prep time; maxrss is child process high-water RSS. Guest aggregate steal and accounted child CPU-equivalents accompany all wall times. Measurements on the shared VM vary with contention. A comparison across different contention levels does not establish a speedup.

Run:
```sh
# Native decoder built as documented in ace-music/native/README.md.
tools/run.sh A ./native-fast "$MODEL" "$IDX" "$LATENT" 750 383 0 4 off /tmp/ace-memory
tools/run.sh B ./native-fast "$MODEL" "$IDX" "$LATENT" 750 383 512 4 off /tmp/ace-memory
tools/run.sh C ./native-fast "$MODEL" "$IDX" "$LATENT" 750 383 0 4 parallel /tmp/ace-memory
tools/run.sh D ./native-fast "$MODEL" "$IDX" "$LATENT" 750 383 1024 2 parallel /tmp/ace-memory
cmp /tmp/ace-memory/A.f32 /tmp/ace-memory/D.f32
python3 tools/quality.py /tmp/ace-memory/A.f32 /tmp/ace-memory/D.f32 --partition 383 16
```

Model-free leaf checks:
```sh
g++ -O2 -march=native -fopenmp ../../native/test_compact.cpp -o /tmp/test-compact
/tmp/test-compact
python3 tools/bounds_test.py
```

PCM16 quantization and error reporting match the prior experiment. The reference is the same FP32 native-direct route at 383/16, not a separately sampled song. Bitwise equality for this latent is numerical evidence, not a broad guarantee for every backend, layout or architecture.
