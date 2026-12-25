# Native CPU VAE decoder for ACE-Music-V1-Flash

A complete C++ inference path for the existing Flash spectral decoder, reading the release F32 GGUF as **storage only**. There are no GGML headers, libraries, graph nodes or runtime callbacks. The file layout and reference math correspond to [acemusic.cpp at 53bc029](https://github.com/ServeurpersoCom/acemusic.cpp/blob/53bc029db12cd8568658e71c077afa3a62274df2/src/audio-decoder.h).

## Build & run

Requires C++17 (GCC with `_Float16`), OpenMP, oneDNN 3.7 development files (runtime tested: Debian 3.7.2), and Python 3 for metadata. Baseline invocations use float32 convolution and activation, **not** automatic BF16/INT8. Use the same VM and ISA flags for performance comparisons.

```sh
make                                         # system libdnnl-dev installed
# or, if only oneDNN runtime is installed, extract its matching development headers:
# make DNNL_INCLUDE=deps/usr/include DNNL_LIB='-Wl,-l:libdnnl.so.3.7'
python3 index_gguf.py "$MODEL" > model.idx  # always regenerate for this exact model!
OMP_NUM_THREADS=8 ./native "$MODEL" model.idx input.latent.f32 output.planar.f32 200 2
python3 compare.py reference.wav output.planar.f32
```

`input.latent.f32` = contiguous little-endian float32 `[latent_time,128]`. Output is planar `[2,latent_time*1920]` float32 at 48 kHz. Optional arguments truncate to the first N frames and set repeat count. Runs in one process: first pass includes JIT/weight preparation; repeated passes reuse primitives/weights. For a timing breakdown by block use `PROFILE_OPS=1`. Do not compare a 4-frame decode to the first 4 frames of a 200-frame decode: convolution padding gives different boundary conditions. NumPy is required only for compare.py, which quantizes just like the upstream PCM16 writer and checks identical length/channels; no lag alignment or gain adjustment.

## Graph and optimization

- The loader mmaps the float32 release weights. Each learned kernel is rounded to FP16 and expanded to FP32 once to match GGML's weight staging. oneDNN is asked for its preferred compiled weight layout, which is filled by reorder and retained for both stereo branches. oneDNN still schedules/threads individual convolutions, but every graph edge/shape/operation is explicit in this C++ program. We did **not** write the AVX-512 convolution microkernel from scratch.
- Activations stay NHWC across all 2-D convolutions, starting from a time-major latent. The bottleneck reshape explicitly maps the release channel index `c*8 + f`. Ordinary convolutions use FP32 oneDNN direct convolutions (BRGEMM on this machine), including bias where present. No global im2col buffer or repeated planar conversion.
- First residual block precedes stereo split. Each ear traverses the same seven blocks and reuses the same prepared weights. Decoding stereo serially saves transient memory. Snake, `x + sin(alpha*x)^2 * inverse_beta`, is one in-place loop instead of five tensor-producing ops.
- For a transposed convolution, weights are stored as ordinary convolutions with one output channel group per stride phase; here the memory order is `[phase_t,phase_f,oc]`. A single loop gathers the cropped phase (even-stride alignment), reads nearest-upsampled skip values **without materializing that upsample**, and adds them. The projection bias and transposed-conv bias are merged. A final tiny reorder yields frequency-fast real/imag planes for the existing CPU inverse STFT.
- Activation and weight arithmetic are not bit-for-bit: blocking, FMA and accumulation order differ from GGML. Report empirically checked waveform errors rather than assuming identical output.

## Measured full-window results

Same 200-frame latent (8.00 audio seconds), CPU-only, eight workers, waveform reference `decode-200.wav`. One VM run, not a cross-song average. Times are **decoder only**, not LM or DiT speedups.

| Decoder | Time | Peak process RSS | PCM16 SNR vs reference | Max error |
|---|---:|---:|---:|---:|
| GGML direct (upstream op) | 80.310 s, 83.501 s incl. load | 3.684 GiB | reference | 0 |
| GGML + blocked OpenBLAS SGEMM | 53.003 s, 56.446 s incl. load | 3.726 GiB | 101.25 dB | 1 LSB |
| Explicit NHWC + strict oneDNN, first pass | **34.410 s** incl. 1.215 s lazy JIT/prepack | 3.415 GiB across both passes | see warm | — |
| Same native decoder, warm weights/primitives | **33.376 s** | same process | **97.24 dB** | **1 LSB** |
| Native-fast: same FP32 oneDNN, vector Snake + first-write activation buffers, first pass | **25.021 s** incl. 1.623 s lazy preparation | 3.414 GiB across both passes | see warm | — |
| Native-fast, warm weights/primitives | **21.040 s** | same process | **97.25 dB** | **1 LSB** |

The CLI writes the final pass, so the stated numerical error was evaluated on the warm pass. Its 384,000 stereo sample pairs were aligned without delay or gain fitting. RMSE was 0.08264 PCM16 counts. See `results/strict-200.txt` and `results/strict-200-profile.txt`. On this input, the fastest full-window warm path still takes 21.04 s for 8 s audio (2.63× real-time duration). See `results/fast-200.txt`. The convolution timing category includes each layer’s destination allocation/first-touch and oneDNN execution; it is not microkernel-only. Time inside/outside convolution fell from 25.66/7.71 s scalar warm to 18.74/2.30 s vector + first-write warm. The two optimizations were measured together. Speedup bundles kernel, layout, scheduling, and memory changes; it does not measure GGML graph-planning overhead in isolation.

### 30-second windowed verification

Same 750-frame generated latent as the earlier 30 s synthesis, **chunk 128/overlap 16 in both decoders**. Native-fast: **92.582 s** first pass incl. 0.760 s prep (92.594 s process wall), vs 279.761 s previously, **3.02×** faster; 2,817,784 KiB (2.687 GiB) peak native RSS, **3.09 s compute per second of audio**. A complete LM+DiT+VAE rerun was not performed.

Both WAV/PCM streams contain 1,440,000 stereo sample pairs, 48 kHz. The optimized output differs by at most 1 PCM16 count, RMSE 0.08297 LSB, SNR **96.04 dB** (19,825 of 2,880,000 scalar samples differ). At six join boundaries (4.80, 9.28, 13.76, 18.24, 22.72, 27.20 seconds), ±20 ms windows have 96.88 dB SNR and the same max 1 LSB against the chunked reference. **This is not a comparison of chunking vs infinite context**, nor a perceptual listening test. The 7 × 128 windows evaluate 896 frames for 750 unique frames. See `results/fast-750.txt` and `results/*-raw.txt`.

## Boundaries

By default the decoder uses **one full window**. To bound intermediate activation memory on longer inputs, set e.g. `NATIVE_CHUNK=128 NATIVE_OVERLAP=32`: the final window is aligned to the latent end, and only each window’s owned samples are copied. No crossfade or independent chunk concatenation. All windows use the same spatial size so weights/oneDNN primitives are reused. Final PCM and source latent still occupy memory proportional to duration. Compare against upstream using the *same* chunk/overlap. `NATIVE_MATH=bf16` optionally permits oneDNN to use lower-precision kernels; it is not the precision used in the reference tests unless explicitly reported, and may fall back to F32. No encoder, LM, DiT, end-to-end generation or non-Flash model support. The metadata index is intended for a trusted, matching release GGUF, not untrusted uploads. High-water RSS includes file-backed mmap pages as well as anonymous weights and intermediate activations.

## Licensing

The small inverse-STFT header in `vendor/` comes from the linked upstream revision, with the MIT notice and ACE-Music Apache 2.0 license bundled; the learned weights and oneDNN are **not included**. Direct-decoder graph semantics were checked against the same upstream. The title references the model, not an affiliation.

The shape-derived count in `graph-cost-200.csv` (regenerate with `python graph_cost.py model.idx 200`) is an estimate of dense FMA work, **not measured hardware FLOPs**. It includes the extra cropped edge groups produced by the phase convolution. At 200 frames, the two stereo streams plus bottleneck evaluate approximately 7.80 TFLOPs. Stream blocks 5 and 6 alone account for 52.4%; this is why the late progressively larger spectrogram matters more than the wide bottleneck. Measured kernel time may rank differently due to memory traffic, small-channel efficiency and JIT choices.

For the exact repeated comparison, `OMP_NUM_THREADS=8 REPS=2 ./benchmark.sh "$MODEL" "$LATENT" "$REFERENCE_WAV" /tmp/native-vae-trial` writes a per-operation log, raw PCM and timing/error summary. No remote content is fetched by the script. The CLI reports process RSS high-water mark (`getrusage`, KiB on Linux); timing starts just before graph execution. The command is decoder-only, not a music-generation benchmark.

Optional `make native-fast` uses an AVX-512F/FMA + glibc-specific vector Snake leaf (16 `sinf` calls per vector via libmvec), writes all activation buffers before reading them, and avoids their redundant pre-zero. Set `NATIVE_BIN="$PWD/native-fast"` when running benchmark.sh. This variant requires AVX-512F; use the default `native` for non-AVX-512 targets. Standalone leaf test: `g++ -O2 -mavx512f -mfma test_snake.cpp -lmvec -o check-snake && ./check-snake`. For a windowed run use `compare.py ref.wav output.f32 --seams 128 16` for additional errors around ownership boundaries.

## Output head and temporal ownership

The default paths above are unchanged. In the AVX-512 `native-fast` build, set
`NATIVE_HEAD=direct` to enable the FP32 2-output spectral correlation; use
`NATIVE_HEAD=onednn` (default) for the reference native leaf. With windowed
Flash decoding only, `NATIVE_TRIM=owned` keeps the original window/seam
schedule but removes downstream time rows that cannot affect the emitted PCM.
`NATIVE_TRIM=off` is the default. Larger `NATIVE_CHUNK` values are a
separate memory/conditioning tradeoff. See
[paired timings, peak RSS and PCM16 error at both old and new seams](../benchmarks/vae-head-and-tiling/README.md).

## Large-window memory control (optional)

The decoder can preserve the exact latent-window partition while limiting late
activation memory. `NATIVE_TAIL_STRIP=N` splits the later time-expanded graph
into balanced strips of at most N STFT rows, with deterministic per-side halo;
it reconstructs one continuous spectrum per original window before inverse STFT.
`NATIVE_TAIL_FROM=4` is the default starting block (allowed 2–6).
`NATIVE_TAIL_STRIP=0` disables the path. No wave stitching is introduced.

`NATIVE_INPLACE_PHASE=parallel` compacts time-stride-one phase outputs in their
own allocation, fusing skip addition with row copies. The `1` mode performs a
parallel add followed by ascending serial compaction; `off` (default) leaves
the disjoint-buffer graph unchanged. These are independent, strict-FP32 options.
See [memory measurements, quality checks, plots and replay commands](../benchmarks/vae-memory/README.md).

## Exact CPU memory/first-touch options

The default graph is unchanged. An optional two-axis exact strip path adds
global-frequency offsets to the activation tiles and preserves the learned
frequency-indexed Snake coefficients. Use NATIVE_FREQ_STRIP=80 with
NATIVE_TAIL_FROM=4 and the existing NATIVE_TAIL_STRIP time-row cap. The exact
owned spectrum is reconstructed before a single inverse STFT.

NATIVE_PACK_DIRECT=1 fills understood oneDNN blocked weight layouts directly,
with matching F16-roundtrip staging; unsupported layouts fall back to reorder.
NATIVE_SHARE_PACKED=1 shares exactly equal packed descriptors across shapes.
NATIVE_DROP_PACKED_WEIGHTS=1 advises fully contained read-only mmap weight
pages after persistent packing. It does not alter the file.

For activation first-touch reuse use a capped NATIVE_POOL_MIB / NATIVE_POOL_TOTAL_MIB
size pool, or NATIVE_ARENA_MIB (optional NATIVE_ARENA_HUGE=1 advises transparent
huge pages on the private anonymous mapping). The arena coalesces free ranges
across differing tensor sizes and falls back to ordinary allocation when full.
Both allocation optimizations are disabled by default. Virtual allocator
budgets are not hard RSS limits.

NATIVE_FINAL_FUSE=2 lets the direct spectral head read the final residual
activation in its original packed phase layout without compaction; mode 1
fuses the residual addition into each tap load. NATIVE_HEAD=direct is required.
Mode 0 is the default. NATIVE_ISTFT_PAR=1 is an optional numerical experiment
(not recommended for speed on the measured workload).

Measured parity, timing, memory, page-fault and guest scheduling comparisons:
[vae-exact-v2](../benchmarks/vae-exact-v2/README.md).
