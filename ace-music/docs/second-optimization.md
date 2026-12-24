# Second-stage VAE optimization — 2026-12-25 JST

Only the decoder is timed here. Baseline and optimized decoders consume the same serialized latent and same decoder weight file. Eight workers on the same cloud VM; sequential tests, not a controlled multi-run distribution. The numerical checks quantize output to PCM16 with upstream convention, without fitting a time lag or gain.

## Two independent approaches

1. Native graph: remove all GGML graph dispatch, use explicit NHWC tensors with oneDNN convolution, statically prepack weights, fuse phase gather with residual, process stereo sequentially, and fuse Snake in place. Strict decoder first pass 34.410 s, warm 33.376 s. Native-fast additionally uses glibc libmvec vector sine and first-write buffers: first pass 25.021 s, warm 21.040 s. Peak 3.414 GiB. Cold vs cold (original full window including load, 83.50 s) ~3.34×; warm decoder-only vs original 80.31 s ~3.82×. The gains bundle multiple optimizations; cannot isolate graph overhead from this experiment.
2. Custom SIMD overlay: FP32 AVX-512 FMA V1 43.471 s; BF16 V1 51.360 s (43.59 dB SNR); FP32 V2 direct 7×7 output head and K192 39.258 s, 42.481 s including load. Old output head left+right 8.504 s, new 0.772 s (~11×). V1 and both V2 FP32 PCM files were byte-identical. K0 V2 46.848 s; single trial, so K-block attribution requires repeats. Keep FP32 default.

30 s native-fast: 7 windows of 128 frames, overlap 16, 896 frame evaluations, 750 output latent frames. 92.582 s including setup, 92.594 s wall; 2,817,784 KiB peak RSS. Reference same windows and latent using SGEMM 279.761 s. PCM16 SNR 96.037 dB; RMSE 0.082968 LSB; maximum 1; 19,825 / 2,880,000 scalar samples differ. Seam bands ±20ms: 96.878 dB, max 1. This compares to the original windowed decoder, not an uninterrupted 750-frame ground truth.

Detailed raw logs: [native](../native/results), [SIMD](../simd/results). Native and native-fast built successfully; SIMD overlay, unit checks and full decoder verified.

## Next
- Integrate native-fast into the end-to-end streaming pipeline and measure real total time/RSS; ensure weights and memory are released between LM, DiT and VAE.
- Repeat cold/warm tests and multiple input latents; test scheduling/threads and window-size tradeoffs. Baseline 30s and 8s results were different windows and cannot be directly extrapolated.
- Profile late spectrogram blocks (streams 5/6 ~52% dense FLOPs); small-output direct convolution and fusion are candidates, but custom SIMD kernel is not automatically faster than oneDNN JIT. Measure separately.
- Audit portability and CLI/input validation before treating as production code.
