# Benchmark protocol

Same generated 8-second / 200-frame / 128-channel F32 latent (outside Git) with same decoder weights and 8 threads. Compare against the full-200-window native reference WAV. Report wall time, decoder-only time, max RSS, duration and SNR (linear PCM aligned sample comparison), RMS/max absolute error. Record CPU contention and warm/cold state; do not extrapolate from unaligned or mismatched test conditions. Longer generation: 30 s, 15 DiT steps, loop depth 2, Q5_K_M, tile128 overlap16. Logs contain real measured results.

## Full 30-second run

- [Original GGML + SGEMM VAE log](specialized-30s-15steps.log): 503.064 s wall, 30 s completed audio.
- [Native VAE bridge log](e2e-30s-native-vae.log): 288.919 s measured wall, complete LM/DiT/VAE pipeline, matching latent hash and PCM16 comparison.
- [Stage breakdown and reproduction](../docs/architecture.md#54-30秒のe2e推論時間実測) (same request and seeds; different run times on the VM, no claim of a controlled LM/DiT speedup).
