# Benchmark protocol

Same generated 8-second / 200-frame / 128-channel F32 latent (outside Git) with same decoder weights and 8 threads. Compare against the full-200-window native reference WAV. Report wall time, decoder-only time, max RSS, duration and SNR (linear PCM aligned sample comparison), RMS/max absolute error. Record CPU contention and warm/cold state; do not extrapolate from unaligned or mismatched test conditions. Longer generation: 30 s, 15 DiT steps, loop depth 2, Q5_K_M, tile128 overlap16. Logs contain real measured results.
