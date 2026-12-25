# VAE native-fast worker sweep (2026-12-25)

Same fixed existing latent, same FP32-weight/oneDNN native-fast decoder and
model file across worker settings. CPU-only. Each observation is a fresh
process with its own decoder setup; the process wall includes startup, output
write and decoder prepare. OMP_DYNAMIC=FALSE, OMP_PROC_BIND=FALSE,
OPENBLAS_NUM_THREADS=1; process affinity 0–8. Cooperative VM lock serializes
all inference tests run by our own agents, not external load. Guest metrics
are the difference of /proc/stat counters over the complete subprocess, not
physical resource allocation or hardware traffic.

![VAE scaling](../../figures/vae-vm-scaling.svg)

| Audio latent | Workers | Process wall s | Median s | Guest aggregate steal % |
|---|---:|---|---:|---|
| 8 s / T200, 200-frame tile | 4 | 29.138, 23.467 | 26.303 | 3.45, 3.67 |
| 8 s / T200, 200-frame tile | 6 | 23.373, 23.308 | 23.341 | 5.00, 4.39 |
| 8 s / T200, 200-frame tile | 8 | 19.061, 21.193 | **20.127** | 7.61, 11.25 |
| 30 s / T750, 128/16 tiles | 8 | 88.583 | **88.583** | 7.98 |
| 30 s / T750, 128/16 tiles | 6 | 107.944 | 107.944 | 5.10 |

8 workers beat 6 for both 8 s (1.16× median) and 30 s (1.22× single comparison).
8 s 4→8 is 1.31× median. More workers consume more aggregate accounted CPU
seconds: 8 s 4/6/8 means 89.76 / 115.15 / 127.13 CPU-s; 30 s 6 vs8
509.54 / 565.57 CPU-s. Therefore 8 workers favor latency rather than CPU
efficiency. Guest steal was higher for 8 workers, but the work completed
faster; this is an association, not evidence that steal improves performance.
4-, 6-, and 8-worker tests differ in host scheduling, and only two repeats
per 8 s condition/one per 30 s condition were performed.

All six output float PCM arrays at T200 are byte-identical; the two T750
arrays are byte-identical. No LM sampling/DiT generation; only decoding the
existing authorized latent. Files with model weights, latent inputs and
output waveforms are not committed.

See [raw verified hashes](results/hashes.txt), [30 s hashes](results/hashes-long.txt),
[aggregated numeric CSV](results/summary.csv), and individual logs/monitor
JSON beside them. Reproduce after building the repo's native-fast decoder:

```sh
bash run_vae.sh "$NATIVE_FAST" "$VAE_GGUF" "$VAE_IDX" "$EXISTING_200_FRAME_LATENT" /tmp/vae-8s-check 200
bash run_vae.sh "$NATIVE_FAST" "$VAE_GGUF" "$VAE_IDX" "$EXISTING_750_FRAME_LATENT" /tmp/vae-30s-check 750
python3 summary.py
python3 plot.py
```

The final two commands reproduce the checked-in dataset/plot, not newly
generated data. Use the [shared monitor](../monitor.py) for new runs.
