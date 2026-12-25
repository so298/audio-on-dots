# Compact KV: additional long real-context check

This extends the exact FP16-storage-only experiment in
[README-kv-half.md](README-kv-half.md), using the already generated
90-second-request original fixture (89.24 s / 2,231 existing music
codes) from the end-to-end evaluation. No additional music generation
or new sampling was performed.

The pinned upstream tokenizer and existing `lm-native/fixture.cpp`
builder reconstruct the ordinary music-stage prefix from the same
request and existing plan. It had exactly 234 normal prefix tokens;
adding the 2,231 held-out existing code IDs yields 2,465 tokens.
The diagnostic prefills the first 2,048 (prefix plus 1,814 codes,
approximately 72.56 s of existing musical context), then replays the
next 128 existing codes. Both modes use the same **native** target,
not GGML target logits, and share the same packed V1 model in one
process with independent caches. The two modes differ only in KV
storage representation; eight workers pinned to CPUs 0–7, no dynamic
projection scheduling. AB/BA orders alternate at each forward.

## Actual paired result

| Quantity | Original FP32 cache | Exact FP16 storage |
|---|---:|---:|
| 128 forward wall total | 8.3609 s | 8.1836 s |
| Process CPU during forwards | 64.6720 CPU-s | 64.0135 CPU-s |
| Observed rate | 15.309 tok/s | 15.641 tok/s |
| Per-token wall p50 | 51.745 ms | 51.583 ms |
| Per-token wall p95 | 128.733 ms | 144.565 ms |
| Per-token CPU p50 | 414.669 ms | 413.751 ms |
| Logical KV at 2,048-token prefix | 64 MiB | 32 MiB |
| Logical KV at final 2,176-token context | 68 MiB | 34 MiB |

The observed wall-rate improvement is 1.022× and CPU speedup 1.010×;
within-pair median ratios 1.013× wall and 1.005× CPU. This is a very
small throughput effect, and tail time was somewhat worse. The
strong conclusion, repeated at a realistic longer context, is the
exact 50% logical KV storage reduction. The shared guest steal was
6.83%; the whole diagnostic took 62.939 s. The paired RSS
2,604,436 KiB includes **both** representations and is not an isolated
candidate RSS estimate.

All comparisons were byte-identical:
- 21,004,321 prefill head and hidden-tap values.
- 4,198,528 actual forced continuation logits.
- 48,070,656 examined KV/GDN values after exact FP16→FP32 conversion.

The prefill measurements (first packed-cache construction 25.050 s
versus second warm model 20.177 s) are **not** a matched prefill
speed comparison; do not interpret the difference as a cache gain.

## Reproduction

Generate a private diagnostic fixture using the already existing
normal tokenizer/fixture builder and a locally available prior
90s replay request. The request contains the original caption,
generated plan and existing music codes, but is not part of this
repository checkpoint. The original request and previous result
are diagnostic inputs, not outputs to redistribute.

```sh
# Build/use the existing fixture builder and paired-kv executable
# documented in lm-native and README-kv-half.md.
./fixture "$MODEL" "$ORIGINAL_REQUEST" "$EXISTING_90S_RESULT" "$PRIVATE_IDS"
env -u LM_PROJECTION_SCHEDULE -u OMP_SCHEDULE -u LM_COMPACT_KV \
  OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 \
  LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 \
  LM_STREAM_TILE8=1 LM_STREAM=1 \
  taskset -c 0-7 python ../../../profiles/vm-scaling/lm/monitor.py paired-kv-p2048 results/paired-kv-p2048 -- \
  ./paired-kv "$MODEL" "$INDEX" "$PRIVATE_IDS" 2048 128 1 0
python summarize_kv_long.py
```

The result log contains offsets, numerical timing and equality
counts only. No raw IDs, prompt, lyrics, plan, logits, state tensors,
weights or audio are published. ACE Music https://acemusic.ai; model
weights are governed separately by their Community License.
