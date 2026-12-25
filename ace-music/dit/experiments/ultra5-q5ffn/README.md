# Native DiT phase5: extend fused FFN producer to Q5 down projection

Previously the exact fused gate/up -> SwiGLU -> quantization path applied
to the Q6_K down projection (11 of the 24 backbone layers). The other
13 use Q5_K down projection. Their gate/up matrices are Q5_K, but the
old path materializes an entire S × 6144 FP32 SwiGLU result, then
re-reads it to quantize. At S930 this intermediate is 22,855,680 bytes
per backbone layer; 13 layers write and re-read 594 MB per velocity
(logical traffic; some remains cache resident, not measured DRAM bytes).

`DIT_FFN_Q5_FUSE=1` extends the existing optional fused path:
gate/up panel kernel, same vector SiLU and multiply, one worker-owned
256-channel block per row, immediate Q8_K quantization into existing
K-block-major Q8Rows. Each worker owns disjoint output blocks / token
tiles. Last tile explicitly zeroes every padded Q8 row to AT=ceil(T/48)*48.
Then use the unchanged Q5 panel GEMM. With TURN=1, reuse existing AP16
producer and Q5 token-lane GEMM. No changed model precision or operation
order. No raw latent/audio generated or distributed. Requires
`DIT_FFN_FUSE=1` and eligible matching Q5 gate/up + Q5/Q6 down shapes.
Very short Q5-down sequences T<4 retain non-fused path.

Phase4 optional producer/allocator improvements are included. For any
comparison toggle one flag, hold all other switches identical.

## Reproduce

Build with `bash build.sh` (GCC14.2, -O3 -march=native, AVX512F/BW/VNNI/BF16,
OpenMP). Each compile acquires shared lock individually. Use already
available release Q5_K_M GGUF/index, existing latent fixture and
lock-aware monitor.py. `run-q5ffn.sh` runs:
- isolated actual layer10 (Q5 down), layer0 (Q6 down) paired 930-token
  FFN baseline and fused code, alternating call order 7 repetitions;
- 49-token 2-thread tail/padding check on actual matrices;
- complete T750/P166/L12 diagnostic velocity and text tower NaN poison
  exactness audit against phase4 reference hash at time0.55.
Synthetic finite activations only for isolated diagnostics.

`run-velocity.sh` can run same compiled binary with and without
DIT_FFN_Q5_FUSE; SHA256 over full output arrays checks exactness.
No Q5 precision changes, no approximate math or sampling. Reports
wall and CPU time, cold setup, peak RSS and guest virtual CPU steal.
Retain prior flags/default unless robust paired warmed velocity
measurement supports this candidate.

License: existing project MIT, GGML-derived compatible math retains
upstream MIT attribution and LICENSE-ggml.

## Results

Actual model matrices, alternating paired calls, repeat0 omitted,
exact output comparison on every call:

| Layer / T | Down precision | Baseline CPU | Fused CPU | Paired CPU ratio | Paired wall ratio |
|---|---|---:|---:|---:|---:|
| 10 /930 | Q5_K | 450.52ms | 394.41ms | 1.123× | 1.261× |
| 0 /930 | Q6_K | 692.62ms | 611.91ms | 1.161× | 1.209× |
| 10 /49 | Q5_K | 14.68ms | 12.31ms | 1.241× | 1.052× |
| 0 /49 | Q6_K | 19.45ms | 16.62ms | 1.002× | 0.961× |

930-token paired CPU data with VM steal 11.72%, 49-token data 2.47%.
Both precisions/tail are exact. The Q6 rows reproduce the previous
fused producer for comparison, not new Q6 optimizations.

Full fixed diagnostic T750/P166/L12, two velocity calls and text
encoders with phase4 write-first NaN poison: all three SHA256 hashes
match the prior strict reference. `results/q5ffn-poison-hash.json`.

Within the same model and warm packed layouts (phase4 graph all-on),
four rotating pairs with Q5 extension off/on: all eight outputs exact.
Median matrix wall 3.072→2.908s; velocity wall medians 4.388→4.245s,
CPU medians 30.904→29.031s. Paired median CPU speed ratio1.030×,
wall0.970×; process guest steal8.04%. Thus modest (~3% paired CPU)
whole-stage reduction is consistent with the local FFN benefit, but
wall-time improvement is not established. Phase4 graph ablation in
same binary gives 1.005× CPU/0.988× wall (neutral).

Do not select this phase's custom F32 allocator for speed: its earlier
guarded default-construction implementation was found slower in a
separate allocator-only audit. The narrower strict5 continuation ports
only this exact Q5 FFN producer onto phase3's original std::vector
runtime. The source here is the measured exploratory version.
