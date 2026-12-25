# Native DiT strict5: minimal exact Q5 FFN fusion port

This production-candidate snapshot is intentionally narrow: the phase3
native std::vector<float> runtime, exact SIMD weight packing option,
and the phase5 extension of gate/up -> SwiGLU -> Q8_K producer to Q5_K
down-projection. No phase4 custom float allocator, graph experiments,
new quantization or changed solver. The original phase2 and strict native
sources remain independent fallbacks. This snapshot is immutable for
application integration.

13 of 24 backbone layers have Q5_K down projection, 11 Q6_K down.
The existing Q6 path stays unchanged. When enabled, Q5 down now takes
the directly generated K-block-major Q8 rows rather than materializing
the full FP32 SwiGLU result and quantizing separately. Same exact
per-output q5 block arithmetic, scale/min correction, Q8_K quantization,
FP32 SiLU/multiply, Q5 GEMM reduction. Explicit zero padding, short
T<4 fallback. The improvement was first tested in the phase5
exploratory source (actual S930 layer10 CPU paired1.123×; whole
velocity CPU1.030×). This port avoids exploratory allocator overhead.

## Verified candidate configuration

x86-64 Linux, GCC14.2, AVX512/VNNI/BF16, 8 VM workers:
```sh
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1
export DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1
export DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1
export DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2
export DIT_WEIGHT_PACK=1 DIT_FFN_Q5_FUSE=1
unset DIT_DIRECT_QPACK DIT_SCAN_PAIR DIT_TURN_ACC DIT_TURN_M DIT_TURN_KBLOCK
unset DIT_ATTN_HEADGROUP DIT_GDN_FUSE DIT_GDN_REVERSE
```
No other tuning flags are needed. BF16 and Q8_K behavior remain original
strict semantics. No fast-math flags. Native model use remains sequential.

## Reproduce and exactness

```sh
bash build.sh
# Set MODEL, IDX, LATENT, MONITOR to authorized existing inputs and
# included monitor.py. Index can be generated with python inspect.py MODEL.
bash run-strict5.sh
```
Each compile/trial acquires shared benchmark lock individually. The
first fresh process checks SHA256 of prompt, lyric and complete FP32
velocity to previous reference on T750/P166/L12/S930 at fixed flow
time0.55. Then one warmed pack set supports alternating four timed
Q5-fusion A/B pairs, full velocity memcmp per call. This is a fixed
diagnostic, not sampling/music generation. No raw arrays or weights
distributed.

Initial full diagnostic exact all three hashes (three calls):
cold11.032s including lazy packing; warm 3.745/3.616s, CPU25.818/25.484s;
peak3.537 GiB, guest steal13.90%. Cold setup heavily shared-VM affected,
not a matched cold speed claim. The source and flags are suitable for
separate actual application bridge validation; diagnostic parity alone
does not certify all solver paths. See phase5 paired benchmarks and
actual application integration records.

License: existing project MIT; GGML-derived compatible math retains
source attribution and LICENSE-ggml.

## Same warmed-model strict port result

Four alternating pairs at fixed inputs, all eight complete velocity
outputs byte-exact, guest steal6.11%. Unlike the exploratory phase5
allocator version, this clean strict runtime does not show a robust
Q5 speedup:

| Mode | Warm wall median | CPU median | Matrix wall median |
|---|---:|---:|---:|
| Q5 fusion off | 3.442s | 24.378s | 2.384s |
| Q5 fusion on | 3.588s | 24.366s | 2.453s |

Paired median CPU ratio1.005×, wall0.966×. Local actual-layer CPU
improvement did not translate to a robust full clean graph improvement.
The earlier exploratory CPU1.030× likely includes avoided allocation
overhead; this is an inference, not a causal proof. Keep Q5 fusion
optional. A true same-condition AB3 application replay can determine
whether the compound tuned+SIMD pack+Q5 variant is beneficial relative
to the previous deployed all-on backend. Do not describe this isolated
A/B as positive or force the flag as a speed default.
