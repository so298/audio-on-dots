# LM optimization sprint (Astra ultra): exact Q5_K_M, single-token CPU replay

Goal: **1.5× more throughput** than the already-optimized native LM (prior
mean 17.204 tok/s; target ≥25.806 tok/s) without changing model weights,
reducing weight precision, batching the known future inputs, or skipping
vocabulary outputs. Prior GGML reference mean was 16.826 tok/s.

This is an **experimental standalone fork** of the preceding native LM,
not a recommended production replacement. All trials used an existing,
authorized teacher-forcing fixture; no new sampling, music generation,
model download or audio was performed. Results report model forward
performance, not song quality or end-to-end generation.

## Reproduce

Requires Linux x86-64, GCC 14-class compiler, OpenMP, glibc/libmvec,
AVX-512BW/VL/VNNI/BF16, BMI2, F16C/FMA and VBMI (for the optional tight
bitstream kernel). ACE Music https://acemusic.ai. The model checkpoint has
its separate [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
Model weights and fixtures are not distributed. Upstream code attribution
and MIT/Apache-2.0 notices are under `notices/`.

```sh
make -f Makefile.ultra all
python3 inspect.py "$MODEL" > model.idx
# The fixture must contain the same already-saved prefix/codes. No sampling in this tool.
EXPERIMENT_FLAGS='' ./replay_ultra.sh "$MODEL" model.idx "$FIXTURE" /tmp/lm-old
EXPERIMENT_FLAGS='LM_POOL=1' ./replay_ultra.sh "$MODEL" model.idx "$FIXTURE" /tmp/lm-pool
python3 compare_ultra.py /tmp/lm-old/logits.f32 /tmp/lm-pool/logits.f32 \
  --native-reference /tmp/lm-old/logits.f32
# 1.5 GiB synthetic read bandwidth only:
flock /tmp/ace-bench.lock env OMP_NUM_THREADS=8 OMP_PROC_BIND=true ./bandwidth-ultra
# Actual model projection-weight scan, then actual quantized GEMV kernels:
flock /tmp/ace-bench.lock env OMP_NUM_THREADS=8 LM_NOZERO=1 ./stream-ultra "$MODEL" model.idx
```

Every timed build/run in this sprint held the same `flock` as the parallel
DiT optimization agent. This eliminates contention from our own heavy
benchmarks, not external VM/host load. No lower-precision model was used.
For a quick exactness smoke, `STEPS=128` and environment flags below.
All evaluations have 32,801 rows ([248044,280845)), 234-token prefill and
separate one-token decode calls. Do not batch the 749 known teacher-forced
tokens into prefill and report that as autoregressive throughput.

## New exact kernels and experimental paths

| Option | Technical experiment |
|---|---|
| `LM_BITS=1` | Pack exact unsigned q5/q6 values as 40-/48-byte groups of 64 weights; `VPERMB`+ `VPMULTISHIFTQB` expands directly to VNNI bytes. Same integer scales/mins and per-block FP32 reduction. |
| `LM_MASK=1` | Compress high bitplanes into 64-bit K-register masks; one masked add per high bit, two output groups reuse packed low nibbles. |
| `LM_U8=1` | Expanded-to-uint8 exact weights instead of bit extraction for compute-vs-memory diagnostic only. This implementation retains the packed copy, raising RSS. |
| `LM_WIDE_ROWS=2/4` | Simultaneously evaluate 32/64 output channels, share activation dword broadcast across independent 16-lane VNNI accumulators. Single-token path only. |
| `LM_DIRECT=1` | Stream original compressed GGUF blocks in the matrix-vector decode path; 512-bit unpack handles 64 values/DPBUSD. Faster vector partial reduction has changed rounding order, so opt in only. |
| `LM_DIRECT=1 LM_DIRECT_EXACT=1` | Same raw GGUF layout, integer-group horizontal sums and FP32 block FMA order exactly match prior packed output on the tested fixture. |
| `LM_HUGE=1` | Aligned mmap and MADV_HUGEPAGE for large packed arrays; actual success validated using `/proc/self/smaps_rollup`, not just successful syscall. |
| `LM_POOL=1` | Fixed eight-worker SPSC task dispatch instead of repeated OpenMP teams on single-token paths. Calling thread participates. Workers sleep via futex when idle; no ninth compute worker. |
| `LM_VEC_QUANT=1` | AVX-512 absolute-max Q8_K scale selection, explicitly selecting first maximum to preserve ties. |
| `LM_FUSED_GDN=1` | Register-retained 8 × 16 FP32 decayed-state vectors per recurrent row, no intermediate writeback/read of the decayed state; same FMA order. |
| `LM_VEC_ELEM=1` | SoA GDN four-tap channels and libmvec sigmoid/SiLU, optionally vectorized nonlinearity. **Not bit identical**, as transcendental evaluation/reassociation can shift last bits and then quantization thresholds. |
| `LM_POOL_PIN=1`, `LM_PREFETCH=1` | Optional worker affinity and first-line prefetch of next original packed tile block (the latter for wide Q5). |

All switches are local to the process. Default behavior of this experimental
binary intentionally retains previous packed path when all new switches
are unset. The prior native production code should not be replaced unless
a repeated long comparison actually demonstrates improvement.

## Hot path diagnostic

VM: Intel Xeon Platinum 8573C, 9 vCPUs exposed, deliberately 8 compute
threads, no AMX CPU flag. 24 physical layers visited 32 times. Weight row
count including tied music head:

- model-format bytes read per one complete token: **1,342,331,024**
  (Q5_K 1,136,132,096; Q6_K 203,053,200; small BF16 3,145,728);
- old packed projection bytes measured by scan: **1,392,786,944**; the
  projection benchmark excludes those small BF16 matrices and accounts for
  **1,339,185,296** release-format bytes;
- synthetic 1.5 GiB contiguous read measured 50.7–56.8 GB/s;
- old packed arrays visited matrix by matrix, actual numeric kernels:
  **26.7–27.4 GB/s** release-format useful bytes in two warmed passes;
  same allocations with simple AVX512 loads/checksum (no GEMV):
  **44.6–48.0 GB/s** in two best passes, one slower 21.9 GB/s outlier;
- target 25.8 tok/s requires 34.6 GB/s even ignoring all non-GEMV work.
  If attention, GDN, sampling-independent housekeeping and barriers cost
  roughly 5 ms/token, allowable GEMV wall time is 33.75 ms, which requires
  approximately **41.3 GB/s** through the packed arrays. This is close to
  the best matrix-by-matrix **scan without computation**.

The projection timer includes dispatch, activation quantization and output
allocation, not microkernel hardware cycles alone. It constitutes roughly
85–90% of the prior entire-run timing. The observed bandwidth gap suggests
unpacking, effective cache/bandwidth utilization and blockwise work or
dispatch are important. I-cache pressure is a theoretical cost of
aggressively unrolled templates; **no hardware instruction-cache counters
are available**, so I do not claim to have measured misses or isolated
their contribution. The physical memory limits and integer compute are
both relevant. Huge pages were confirmed at 1,189,888 KiB in the full
short-run LM, but did not solve the observed gap.

## Short screening (128 forced steps, sequential locked runs)

Do not rank single runs strongly: VM host variation was substantial
(old path across different trial groups 13.644–17.491 tok/s).
All raw results in `ultra-results/`.

| Variant | 128-step decode tok/s | Outcome |
|---|---:|---|
| Prior layout ABBA control | 15.634, 17.491 | baseline screen |
| Tight VBMI bitstream | 16.460, 16.107 | no repeatable winner |
| Prior layout interleaved with mask/U8 | 13.644 | noisy control |
| Mask bitplanes | 15.112, 15.919 | similar range |
| Exact expanded U8 | 10.775 | slower, higher RSS |
| Prior dispatch controls | 16.828, 14.047 | baseline screen |
| Persistent worker-only | 16.654 | plausible modest gain; selected for long paired check |
| Worker + vector SiLU/quant + fused GDN | 14.208 | slower, changed last-bit output |
| Same + actual huge pages | 16.218 | no clear gain |
| Wide 32/64 output rows | 14.924, 16.230 | no clear gain |
| Direct GGUF fast / exact reduction | 15.058 / 12.855 | no gain |
| Combined worker pin/huge/width/prefetch/quant/fused GDN | 13.863 | slower |
| Combined worker pin/huge/quant/fused GDN | 13.393 | slower |
| Final short baseline control | 15.944 | baseline screen |

All 129-evaluation logit arrays for tight bitstream, mask bitplanes,
expanded U8, wide rows, raw exact reduction, worker-only and both
exact-combined variants were **byte-identical** to the prior native
short replay. See `short-output-identities.txt`. Vector libm nonlinearity
and direct fast partial-reduction variants have separate output hashes.
Numerical comparisons against GGML and prior native are in the
aggregated metrics, not raw logits.

## Long paired result

Decisive comparison held the actual prior native executable as A and
worker-only candidate as B, without any of the other new experimental
flags. Both used same input, 8 threads, no batching, identical head. Order A B
B A with a lock for each run. Step percentiles exclude logit file write;
decode seconds/tok/s include writing the full output head as in earlier
matched benchmark.

| Trial | Prefill s | Decode s (749 steps) | tok/s | p50 forward ms | p95 forward ms | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|
| old-A | 2.154 | 44.280 | 16.915 | 55.53 | 74.52 | 2.051 |
| pool-A | 2.142 | 45.871 | 16.328 | 56.97 | 80.90 | 2.050 |
| pool-B | 3.342 | 47.794 | 15.672 | 58.56 | 93.43 | 2.050 |
| old-B | 2.508 | 44.795 | 16.721 | 55.84 | 79.46 | 2.051 |

Mean prior native **16.818 tok/s**; mean experimental persistent worker
**16.000 tok/s**; ratio **0.951× (−4.86%)**. The 1.5× goal was not reached.
This candidate is not an upgrade. Preserve the prior production default.
The original prior native long replay mean was 17.204 tok/s and GGML
16.826 tok/s, so this rerun's baseline is close to GGML and slightly below
the earlier native average; host load variation is visible in small
differences even across baseline repetitions.

All 4 × 750 evaluated logit arrays (750 = prefix result + 749 forced steps)
were byte-identical (SHA-256 in `long-summary.json`). The new baseline
also byte-matched the earlier native 750-evaluation result. Thus the
persistent worker path preserved the earlier native model output exactly
on this sequence; prior native is still not bit-identical to GGML.
Independent reference comparison against saved GGML logits follows in
`long-accuracy.json`. No sampled song was generated.

Full per-step timings in `step-{old-A,pool-A,pool-B,old-B}.txt` (CSV text);
raw runs in `long-*.txt`; aggregate in `long-summary.json`. To reproduce
ABBA with the original native executable and new `replay-ultra`, use
`long_abba.sh` from a **new empty working dir**. These are one fixture and
two runs per condition, not a universal hardware speed ranking.


## Conclusions

Even if a small throughput gain exists, the 1.5× objective requires much
closer-to-streaming-scan projection performance. Keeping Q5_K_M weights and
single-token decode, the tested layout/kernel alternatives constrain the
likely opportunities. Distributing a regression or quietly lowering the
weight precision would not satisfy the task. Batched serving, a different
hardware vector/tile architecture, or explicitly authorized precision
tradeoffs are different workloads and must not be substituted for this
same-precision single-sequence measurement.
