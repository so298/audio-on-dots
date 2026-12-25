# Exact compact KV cache for longer target-LM contexts

An independent, opt-in change on verified V1 to **cache storage only**.
The original native target already computes
`half_round(k)` and `half_round(v)` before writing the resulting F32
numbers to the attention cache. Compact mode stores the corresponding
16-bit values directly. It does not reduce the model's existing
attention/cache precision: reading through `_mm512_cvtph_ps` restores
the same F32 values, and the score dot and value accumulation use the
same FMA ordering per element. Vector FP16 conversion also writes
16 K/V values at a time. Query rounding, softmax, GDN state, tied head,
weights, output and rollback semantics remain unchanged.

Set `LM_COMPACT_KV=1` before creating the target cache to opt in;
default remains original F32 storage. `kv-half/native_lm.h` adds
separate `hkey/hvalue` vectors in the same cache slot and uses only
one representation per cache. This lets the paired diagnostic compare
two independent caches sharing the same single V1 packed target model.
It also preserves the existing F32 fields for compatibility; these are
empty in compact caches.

## Memory accounting

There are eight full-attention visits in the 32-layer target execution.
For each context token, each visit stores two KV heads ×256 dimensions
for both key and value. The original logical KV storage is therefore
`8 × 2 × 2 × 256 × 4 = 32768` bytes/context-token; compact is exactly
16384 bytes/token. This excludes recurrent GDN state, vector capacity
slack, model/activation allocations and process RSS.

| Total context tokens | Prior logical KV | Compact logical KV |
|---:|---:|---:|
| 362 (actual P234+128) | 11,862,016 B | 5,931,008 B |
| 984 (~30s + 234 prefix) | 30.75 MiB | 15.38 MiB |
| 7,734 (~5min + 234 prefix) | 241.69 MiB | 120.84 MiB |
| 15,234 (~10min + 234 prefix) | 476.06 MiB | 238.03 MiB |

The latter three rows are estimates from 25 music tokens/s and a
234-token example prefix, not generated/replayed audio or a measured
peak-RSS claim. Other model components still dominate most short-track
RAM.

## Actual target correctness and paired performance

The first one-model, two-cache paired replay: 234 existing input
prefix tokens followed by 128 existing forced tokens, music head
32,801 rows, 8 workers, AB/BA order alternated per step.

* 2,428,961 prefill logit/tap values byte-identical.
* 4,198,528 actual per-token logits byte-identical.
* 18,350,080 combined examined cache and recurrent-state values
  byte-identical after F16→F32 conversion.
* Final logical KV storage exactly 11,862,016→5,931,008 bytes.
* Observed paired rate 15.606→16.035 tok/s (1.027× wall,
  1.035× process CPU), shared guest steal 10.27%; modest short-context
  benefit, not a general throughput claim.

The paired model's peak RSS includes both F32 and compact caches;
report logical bytes separately rather than mistake that shared-model
measurement for a candidate-only RAM result. The longer-prefix and
rollback diagnostics use the same implementation and preserve
all target arithmetic.

## Attention-only synthetic diagnostic

The synthetic attention benchmark (no model, no audio inputs)
exercises eight query heads, two KV heads, 256 dimensions, identical
half-rounded values, exact FP32 score/value accumulation and the same
softmax math. It compares every output value at 256/1024/4096/16384
context lengths. The initial quick test established exactness at all
four lengths; individual sub-millisecond timings were noisy, so a
longer repeated warm comparison measures performance separately.
This is not a whole-LM benchmark: it isolates KV cache bandwidth
versus F16 conversion overhead on the VM.

## Reproduction

```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp kv-half/paired_kv.cpp -o paired-kv
g++ -O3 -march=native -std=gnu++17 -fopenmp kv-half/attention_cache_pair.cpp -o kv-attention-repeat
g++ -O3 -march=native -std=gnu++17 -fopenmp kv-half/target_verify.cpp -o target-verify-kv
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8
export LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM_TILE8=1 LM_STREAM=1
taskset -c 0-7 python ../../../profiles/vm-scaling/lm/monitor.py paired-kv-p234 results/paired-kv-p234 -- \
  ./paired-kv "$MODEL" "$INDEX" "$EXISTING_IDS" 234 128 1 0
```
Args: prefix, steps, verification width, order. For rollback checks
use width3 and enough remaining existing tokens; the diagnostic tests
retained boundaries and compares next logits/caches. The serialized
source only contains code, numeric logs and documentation, no raw
token fixture, logits, hidden-state data, model weights or music.
ACE Music https://acemusic.ai; model weights governed separately by
their Community License.

### Completed longer-prefix, rollback and standalone checks

The second matched one-model pair uses existing prefix749 and 128
forced continuation tokens (final context877), all in the same fixture.

| Paired workload | Prior F32 cache rate | Compact F16 rate | CPU speedup | Final logical KV F32 → F16 |
|---|---:|---:|---:|---:|
| P234 +128, width1 | 15.606 tok/s | 16.035 tok/s | 1.035× | 11,862,016 →5,931,008 B |
| P749 +128, width1 | 17.499 tok/s | 18.041 tok/s | 1.035× | 28,737,536 →14,368,768 B |

The longer pair checked **7,702,561 prefill head/tap values**,
4,198,528 replay logits and 26,787,840 examined cache/GDN values,
all byte-identical, with shared aggregate guest steal 10.71%.
This confirms modest ~3% observed short-context rate improvements
in two matched pairs, but the stronger general property is halved
logical KV storage.

A separate width3 verification/rollback test checked the original
F32 representation versus compact F16 across retained boundaries
1, 2 and 3, next-token outputs and retained cache/GDN state:
**60,930,246** numeric values in the rollback diagnostic exactly
matched. The subsequent 15 existing forward tokens also gave
492,015 byte-identical logits. The test is too short to promote a
width3 rate claim; its purpose is compatibility/correctness.

Finally a standalone process using the actual
`LM_COMPACT_KV=1` entrypoint replayed 234+128. Its complete
129×32,801 output array (**4,231,329 F32 values**) is byte-identical
to the corresponding original historical native reference prefix
(`cmp -n` successful on all 16,925,316 bytes). Rate 18.213 tok/s,
peak RSS 2,088,324 KiB; this is a single-instance check, not a
matched memory/performance A/B.

### Repeated synthetic attention results

Each of the four warm trials per mode repeats the same attention
operation 16–1024 times depending on context size to avoid
interpreting individual sub-ms process CPU accounting. All outputs
again byte-identical.

| Context | F32 wall p50/call | F16 wall p50/call | F32 CPU p50/call | F16 CPU p50/call | CPU speedup |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.0725 ms | 0.0709 ms | 0.5770 ms | 0.5477 ms | 1.054× |
| 1,024 | 0.3395 ms | 0.3108 ms | 2.6851 ms | 2.4426 ms | 1.099× |
| 4,096 | 1.3393 ms | 0.9730 ms | 10.7023 ms | 7.7497 ms | 1.381× |
| 16,384 | 4.9923 ms | 5.4085 ms | 40.0913 ms | 32.8839 ms | 1.219× |

The 16k wall timing was slightly slower despite lower CPU time
under the observed VM conditions (aggregate steal 9.81% across the
microbenchmark). Thus no uniform long-context wall-time speedup
claim. This repeated synthetic working set may retain more cache
than a full model with interleaved weight streaming. The compact
cache's halved storage and target exactness do not depend on that
performance interpretation.

![Compact cache exact memory and isolated attention measurements](results/kv-half.svg)

`kv-half-native.patch` contains the opt-in production change
against verified V1's `native_lm.h`. It is independently tested
without the dynamic projection schedule patch; these are orthogonal
experiments, not a measured combined speedup.
