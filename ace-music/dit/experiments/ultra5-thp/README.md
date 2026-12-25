# Optional hugepage advice for exact native DiT packed weights

Separate experiment on the frozen strict5 source. `DIT_WEIGHT_THP=1`
enables Linux MADV_HUGEPAGE on the fully contained 2 MiB-aligned
interior of large KPanel and WB packed weight allocations before first
touch. KPanel allocated with original new[], WB reserve raw capacity
then advise then original resize/zero initialization. Normal allocated
storage and all weight/activation layouts, exact integer and FP32 math
unchanged. No hugepage requirement or failure mode: unsuccessful hints
fall back to normal pages. Never advise memory outside the allocation.

Code logs attempted and accepted byte ranges, syscall errors, actual
process AnonHugePages in /proc/self/smaps_rollup, sampled RSS and total
minor/major page faults, system CPU seconds. Accepted madvise bytes are
not evidence of actual hugepage residency; only smaps reports that.
Process-level counters include file maps, text towers and scratch; cannot
attribute every fault to weight packing. Cold/warm velocity wall and CPU
timed separately. Peak RSS from monitor and getrusage.

## Reproduce

GCC14.2, x86-64 Linux AVX512/VNNI/BF16 and OpenMP:
```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-thp5'
bash run-thp.sh
python summarize-thp.py
```
Set MODEL, IDX, LATENT, MONITOR to existing authorized model, index,
diagnostic latent and included monitor.py. Shared lock per process.
Fresh ABBA processes, 3 velocity calls each, 8 workers, fixed
T750/P166/L12/S930 time0.55. Same strict5 tuned flags and Q5 producer
fusion ON in both arms in this experiment; only THP hint differs.
All three output hashes must match prior strict reference. No raw
arrays, weights, final audio or sampling distributed. Q5 fusion is
optional and isolated strict5 results neutral; this experiment does
not establish it as a speed default.

License project MIT; GGML-derived compatible math retains source
attribution and LICENSE-ggml.

## Fresh-order ABBA results

Every process matched prior prompt/lyric/full velocity SHA256. No
syscall errors; RSS essentially unchanged. 3 calls/process (first cold).

| Order | THP | Anonymous huge pages | Minor faults | System CPU | Cold velocity | Warm median | Warm CPU median | Process wall | Steal |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | off | 0 GiB | 1,168,527 | 8.443s | 7.123s | 4.337s | 28.160s | 17.277s | 6.37% |
| 2 | on | 0.852 GiB | 836,623 | 5.351s | 7.272s | 4.234s | 28.485s | 16.966s | 9.68% |
| 3 | on | 0.865 GiB | 833,072 | 5.844s | 6.381s | 3.676s | 25.336s | 15.948s | 6.85% |
| 4 | off | 0 GiB | 1,168,526 | 6.108s | 7.007s | 3.733s | 26.234s | 15.757s | 8.15% |

Hints accepted 2.023–2.029 GiB of interior ranges (includes
temporary text encoder packs; process smaps at end is resident).
Robust minor page fault reduction ~28.6%; median system CPU
7.276→5.598s (−23.1%). Major faults variable (2–278) from process
file mapping and other work; no cold-causality assertion.
Peak RSS 3.536 GiB in all arms within ~1 MiB.

Pair1 / pair2 off-over-on speed ratio: cold wall0.980/1.098,
warm wall1.024/1.015, warm CPU0.989/1.035, whole process wall
1.018/0.988. Therefore advisory hugepages reduce actual OS work
and page faults with exact output, but **do not demonstrate a
robust latency improvement** on these trials. Keep opt-in, do not
force default or attribute previous unrelated E2E speedup to it.
No aligned allocator follow-up needed on current evidence.

`results/thp-summary.csv`, `results/thp-pairs.csv`,
`results/thp-overview.svg` derive from raw logs and monitor
metadata.
