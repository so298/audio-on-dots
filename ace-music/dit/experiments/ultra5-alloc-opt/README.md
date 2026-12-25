# Optimized global-option exact F32 write-first allocator experiment

The phase4 allocator's function-local-static env flags emit per-element
guard checks. A separate synthetic allocator audit showed old zero
mode ~3.37× slower than std::vector, and old write-first ~3.71× slower
than standard. Reading immutable options once at process startup
restored zero mode and enabled true write-first (~1.95× allocation+
overwrite vs standard in the isolated microbenchmark).

This source is the phase5 continuation with startup-global environment
options in `float-write-first.h`. All existing optional phase4 graph
and pool flags remain off for this comparison; Q5 FFN extension off,
same tuned+SIMD-packed strict model path. Only `DIT_NOZERO_F32=1`
switches default construction from initialized-zero float to
write-first. Required zeros and padding explicit, no lower precision
or changed per-output arithmetic. `DIT_POISON_F32=1` diagnostic fills
default-constructed floats with NaN to test missing writer assumptions
on a full fixture. Process-fixed flags must be set before executing
program (or embedding application), not changed dynamically during
model use. Unset rather than use 0.

## Reproduce

GCC14.2 x86-64 Linux AVX512/VNNI/BF16 OpenMP:
```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-alloc5'
bash run-alloc5.sh
python summarize.py
python summarize-pairs.py
```
Set MODEL, IDX, LATENT, MONITOR to already-authorized existing inputs
and included monitor.py. Per process shared lock. First 2-call NaN
poison full diagnostic must match prior prompt / lyric / velocity
SHA256. Fresh ABBA 3-call processes (first cold, two warm, same binary,
only nozero flag changes) compare actual performance. Fixed
T750/P166/L12/S930 time0.55 8 workers. Report wall, CPU, RSS and guest
steal; no raw arrays/weights/audio or new sampling.

This is independent of optional THP packed-weight experiments, not a
combined production recommendation. No model file conversion.

License project MIT, GGML-derived compatible math retains source
attribution and LICENSE-ggml.

## Full model exactness and matched results

NaN-poison two-velocity full check matched all three reference SHA256
hashes. Every ABBA process also exact prompt/lyric/velocity. Same
binary, model, inputs and graph flags, only nozero switch changes.

| Order | Mode | Cold wall | Warm wall median | Warm CPU median | Process wall | Steal |
|---|---|---:|---:|---:|---:|---:|
| 1 | initialized zero | 5.683s | 3.315s | 25.522s | 13.414s | 7.33% |
| 2 | write-first | 6.569s | 3.683s | 25.613s | 15.343s | 9.95% |
| 3 | write-first | 5.652s | 3.622s | 26.302s | 14.645s | 8.53% |
| 4 | initialized zero | 6.949s | 3.342s | 25.173s | 15.104s | 6.14% |

Peak RSS ~3.551 GiB in all arms. Pair1/pair2 zero-over-nozero
warm wall ratios0.900/0.923, warm CPU0.996/0.957. Cold ratios
0.865/1.230 inconsistent, process wall0.874/1.031.
System and VM variation remain, but both warm wall ratios are
negative and CPU near parity/negative. Thus the synthetic allocator
regression fix restores isolated behavior, but **does not establish
a full-velocity nozero speedup**. Keep this an opt-in experiment,
leave write-first F32 off and retain frozen strict5 standard
allocator in the actual C/D application backend. No further allocator
variant or E2E nozero needed.

See `results/velocity-summary.csv`, `results/allocator-pairs.csv`,
`results/allocator-overview.svg`, raw monitor logs and exact hashes.
