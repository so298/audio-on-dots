# Optional actual DSpark audit with V1 stream target

This is an additional held-out audit of the already implemented aligned
Q8 drafter and optimized target snapshot restoration, now using the
exact V1 interleaved target packing and dedicated verification widths.
It is **not free-running generation latency**: the saved fixture
provides 32 contexts, the draft samples real proposals (q), the target
verifies with (p), acceptance/rejection correction and cache append are
executed, then the audit returns to the fixture. No generated token
sequence or music is emitted. Copying the target cache for independent
contexts and fixture advancement are measured separately and excluded
from the emitted-equivalent timing. See earlier drafter experiment for
the sampling-law check and precision distinctions.

Build `spec-v1/draft_audit.cpp` (contains target V1 headers plus the
already verified snapshot optimization; assertions now fail rather
than silently continue on non-zero branch/rollback error):
```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp spec-v1/draft_audit.cpp -o draft-audit-stream-v1
SPEC_K2=1 bash run_spec_v1.sh
```
The script uses the existing target GGUF/index, retained draft BF16
local weight subset/index, and existing token fixture, all omitted from
git. Override paths with `TARGET`, `IDX`, `IDS`, `DRAFT`, `DIDX`.
Both target and draft use existing model math; draft approximates its
own proposal distribution with Q8 group64 only (target not requantized).
The actual target p retains the same Q5_K_M precision as native V1.
Target flags: `LM_STREAM=1 LM_TILE2=1 LM_STREAM_TILE8=1`,
`VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1`. K2 additionally uses
`LM_TILE_ODD=1` for direct B3 verification. Sequential controls are
the same V1 target, same fixture, width1. Each trial separately locked.

## Results

| Actual held-out audit | Accepted / proposed | Mean first overlap | Warm proposal | Warm target verify | Warm emitted-equiv rate | All-round rate |
|---|---:|---:|---:|---:|---:|---:|
| Q8 K1 (B2) | 22 / 32 | .582755 | 11.15 ms | 69.32 ms | 19.940 tok/s | 19.561 tok/s |
| Q8 K2 (B3) | 24 / 64 | .582755 | 24.04 ms | 105.14 ms | 12.762 tok/s | 11.839 tok/s |

"Warm" excludes the first round. For K1 the warm sample/rollback/
append means were 1.409/0.458/1.779 ms. Both full accepted and rejected
actual branch checks gave zero max logit and hidden-tap difference,
and zero next-logit difference after rollback/correction. K2 tested
actual partial acceptance/rollback with the same zero errors. The
acceptance counts and first overlap match previous draft precision
checks; the verification packing does not change target probability.

Fresh surrounding sequential controls: **19.226 and 19.569 tok/s**
(mean 19.3975). K1's held-out warm equivalent rate is only 1.028× this
mean, or 1.008× using all rounds. That is approximately break-even
for this measured workload rather than a compelling speculative
speedup. The zero-proposal counterfactual, holding observed warm
acceptance and other timing fixed, is 22.988 tok/s (K1) or 15.490
(K2). K2 had greater guest steal (13.88% versus K1 6.50%), and its
two-proposal cost/acceptance also remains unattractive. Do not promote
K2 or claim free-running benefit from this one sample seed.

ACE Music https://acemusic.ai; model weights under their separate
Community License, not the repository source license. Only source,
numeric logs/metadata and reproduction instructions are included.
