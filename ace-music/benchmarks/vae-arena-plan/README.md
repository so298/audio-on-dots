# Exact VAE allocation-lifetime investigation

The VAE V2 memory path already uses a coalescing anonymous activation arena with optional transparent huge pages. This follow-up asks how close its retained high-water mark is to the mathematical simultaneous live activation floor. The work uses only size/lifetime traces and numeric replay checks from an existing authorized latent. No tensor values, file-backed model pages, rendered audio, actual addresses, model weights, or latent inputs are distributed.

## Shape-only spatial scheduling

`tools/geometry_sweep.py` traverses the Flash tensor shapes and exact strip ownership conditions. 275 geometries vary the first block of the sliced tail, time cap and frequency cap. The model counts the simultaneous NHWC input/skip/mid/phase-result allocations (including a held full stereo prefix and tail input) and the nominal dense products, including padded positions and repeated halo work. It omits the model weights, oneDNN scratch, allocator fragmentation, ISTFT and other non-graph allocations. The measured process RSS cannot be obtained from this floor alone.

![Activation-floor / nominal-work trade-off](data/geometry-sweep.svg)

The selected V2 shape of 397 time rows × 67 frequency cells after stream 3 uses 4×2 slabs, estimates 823.3 MiB simultaneously live, and 15.817 trillion reference dense FLOPs per 383-frame window (both stereo sides). The two-window nominal total matches the actual PROFILE_OPS dense count exactly (31.634 trillion). Relax memory modestly, and a time-only split from stream 3 with cap384 uses five slabs, a floor of 864.1 MiB and 1.1% less nominal work relative to V2. Larger shape candidates save only a few percent by eliminating repeated halo work, not multiples of throughput. They are **analytical candidates, not benchmarked speed-ups**.

## Trace and placement

`arena-trace.patch` is against exact V2 source at `f4f7b673`. Its optional `NATIVE_ARENA_TRACE` logs offset within the private arena, size rounded to pages, and allocate/free events. It does not log a real pointer or activation values. `NATIVE_ARENA_FIT=first` is an optional first-fit alternative; unset retains existing best fit and coalescing. The trace includes only actual arena-managed tensors (minimum 1 MiB), not all memory in the process. The replay intentionally uses previously fixed 383/16 ownership and numeric checks against the existing reference.

```sh
git apply ace-music/benchmarks/vae-arena-plan/arena-trace.patch
make -C ace-music/native native-fast
ace-music/benchmarks/vae-arena-plan/tools/replay-trace.sh trace \
  ./ace-music/native/native-fast "$MODEL" "$INDEX" "$EXISTING_LATENT" 750 /tmp/ace-arena-trace
python3 ace-music/benchmarks/vae-arena-plan/tools/plan.py /tmp/ace-arena-trace/trace.log
```

The simulator reconstructs exact allocation lifetimes, replays online best/first fit and an offline descending-size greedy placement. It verifies that simultaneously live intervals cannot overlap; an offline schedule is a theoretical candidate for that fixed event sequence, not a drop-in general-purpose allocator. The recorded trace uses instrumentation, hence wall timings are labelled separately from the earlier clean run.

## Measured exact trace, and placement simulation

The traced 30s replay completed in 68.560 seconds at guest aggregate steal 10.46%, peak RSS 1.954 GiB, no allocator overflow. All 11,520,000 float32 output bytes were identical to the prior exact V2 383/16 replay (clean-run decoder 62.718s at guest steal 7.64%). The extra trace metadata and changed guest scheduling make these two wall times unsuitable for attributing trace overhead alone.

The actual 426 allocations assign 39,856 MiB cumulatively while reusing 38,609 MiB. Peak simultaneous live usage is 829.31 MiB; the existing best-fit arena has a high-water mark of 1,247.05 MiB. Replaying actual sizes/lifetimes with unlimited capacity, first and best fit choose 1,143.15 MiB high-water. Searching finite capacities in 2MiB steps did not improve that. Offline descending-size, byte-lifetime-area and lifetime greedy placements all find **829.31 MiB**, exactly the simultaneous-live lower bound (33.50% below the original high-water). This means the excess was lifetime fragmentation, not an intrinsic requirement of these activation shapes. A rounded 830 MiB arena can contain the offline schedule in theory.

![Actual and simulated arena allocation lifetimes](data/compact30-plan.svg)

`data/compact30-plan.txt` is a list of 426 sizes and offsets (relative to the virtual arena), generated from the trace using `tools/plan.py --write-plan`; all pairwise simultaneous-live overlaps are checked. This is shape/allocator metadata, not trained weights or any audio/latent. The selected schedule is specific to the fixed graph and exact flags. The runtime source does not use it by default. A dynamically changed graph, shorter duration, parallel branch order, or different flags must be re-traced or use normal allocation.

## Verified compact runtime (optional)

The offline plan now has a **separate replay-verified implementation** in `arena-placement.patch` (against the same V2 source; it includes the tracing changes, so apply this *instead of*, not in addition to, `arena-trace.patch`). Default allocator behavior remains dynamic best fit/coalescing unless the user sets `NATIVE_ARENA_PLAN_FILE`.

The loader bounds record count/length, requires size and relative offset aligned to allocator page size, requires size ≥1MiB, and checks the entire planned interval fits the configured arena. At runtime each request must match the next page-rounded size and the entire requested interval must still be in a tracked free span. Allocation splits that span into at most two free intervals. If the plan is exhausted or a size/order/lifetime check fails, the implementation immediately disables the remainder and chooses normal free-space fit (ordinary fallback allocation remains available if cap is too small). It never overwrites a live allocation. Releasing a planned allocation uses the same validated coalescing path. The allocator does not read or write model state when parsing the plan.

Six model-free unit scenarios passed: valid middle-span placement, planned occupied interval, request-size mismatch, unaligned offset, outside arena, and invalid rounded size. Each checks still-live sentinel bytes, 4KiB alignment, no overlapping returned storage, and coalescing back to the full 16MiB arena (`data/plan-unit.log`).

![Measured 30s compact arena vs old](compact-30s.svg)

| 30s exact run | V2 clean | V2 trace | Offline plan |
|---|---:|---:|---:|
| Decoder wall | 62.718s | 68.560s | 63.171s |
| Full child process wall | 63.019s | 68.702s | 63.263s |
| Aggregate user+system CPU | 436.102s | 448.127s | 458.142s |
| Guest aggregate steal | 7.64% | 10.46% | 8.21% |
| Peak child RSS | 1.954GiB | 1.954GiB | **1.546GiB** |
| Arena capacity/high-water | 1280/1247MiB | 1280/1247MiB | **830/829MiB** |
| Peak live arena | 829.31MiB | 829.31MiB | 829.31MiB |
| Minor faults | 215,793 | 215,760 | 215,357 |
| Float32 bytes vs V2 | ref | all identical | all identical |

The compact replay consumed all **426/426** placements, no disable, no overflow, no lost bytes. Its process AnonHugePages remained 849,920KiB (830MiB); the original V2 arena used 1,277,952KiB. Peak process RSS dropped 0.408GiB (20.9%) and the graph allocation high-water dropped 33.5%, reaching the concurrent-live floor exactly. Wall time is practically unchanged in these single runs (+0.7%); CPU consumption increased ~5%. This is a verified **memory** optimization, not evidence of faster compute. A changes-in-output comparison checks the full 11,520,000 float32 waveform bytes and 15s join (all identical). No blanket equivalence across changed shapes or model revisions is inferred.

Rebuild from clean V2 checkout and replay the exact fixed 750-frame shape:

```sh
# apply just ONE patch: placement includes trace
P=ace-music/benchmarks/vae-arena-plan
git apply "$P/arena-placement.patch"
make -C ace-music/native native-fast
# Optional six safety units:
g++ -O2 -std=gnu++17 -Iace-music/native "$P/src/test_arena_plan.cpp" -o /tmp/ace-arena-unit
for MODE in valid overlap size misaligned outofbounds wrongrounding; do
  /tmp/ace-arena-unit "$MODE" "$P/data/unit-plans/$MODE.txt"
done
"$P/tools/replay-compact.sh" compact ./ace-music/native/native-fast "$MODEL" "$INDEX" "$EXISTING_LATENT" 750 /tmp/ace-arena-plan
cmp "$EXACT_383_REFERENCE" /tmp/ace-arena-plan/compact.f32
```

The published plan is derived only from dimensions and allocation ordering. Use a trusted matching Flash model and original exact V2 flags. Do not use the same plan for arbitrary shorter/new graph geometries without re-tracing. The runtime's fallback prioritizes correctness and may use more memory if the plan stops matching.
