# ACE Music DiT CPU thread scaling under Dot VM steal

Workload: one-window DiT velocity benchmark, real ACE-Music-V1-Flash Q5_K_M GGUF, existing 750-frame/128-channel FP32 latent, deterministic condition-token IDs, P=166 / L=12 / sequence length S=930, flow time 0.55. Each independent process encodes its own text towers, prepares the same conditions and executes three evaluations (first cold/setup/pack, two warm). This is **not** a music generation or solver run.

Compared:
- GGML upstream reference harness built from the pinned upstream runtime.
- Prior standalone strict native CPU DiT.
- Experimental ultra hybrid (exact fused Q5 gate/up, Q6 token orientation, compatible BF16/F32 math, checked SIMD normalization). Existing code/binaries; no kernel changes in this task.

## Reproduce

Requires Linux /proc/stat, /proc/PID/stat, Python 3, configured model and prebuilt reference/native executables. Reference and native harness CLI arguments must match existing reference.cpp/native.cpp interfaces. No model or latent files included. On CPU VM, use one cooperative benchmark lock across multiple tasks.

    python run-sweep.py \
      --model /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf \
      --latent /path/to/existing-750-frame.latent.f32 \
      --index /path/to/model.idx \
      --reference /path/to/reference \
      --strict /path/to/prior-native \
      --ultra /path/to/ultra-native \
      --out benchmark-output
    python summarize.py benchmark-output
    python plot.py benchmark-output
    python report.py benchmark-output

Defaults: two independent process rounds; thread counts 4, 6, 8; fixed interleaved backend/thread order in first pass and reversed order in second; three velocity evaluations per process. Use an entirely new output folder for different executable/fixture settings. --resume skips already successfully hashed processes for the same config; --one-round deliberately runs a shorter experiment.

The measured scripts used the shared VM monitor, and the bundled monitor.py is that same measurement implementation. boundary.py does **not** take the lock itself. It reads the child's stdout/stderr completion markers and snapshots the VM's CPU tick accounting and process-level child CPU ticks around each evaluation. Warm boundary measurements are intervals between consecutive completed evaluations. Command-reported latency is used for timing; boundary measurements are used for CPU utilization/steal. The cold interval begins at the graph/window setup marker when available. Whole-process counters include load, text encode, model packing, startup/shutdown, and small wrapper overhead; they are not directly comparable to warm inference-only counters.

The sweep sets OMP_NUM_THREADS and AM_CPU_THREADS to the same specified thread count, OMP_DYNAMIC=FALSE, OMP_PROC_BIND=FALSE, OPENBLAS_NUM_THREADS=1, unsets inherited placement/spin settings, and chooses the verified ultra hybrid knobs (DIT_TURN=2, DIT_PAIR=1, DIT_SCAN_VALUES=0, DIT_NORM_VECTOR=1). Native text towers are independently invoked in both backends. All prompt, lyric and velocity arrays are checked for byte equality via SHA256 and size, then the temporary raw tensors are deleted.

results/ contains:
- config/binary hashes/input SHA256; output hashes and exactness checks.
- trials.csv: independent process times and CPU accounting, cold/warm split, RSS.
- evaluations.csv: individual reported velocity times and boundary CPU accounting.
- aggregate.csv / .json: counts, warm medians/ranges, mat/nonmat time, CPU equivalents and steal; native mat timer excludes work outside projection calls.
- association.json: descriptive warm velocity/steal correlation by backend/thread count (small n; not causal).
- scaling.svg: graphical summary.
- measured-report.md: readable measured tables and ratios.
- recommendations.md: practical settings, matched-worker comparison, counter examples and explicitly estimated 16-call duration.
- measurements/: sanitized raw monitor and boundary JSON and benchmark output logs.

## Interpretation notes

CPU steal is the guest kernel's aggregate/per-vCPU accounting of time not scheduled by the hypervisor, not a direct measure of time stolen from this specific process or physical CPU frequency. CPU equivalents from child user+system ticks divided by boundary elapsed seconds approximate how many vCPUs of compute the inference received. They exclude time waited/runnable but not scheduled. Warm CPU equivalents naturally differ from whole-process equivalents because model loading and startup are less parallel. Steal, host scheduling, memory contention, clock frequency, migration and runtime overhead may vary together. Reversed/interleaved order reduces simple order bias but cannot control all host noise. Use measured per-thread medians and ranges rather than attributing all speed variation to steal.

No performance guarantee is implied by any individual fastest run. Workload-level timing comparisons use identical shapes, same quantized model and output hashes; no new audio is composed or produced.
