# Optional exact Ultra DiT backend for pinned acemusic.cpp

Source overlay for ServeurpersoCom/acemusic.cpp `53bc029db12cd8568658e71c077afa3a62274df2`
(GGML submodule `9b044a1dabb929ba14444fab3fdff5ddebe067ee`). The native graph and
SIMD kernels are the previously validated exact Ultra snapshot. This layer
connects them to the upstream DiT interface and original flow solver, and
does not change LM, VAE, request text, music codes, seeds, noise, time grid,
AB3/Euler coefficients, quantized weights, or audio decoding.

**Experimental, opt-in.** GGML is still the default. This snapshot targets
Linux/x86-64/GCC on the AVX512-VNNI/BF16 VM and the specific ACE Music V1 Flash
Q5_K_M layout tested. Do not assume arbitrary weight formats, architectures,
or other VM CPU features work. The native backend requires the exact architecture
config and canonical tensor-index layout verified in the tested checkpoint.
The layout fingerprint is not a cryptographic content authentication mechanism.
The external sidecar is validated against real mapped GGUF metadata/tensor offsets
and shapes before native is selected. Unsupported device/CPU/index/config falls
back to ordinary GGML at model load. An inference failure after successful native
load stops the request rather than silently changing backend mid-solver.
Unset the environment variable and rerun if needed.

## Source integration
Work on a disposable checkout, not an uncommitted original:
```bash
python apply.py /path/to/disposable/acemusic.cpp
python native/inspect.py /path/to/ACE-Music-V1-Flash-dit-Q5_K_M.gguf > dit.idx
```
The overlay changes only `src/dit.h`, `src/dit-sample.h` (boolean failure
propagation), and optionally `CMakeLists.txt`; copies the native bridge/source
files into src. No parameters of the existing solver change.
For CMake, add `-DACE_DIT_ULTRA=ON` to the usual local CPU build (default OFF);
build am-synth and am-server as usual. To opt in, set `AM_DIT_NATIVE_INDEX` to the
canonical index and `AM_CPU_THREADS=8` with a CPU device. The parent checkout
also carries AM_CPU_THREADS support in backend.h; on unpatched upstream the
existing default hardware-thread-count heuristic determines the worker count.
See native source/license. Full application target CMake wiring is provided;
the measured verification uses the replay harness below, not audio generation.
The bridge's OpenMP setting is scoped to the calling thread's OpenMP ICV.
The ModelStore counts native CPU weights as zero GPU VRAM (no GGML weight buffer).

## Reproduce latent-only pipeline measurements
Use a local pinned checkout with prebuilt GGML/yyjson CPU libs. Pass an empty
disposable overlay-build directory. Build with GCC, `-O3 -march=native` (no
fast-math or forced preferred vector width), same flags for both backends:
```bash
flock /tmp/ace-bench.lock -c 'bash build-replay.sh /path/to/acemusic-cpp /tmp/dit-overlay-build'
python native/inspect.py "$MODEL" > dit.idx
# Replay the same pre-existing, authorized request JSON with plan/music tokens,
# streaming=false, unchanged seed/steps. Never runs LM or audio decoding.
bash run-replay.sh /path/to/monitor.py /tmp/dit-overlay-build/dit-replay "$MODEL" dit.idx "$REQUEST" run-baseline baseline
bash run-replay.sh /path/to/monitor.py /tmp/dit-overlay-build/dit-replay "$MODEL" dit.idx "$REQUEST" run-ultra ultra
python compare-latents.py run-baseline.f32 run-ultra.f32
```
The replay calls exact upstream `request_parse`, `pipeline_validate`,
`pipeline_job`, `pipeline_songs`, `require_dit`, `store_bpe`,
`render_conditions`, and `render_whole`. It requires a fixed existing plan,
single variation, no streaming/continuation, and provided music codes. A plan
rewrite is rejected before loading a language model. It writes only the final
latent for numerical comparison, not audio. The `vm-bench/monitor.py` script
acquires the shared lock for each trial and records process/guest timings,
RSS and VM steal; don't nest locks. `run-replay.sh` requires log evidence that
the native backend was actually selected and explicitly resets other tuning
environment variables to the validated defaults. Logs contain lengths, times,
and numerical summaries, not plan, lyrics, codes, latent arrays or model weights.
The native implementation packs on first use; cold setup and first evaluation
are included in the timing. Compare process wall time as well as solver time,
and compare accuracy between the paired baseline and candidate compiled with
identical flags. Prior saved latents may have different solver compile flags.

The replay builder applies the same small `AM_CPU_THREADS` override to its
disposable copy of backend.h if it isn't already present; this is a benchmark
reproducibility setting, not a change to the LM/VAE implementation.

## 8s acceptance test (actual solver, single paired run)
Existing 8s replay, T=200, P=165, L=12; AB3, 4 steps / 5 velocity evaluations,
seed 42, same Q5_K_M; complete latent output compared (no audio decode).

| Metric | GGML | Ultra |
|---|---:|---:|
| model load/tokenizer | 10.417 s | 0.474 s |
| text encode | 1.450 s | 2.203 s |
| solve incl. prepare/packing | 19.550 s | 10.350 s |
| process wall | 31.841 s | 13.551 s |
| accounted CPU seconds | 164.921 | 90.220 |
| peak RSS | 3.51 GiB | 3.47 GiB |
| guest CPU steal | 18.82% | 7.93% |

All 25,600 final latent FP32 elements were bit-exact (same SHA256, max/RMS
difference zero). In Ultra, the first evaluation took 4.775s (includes lazy
backbone packing); four subsequent calls averaged 1.384s. Solver wall-time
ratio 1.89x, but this is a single run at different VM steal rates and caching
conditions. Whole process ratio 2.35x is especially confounded by cold baseline
load. CPU-seconds ratio 1.83x is useful as a separate observation, not a pure
kernel-only speedup. Prior original saved latent vs current GGML harness had
SNR145.3dB, max abs difference 2.38e-7 (likely compiler/FMA solver arithmetic);
the paired acceptance is exact, and comparisons preserve that distinction.

## 30s acceptance test (actual solver, reversed-order single pair)
Existing 30s replay, T=750, P=166, L=12; AB3, 15 steps / 16 evaluations,
seed 42, same Q5_K_M. Native first, GGML second. Complete final latent:
96,000 FP32 elements **bit-exact** (same SHA256, max/RMS0).

| Metric | GGML | Ultra |
|---|---:|---:|
| model load/tokenizer | 4.490 s | 0.428 s |
| text encode | 0.596 s | 1.478 s |
| solve incl. prepare/packing | 77.181 s | 63.090 s |
| process wall | 82.843 s | 65.273 s |
| accounted CPU seconds | 601.059 | 480.154 |
| peak RSS | 3.559 GiB | 3.615 GiB |
| guest CPU steal | 10.92% | 8.54% |

Actual solver speedup 1.223x (14.091s saved); process wall 1.269x
(17.570s saved); CPU-seconds ratio 1.252x. The differences in guest steal
and model load should be kept in mind. The replay neither runs LM nor decodes
audio; this is the real request-to-final-latent stage only, not whole-song
audio pipeline timing. The first native evaluation including lazy packed
weights took 7.344s; 15 subsequent calls averaged 3.709s. The result is
consistent with the earlier isolated velocity scaling but does not reach 1.5x.

Both current 30s backends differed *identically* from the previously stored
original 30s latent: 35.1108 dB SNR, max abs 0.291606, RMS 0.007689.
The old am-synth used generic compiler flags while both current replay TUs
were compiled with -march=native, allowing FMA in solver arithmetic; a small
solver rounding change might cross later quantization boundaries. A replay
reconstruction difference is another possibility. The exact matched baseline
and native comparison establishes equivalence for this integration, not
a claim of equality across different original program builds.

## Original application compiler flags: acceptance check
The original application's CMake release flags are generic x86-64
`-O3 -DNDEBUG -std=gnu++17` on upstream application/solver files. Preserve those
flags (no `-march=native` in the application TUs). Compile only the native
bridge with `-O3 -march=native -fopenmp`. This is also the design of the
provided CMake overlay. To reproduce the separate-translation-unit check after
creating the disposable overlay with the replay builder:
```bash
flock /tmp/ace-bench.lock -c 'bash build-app-flags.sh /path/to/acemusic-cpp /tmp/dit-overlay-build'
bash run-replay.sh /path/to/monitor.py /tmp/dit-overlay-build/dit-replay-appflags "$MODEL" dit.idx "$REQUEST" run-appflags-ultra ultra
python compare-latents.py "$PREVIOUS_ORIGINAL_30S_LATENT" run-appflags-ultra.f32
```
**The 30s native replay with original application flags is bit-exact to the
original stored 30s GGML latent (96,000/96,000 FP32 elements; same SHA256,
max/RMS0).** Same original JSON, same 15 steps, same 16 evaluations. This
resolves the cross-build discrepancy: the upstream application compilation
mode mattered even though the kernel/graph remained exact. FMA/rounding is the
likely mechanism, not separately isolated by this experiment.
The one generic-app-flags native run was 74.169s solve, 77.209s process,
528.825 CPU-s, 10.85% guest steal, 3.615GiB RSS. This unpaired check is for
historical numerical parity, not a comparison of speed between compiler flags.
The controlled same-compiler baseline/Ultra pair above remains the
performance comparison. Original production workflow should retain
generic app flags and local native optimization ONLY in the bridge TU.
