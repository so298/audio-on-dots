# audio-on-dots

Experiments in efficient CPU inference for audio models on the OpenAI's Dot cloud VM. Each model has its own directory, with reproducible setup instructions, source/patches, and measured results.

## Benchmark machine (observed 2026-12-25 JST)

| Component | Specification |
|---|---|
| CPU | Intel Xeon Platinum 8573C (virtualized; reported 2.30 GHz) |
| Logical CPUs | 9 visible (CPU IDs 0–8); benchmarks use 8 worker threads unless specified |
| RAM | 9.73 GiB available total (10,206,444 KiB / 10.45 GB reported by Linux); no swap |
| SIMD | AVX2, FMA, AVX-512F/BW/DQ/VL, AVX-512 VNNI/BF16/FP16, AVX-VNNI |
| AMX | Not exposed to the VM (no AMX CPU flags) |
| GPU | No GPU device available; CPU-only |
| Workspace disk | 20 GiB reported size (free space varies) |
| OS / compiler | Debian 13 (trixie), Linux 6.18.64 x86-64, GCC 14.2.0 |

These are guest-observed specifications, not guarantees about underlying physical core count, clock frequency under load, cache allocation, memory bandwidth, or future Dot VM configurations. A later fixed-work scaling test observed 449–654 GFLOP/s with eight workers, 325–631 with four, and guest aggregate steal time 6.7–19.8% in four 2 s eight-worker samples. [CPU sharing/entitlement diagnostics](ace-music/docs/performance-ceilings.md#7-vcpuの割当変動を実測) (no host-sharing identity inferred). Record the number of workers and contention for each benchmark.

## License

Original code is [MIT](LICENSE). Third-party components and external model weights have separate terms; see [notices](THIRD_PARTY_NOTICES.md). [ACE Music](https://acemusic.ai) is the model developer, and this project is unaffiliated. No checkpoints or generated audio are distributed.

## Models
- [ACE-Music V1 Flash](ace-music/README.md): optimized spectral VAE decoding, independent native C++ / oneDNN implementation, AVX-512 kernels, and baseline benchmarks. [Profile gallery](ace-music/profiles/README.md).

## Repository conventions
- `<model>/`: implementation, upstream version pins, dependencies, benchmark scripts and results.
- Record the actual model revision, hardware, threads, precision, cold/warm state, input length, memory, and numerical error. Separate measured results from estimates. Include reproducible profile visualizations (timing breakdown, throughput, memory, accuracy) for meaningful benchmark updates.
- Do not commit weights, generated audio/latents, secrets, or build artifacts. Keep upstream license notices. Follow model-specific license terms.
- Commit incremental verified improvements; keep alternative implementations for comparison.
