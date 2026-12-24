# audio-on-dots

Experiments in efficient CPU inference for audio models on the OpenAI's Dot cloud VM. Each model has its own directory, with reproducible setup instructions, source/patches, and measured results.

## Models
- [ACE-Music V1 Flash](ace-music/README.md): optimized spectral VAE decoding, independent native C++ / oneDNN implementation, AVX-512 kernels, and baseline benchmarks.

## Repository conventions
- `<model>/`: implementation, upstream version pins, dependencies, benchmark scripts and results.
- Record the actual model revision, hardware, threads, precision, cold/warm state, input length, memory, and numerical error. Separate measured results from estimates.
- Do not commit weights, generated audio/latents, secrets, or build artifacts. Keep upstream license notices. Follow model-specific license terms.
- Commit incremental verified improvements; keep alternative implementations for comparison.
