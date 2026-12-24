# Opt-in adapter to pinned acemusic.cpp

This is a source-only patch to the public upstream at
`53bc029db12cd8568658e71c077afa3a62274df2` (GGML
`9b044a1dabb929ba14444fab3fdff5ddebe067ee`). Apply it in a **separate
checkout**, not the original working tree.

```sh
git -C /path/to/acemusic.cpp apply /path/to/lm-native/integration/native-lm-adapter.patch
cmake -S /path/to/acemusic.cpp -B /path/to/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DACE_NATIVE_LM_DIR=/absolute/path/to/lm-native
cmake --build /path/to/build --target am-synth
python3 /path/to/lm-native/inspect.py "$LM_MODEL" > lm.idx
```

For an explicitly requested future prompt generation run, users can set
`AM_NATIVE_LM_INDEX=/absolute/path/to/lm.idx`, `AM_CPU_THREADS=8`,
`LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8`, and pass the upstream CLI
`--device CPU`. Without AM_NATIVE_LM_INDEX the normal upstream path is
unchanged. The index must correspond exactly to the model file selected
by `--lm`. Never set the index globally for a different model.

- Only text-conditioned LM graph execution is replaced; tokenizer, stage
  sampler and outer pipeline remain upstream. Audio-latent tokenizer and
  LoRA audio conditioning are **not supported** by this native path and
  explicitly fail rather than silently falling back or dereferencing absent
  GGML state.
- Model-store memory accounting reserves a conservative 2.5× model file
  size for mapped weights + lazily packed matrix copies. Process RSS is
  separately measured; file-backed mmap pages can be reclaimed. Peak use
  of a multi-stage generation was not tested.
- The standalone native binary itself never links GGML. The optional
  integration target does, because the rest of upstream still uses GGML.
- Current build verification is the patched LM API standalone harness,
  **not a full completed am-synth generation**. The patch was compiled
  against a local copy of the pinned upstream LM header and current library
  build while leaving original files unchanged.

Teacher-forced cache verification (no sampling/new song), after applying
the patch in the separate checkout, with an existing authorized int32
fixture containing at least three token IDs:

```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp -DACE_NATIVE_LM=1 \
  -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 -DGGML_SHARED -DGGML_USE_CPU \
  -I/path/to/lm-native -I/path/to/acemusic.cpp/src \
  -I/path/to/build -I/path/to/acemusic.cpp/vendor/yyjson \
  -I/path/to/acemusic.cpp/ggml/include \
  /path/to/lm-native/integration/adapter_check.cpp \
  -L/path/to/build -Wl,-rpath,/path/to/build \
  -lyyjson -lggml -lggml-cpu -lggml-base -o adapter-check
AM_NATIVE_LM_INDEX="$PWD/lm.idx" AM_CPU_THREADS=2 LM_PACKED=1 \
  LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 ./adapter-check "$LM_MODEL" "$INPUT_IDS"
```

Observed:
```text
[LM-native] independent CPU path, threads=2, packed=1, grouped=1
copy/batched decode max_abs 0; reset and whole prefill vs cached steps max_abs 0; pos=3,3
```

This checks two native independent sequences, prefix cache copy, N=2
batched one-token eval, cache reset and equivalence of incremental
vs whole prefix on a short fixture. It is not broad parity proof with all
state lengths, nor audio quality validation.
