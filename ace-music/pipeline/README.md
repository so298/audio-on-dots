# Experimental pipeline bridge: upstream DiT → native VAE

Optional patch to the pinned acemusic.cpp runtime that adds `--latent-only`. This skips the GGML VAE, exits after saving rendered latents, and enables a separate native-fast process to decode after releasing the upstream models.

Supports strict offload, non-streaming requests only; continuation, live sink and debug dumps excluded. This restriction avoids treating stitched/overlapped streaming latent as interchangeable with the upstream streaming audio crossfade. A decoder GGUF path is still needed for the upstream configuration check, but decoder weights are not loaded into the backend.

## Build
Use the pinned upstream and build instructions from [initial optimization](../docs/initial-optimization.md). Apply the patch at the upstream root and rebuild `am-synth`:

```sh
git apply /path/to/audio-on-dots/ace-music/pipeline/latent-only.patch
cmake --build build --target am-synth -j 1
```

Build [native-fast](../native/README.md) separately.

## Replay test
Use a pre-existing ACE Music replay JSON containing the model's music tokens, plan and exact seed. This test avoids rerunning the autoregressive stage.

```sh
AM_CPU_THREADS=8 build/am-synth --lm "$LM" --dit "$DIT" --decoder "$VAE" \
  --device CPU --request "$REPLAY_JSON" --low-vram --latent-only \
  --latent output.latent.f32 --out replay.wav
OMP_NUM_THREADS=8 NATIVE_CHUNK=200 NATIVE_OVERLAP=16 \
  /path/to/audio-on-dots/ace-music/pipeline/decode-latent.sh \
  /path/to/native "$VAE" output.latent.f32 decoded
```

Output `decoded/decoded.wav` is PCM16 stereo 48kHz. User supplies valid local model and replay files. For longer tests a 128-frame chunk/16-frame overlap is the default. The wrapper is format conversion plus execution of the designated ACE Music decoder.

Verified one 8s replay using the original model-produced music tokens, exact source latent, same 4-step DiT and seeds. Patched CLI rendered a byte-identical latent in 17.714s wall, exited, then native VAE and format conversion took 22.224s wall. Numerical agreement 97.25dB, max 1 PCM16 LSB. See [logs](results). This does not measure new text-to-music generation or fully native LM/DiT integration.

The patch modifies the MIT-licensed upstream source; attribution and model license remain separate. [ACE Music](https://acemusic.ai).
