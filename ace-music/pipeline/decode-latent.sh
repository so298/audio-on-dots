#!/bin/sh
# Use the existing model's native VAE. Accept an already-rendered DiT latent.
set -eu
if [ "$#" -ne 4 ]; then
    echo "usage: $0 NATIVE_DECODER_DIR MODEL.gguf LATENT.f32 OUTPUT_DIR" >&2
    exit 2
fi
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
native=$1 model=$2 latent=$3 out=$4
mkdir -p "$out"
bytes=$(wc -c < "$latent")
[ "$bytes" -gt 0 ] && [ "$((bytes % 512))" -eq 0 ] || { echo 'invalid 128-channel latent size' >&2; exit 2; }
frames=$((bytes / 512))
python3 "$native/index_gguf.py" "$model" > "$out/model.idx"
OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OMP_DYNAMIC=FALSE NATIVE_CHUNK=${NATIVE_CHUNK:-128} NATIVE_OVERLAP=${NATIVE_OVERLAP:-16} "${NATIVE_BIN:-$native/native-fast}" "$model" "$out/model.idx" "$latent" "$out/decoded-planar.f32" "$frames" 1
OPENBLAS_NUM_THREADS=1 python3 "$here/planar_to_wav.py" "$out/decoded-planar.f32" "$out/decoded.wav"
