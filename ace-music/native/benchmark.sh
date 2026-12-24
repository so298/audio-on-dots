#!/bin/sh
# Usage: benchmark.sh MODEL.gguf INPUT.latent.f32 BASELINE.wav OUTPUTDIR
# Run in an exclusive CPU slot; no automatic external downloads.
set -eu
if [ "$#" -ne 4 ]; then echo "usage: $0 model.gguf latent.f32 baseline.wav outputdir" >&2; exit 2; fi
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
model=$1; latent=$2; baseline=$3; out=$4; mkdir -p "$out"
python3 "$here/index_gguf.py" "$model" > "$out/model.idx"
frames=$(($(wc -c < "$latent") / 512))
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PROFILE_OPS=1 "${NATIVE_BIN:-$here/native}" "$model" "$out/model.idx" "$latent" "$out/output.f32" "$frames" "${REPS:-2}" 2>"$out/timing.log"
OPENBLAS_NUM_THREADS=1 python3 "$here/compare.py" "$baseline" "$out/output.f32" >"$out/accuracy.txt"
grep -E '^threads=|^pass=|^total=' "$out/timing.log"; cat "$out/accuracy.txt"
