#!/usr/bin/env bash
set -euo pipefail
# Existing model and existing latent only. No generated content or weights in this repo.
if (( $#!=11 )); then
 echo "usage: $0 LABEL BIN MODEL IDX LATENT FRAMES CHUNK STRIP_ROWS FIRST_BLOCK INPLACE_MODE RESULT_DIR" >&2;exit 2
fi
label=$1 bin=$2 model=$3 idx=$4 lat=$5 frames=$6 chunk=$7 strip=$8 first=$9 mode=${10} dir=${11}
mkdir -p "$dir"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
export PROFILE_OPS=1 NATIVE_HEAD=direct NATIVE_TRIM=off NATIVE_CHUNK="$chunk" NATIVE_OVERLAP=16
export NATIVE_TAIL_STRIP="$strip" NATIVE_TAIL_FROM="$first" NATIVE_INPLACE_PHASE="$mode"
unset NATIVE_MATH
python3 "$(dirname "$0")/monitor.py" "$label" "$dir/$label" -- "$bin" "$model" "$idx" "$lat" "$dir/$label.f32" "$frames" 1
