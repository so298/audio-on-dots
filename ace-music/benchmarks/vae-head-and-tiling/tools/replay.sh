#!/usr/bin/env bash
# Replays an existing latent with the user-supplied checkpoint. No generation.
set -euo pipefail
if (( $# != 9 )); then echo "usage: $0 LABEL NATIVE_BIN MODEL IDX LATENT FRAMES CHUNK HEAD RESULT_DIR" >&2; exit 2; fi
label=$1; bin=$2; model=$3; idx=$4; input=$5; frames=$6; chunk=$7; head=$8; dir=$9
[[ $head == direct || $head == onednn ]]
mkdir -p "$dir"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OPENBLAS_NUM_THREADS=1
export NATIVE_TRIM="${NATIVE_TRIM:-off}"
export NATIVE_CHUNK="$chunk" NATIVE_OVERLAP=16 NATIVE_HEAD="$head" PROFILE_OPS=1
unset NATIVE_MATH
python3 "$(dirname "$0")/monitor.py" "$label" "$dir/$label" -- "$bin" "$model" "$idx" "$input" "$dir/$label.f32" "$frames" 1
