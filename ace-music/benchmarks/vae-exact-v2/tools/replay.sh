#!/usr/bin/env bash
# Existing model and existing latent only. All raw output stays in RESULT_DIR, do not commit.
set -euo pipefail
if (( $#!=7 ));then echo "usage: $0 LABEL BIN MODEL IDX LATENT FRAMES RESULT_DIR" >&2;exit 2;fi
label=$1 bin=$2 model=$3 idx=$4 lat=$5 frames=$6 dir=$7
mkdir -p "$dir"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OPENBLAS_NUM_THREADS=1
export NATIVE_HEAD=direct NATIVE_TRIM=off NATIVE_OVERLAP=16 PROFILE_OPS=1
export NATIVE_CHUNK="${NATIVE_CHUNK:-383}" NATIVE_TAIL_FROM=4 NATIVE_TAIL_STRIP=512 NATIVE_FREQ_STRIP=80 NATIVE_INPLACE_PHASE=1
export NATIVE_PACK_DIRECT=1 NATIVE_SHARE_PACKED=1 NATIVE_DROP_PACKED_WEIGHTS=1 NATIVE_FINAL_FUSE=2
export NATIVE_ARENA_MIB="${NATIVE_ARENA_MIB:-1280}" NATIVE_ARENA_HUGE=1 NATIVE_POOL_MIB=0
unset NATIVE_MATH
python3 "$(dirname "$0")/monitor.py" "$label" "$dir/$label" -- "$bin" "$model" "$idx" "$lat" "$dir/$label.f32" "$frames" 1
