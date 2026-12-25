#!/usr/bin/env bash
# Experimental F4 path, existing checkpoint and authorized latent only.
# Raw numerical output remains in RESULT_DIR and is not part of this source release.
set -euo pipefail
if (( $#!=7 ));then echo "usage: $0 LABEL BIN MODEL IDX LATENT FRAMES RESULT_DIR" >&2;exit 2;fi
label=$1 bin=$2 model=$3 idx=$4 lat=$5 frames=$6 dir=$7
mkdir -p "$dir"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OPENBLAS_NUM_THREADS=1
export NATIVE_HEAD=direct NATIVE_TRIM=off NATIVE_OVERLAP=16 PROFILE_OPS=1 PROFILE_WINO=1
export NATIVE_CHUNK="${NATIVE_CHUNK:-383}" NATIVE_TAIL_FROM=2 NATIVE_TAIL_STRIP=768 NATIVE_FREQ_STRIP=0 NATIVE_INPLACE_PHASE=1
export NATIVE_PACK_DIRECT=1 NATIVE_SHARE_PACKED=1 NATIVE_DROP_PACKED_WEIGHTS=1 NATIVE_FINAL_FUSE=2
export NATIVE_ARENA_MIB="${NATIVE_ARENA_MIB:-2560}" NATIVE_ARENA_HUGE=1 NATIVE_POOL_MIB=0
export NATIVE_WINO_BATCH=23456 NATIVE_WINO_PHASE=23456 NATIVE_WINO_VARIANT=f4 NATIVE_WINO_PHASE_VARIANT=f4 NATIVE_WINO_TILES=2048
unset NATIVE_MATH
mon="$(dirname "$0")/../../../vae-exact-v2/tools/monitor.py"
python3 "$mon" "$label" "$dir/$label" -- "$bin" "$model" "$idx" "$lat" "$dir/$label.f32" "$frames" 1
