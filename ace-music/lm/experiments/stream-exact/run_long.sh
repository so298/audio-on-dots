#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:?set MODEL to authorized target GGUF}
IDX=${IDX:?set IDX to its generated model index}
FIXTURE=${FIXTURE:?set FIXTURE to local replay token IDs}
MON=${MONITOR:-../../../profiles/vm-scaling/lm/monitor.py}
V=${VERIFY:-./target-verify-stream}
export OMP_NUM_THREADS=8 AM_CPU_THREADS=8 OMP_DYNAMIC=FALSE LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1
unset LM_STREAM LM_STREAM_TILE8 LM_TILE_ODD VERIFY_TAPS VERIFY_SNAP
run(){ local label="$1";shift;taskset -c 0-7 python "$MON" "$label" "results/$label" -- env "$@" "$V" "$MODEL" "$IDX" "$FIXTURE" 234 248044 32801 749 1 "results/$label.f32"; }
run long-a1
run long-b1 LM_STREAM=1
run long-b2 LM_STREAM=1
run long-a2
