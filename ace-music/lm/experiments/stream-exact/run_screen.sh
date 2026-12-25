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
mkdir -p results
run(){ local label="$1" width="$2" steps="$3";shift 3;taskset -c 0-7 python "$MON" "$label" "results/$label" -- env "$@" "$V" "$MODEL" "$IDX" "$FIXTURE" 234 248044 32801 "$steps" "$width" "results/$label.f32"; }
# Exact sequential 128-step replay. Same current legacy kernel and
# target precision, difference only stream packing/kernel selection.
run short-a1 1 128
run short-b1 1 128 LM_STREAM=1
run short-b2 1 128 LM_STREAM=1
run short-a2 1 128
# Optional after sequential validation; prioritise 749-step pair first.
if [ "${RUN_WIDTHS:-0}" != 1 ];then exit 0;fi
# Dedicated small multi-token verifier widths, include actual taps and
# snapshots. Known-future fixture only; not speculative speedup.
export VERIFY_TAPS=1 VERIFY_SNAP=1
for width in 2 3 5;do
 run "w$width-legacy" "$width" 128
 if [ "$width" != 2 ];then run "w$width-legacy-odd" "$width" 128 LM_TILE_ODD=1;fi
 run "w$width-stream" "$width" 128 LM_STREAM=1 LM_TILE_ODD=1
done
