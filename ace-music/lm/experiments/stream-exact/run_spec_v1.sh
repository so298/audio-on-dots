#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=${TARGET:?set TARGET to authorized target GGUF}
I=${IDX:?set IDX to its generated model index}
F=${IDS:?set IDS to local replay token IDs}
D=${DRAFT:?set DRAFT to local draft BF16}
DI=${DIDX:?set DIDX to local draft model index}
MON=${MONITOR:-../../../profiles/vm-scaling/lm/monitor.py}
V=${TARGET_VERIFY:-./target-verify-stream}
A=${AUDIT:-./draft-audit-stream-v1}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM_TILE8=1 LM_STREAM=1
export DRAFT_UNSHIFTED_NORM=1 DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1 AUDIT_CHECK=1
run(){ local label="$1";shift;taskset -c 0-7 python "$MON" "$label" "results/$label" -- "$@"; }
run spec-v1-control-a "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/spec-v1-control-a.f32
run spec-v1-q8-k1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
if [ "${SPEC_K2:-0}" = 1 ];then run spec-v1-q8-k2 env LM_TILE_ODD=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 2 32 16 123 sample;fi
run spec-v1-control-b "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/spec-v1-control-b.f32
