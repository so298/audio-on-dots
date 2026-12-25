#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
I=${IDX:-../lm-native/model.idx}
F=${IDS:-../lm-native/long-replay/fixture.i32}
D=${DRAFT:-../lm-speculative/draft-local/draft.bf16}
DI=${DIDX:-../lm-speculative/draft-local/draft.idx}
MON=${MONITOR:-../vm-bench/monitor.py}
V=${TARGET_VERIFY:-./target-verify-v4}
A=${AUDIT:-./draft-audit-combined}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
unset LM_TILE2 VERIFY_SKIP_FINAL VERIFY_PARALLEL_KEEP VERIFY_TAPS VERIFY_SNAP
export DRAFT_UNSHIFTED_NORM=1
run(){ local label="$1";shift;taskset -c 0-7 python "$MON" "$label" "results/$label" -- "$@"; }
run control3 "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/control3.f32
run k1-q8-combined env DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 LM_TILE2=1 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
run control4 "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/control4.f32
