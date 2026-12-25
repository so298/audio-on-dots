#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
I=${IDX:-../lm-native/model.idx}
F=${IDS:-../lm-native/long-replay/fixture.i32}
D=${DRAFT:-../lm-speculative/draft-local/draft.bf16}
DI=${DIDX:-../lm-speculative/draft-local/draft.idx}
MON=${MONITOR:-../vm-bench/monitor.py}
V=${TARGET_VERIFY:-../lm-speculative/target-verify}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
unset DRAFT_TILE_BF16 DRAFT_WQ_BITS DRAFT_WQ_GROUP DRAFT_MARKOV_BITS DRAFT_FC_BITS DRAFT_Q_GROUPED AUDIT_CHECK
export DRAFT_UNSHIFTED_NORM=1
mkdir -p results
run(){ local label="$1";shift;taskset -c 0-7 python "$MON" "$label" "results/$label" -- "$@"; }
run control1 "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/control1.f32
for tag in bf16-a q8-g64 q4-g64 bf16-b;do
  case "$tag" in bf16*) bits=0;;q8*)bits=8;;q4*)bits=4;;esac
  run "k1-$tag" env DRAFT_WQ_BITS="$bits" DRAFT_WQ_GROUP=64 AUDIT_CHECK=1 ./draft-audit-quant "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
done
run control2 "$V" "$T" "$I" "$F" 234 248044 32801 128 1 results/control2.f32
