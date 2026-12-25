#!/usr/bin/env bash
# Reproducible fixture-based benchmark only; no new audio or free generation.
set -eu
cd "$(dirname "$0")"
TARGET=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
IDX=${IDX:-../lm-native/model.idx}
IDS=${IDS:-../lm-native/long-replay/fixture.i32}
DRAFT=${DRAFT:-draft-local/draft.bf16}
DIDX=${DIDX:-draft-local/draft.idx}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
mkdir -p results
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8
export LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
run(){ local label="$1"; shift; taskset -c 0-7 python "$MONITOR" "$label" "results/$label" -- "$@"; }
run rollback ./rollback-check "$TARGET" "$IDX" "$IDS" || true
if [ -f "$DIDX" ];then
  run audit-k4-sample ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 4 12 8 42 sample
fi
# Matched original fixture prefix/steps. Width 1 is sequential.
# All wider runs capture real rollback snapshots and taps.
for width in 1 4 8; do
  if [ "$width" = 1 ];then unset VERIFY_TAPS VERIFY_SNAP;else export VERIFY_TAPS=1 VERIFY_SNAP=1;fi
  run "verify-w$width" ./target-verify "$TARGET" "$IDX" "$IDS" 234 248044 32801 64 "$width" "results/verify-w$width.f32"
done
unset VERIFY_TAPS VERIFY_SNAP
if [ -f "$DIDX" ];then
  # 12 independent held-out contexts, same stride. Actual proposals with
  # stochastic correction or greedy commit (not batched known future IDs).
  for k in 2 8;do
    run "audit-k$k-sample" ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 "$k" 12 8 42 sample
  done
  run audit-k4-greedy ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 4 12 8 42 greedy
fi
# Optional bounded follow-up: alternative proposal conventions never change
# target p. Rebuild draft-audit from current source for these.
if [ -f "$DIDX" ] && [ "${RUN_ALTERNATIVES:-0}" = 1 ];then
  run audit-k4-tiled env DRAFT_TILE_BF16=1 AUDIT_CHECK=1 ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 4 12 8 42 sample
  run audit-k4-unshifted env DRAFT_TILE_BF16=1 DRAFT_UNSHIFTED_NORM=1 AUDIT_CHECK=1 ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 4 12 8 42 sample
fi
if [ -f "$DIDX" ] && [ "${RUN_WIDE:-0}" = 1 ];then
  run verify-repeat1-w1 ./target-verify "$TARGET" "$IDX" "$IDS" 234 248044 32801 128 1 results/verify-repeat1-w1.f32
  for k in 1 2 4;do
    run "audit-wide-k$k-unshifted" env DRAFT_UNSHIFTED_NORM=1 ./draft-audit "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 "$k" 32 16 123 sample
  done
  run verify-repeat2-w1 ./target-verify "$TARGET" "$IDX" "$IDS" 234 248044 32801 128 1 results/verify-repeat2-w1.f32
fi
