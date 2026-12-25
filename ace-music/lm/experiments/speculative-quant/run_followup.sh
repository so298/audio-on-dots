#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
I=${IDX:-../lm-native/model.idx}
F=${IDS:-../lm-native/long-replay/fixture.i32}
D=${DRAFT:-../lm-speculative/draft-local/draft.bf16}
DI=${DIDX:-../lm-speculative/draft-local/draft.idx}
MON=${MONITOR:-../vm-bench/monitor.py}
A=${AUDIT:-./draft-audit-quant-v4}
V=${TARGET_VERIFY:-./target-verify-v4}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
unset DRAFT_TILE_BF16 DRAFT_WQ_BITS DRAFT_WQ_GROUP DRAFT_MARKOV_BITS DRAFT_FC_BITS DRAFT_ATTN_BITS DRAFT_MLP_BITS DRAFT_Q_GROUPED DRAFT_TEMP DRAFT_TEMP_SCAN AUDIT_CHECK LM_TILE2
export DRAFT_UNSHIFTED_NORM=1
run(){ local label="$1";shift;taskset -c 0-7 python "$MON" "$label" "results/$label" -- "$@"; }
# Isolate B=2 target packed projection, with identical snapshots/taps.
export VERIFY_TAPS=1 VERIFY_SNAP=1
run target-w2-tile1 "$V" "$T" "$I" "$F" 234 248044 32801 128 2 results/target-w2-tile1.f32
run target-w2-tile2 env LM_TILE2=1 "$V" "$T" "$I" "$F" 234 248044 32801 128 2 results/target-w2-tile2.f32
unset VERIFY_TAPS VERIFY_SNAP
# Aligned/vector quantization, same actual proposal q as before. The scan
# is diagnostic, outside measured round stages; report separately.
run k1-q8-aligned-scan env DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 DRAFT_TEMP_SCAN=1 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
# Hybrid: Q4 MLP, Q8 attention/feature/Markov. No target tiling.
run k1-hybrid env DRAFT_WQ_BITS=4 DRAFT_ATTN_BITS=8 DRAFT_FC_BITS=8 DRAFT_MARKOV_BITS=8 DRAFT_WQ_GROUP=64 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
# Actual q8 candidate with exact target B=2, no temperature scan.
run k1-q8-tile2 env DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 LM_TILE2=1 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 32 16 123 sample
run k2-q8-tile2 env DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 LM_TILE2=1 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 2 32 16 123 sample
