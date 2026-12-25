#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
I=${IDX:-../lm-native/model.idx}
F=${IDS:-../lm-native/long-replay/fixture.i32}
D=${DRAFT:-../lm-speculative/draft-local/draft.bf16}
DI=${DIDX:-../lm-speculative/draft-local/draft.idx}
MON=${MONITOR:-../vm-bench/monitor.py}
A=${AUDIT:-./draft-audit-combined-check}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
taskset -c 0-7 python "$MON" combined-branch-check results/combined-branch-check -- env DRAFT_UNSHIFTED_NORM=1 DRAFT_WQ_BITS=8 DRAFT_WQ_GROUP=64 LM_TILE2=1 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1 AUDIT_CHECK=1 "$A" "$T" "$I" "$D" "$DI" "$F" 234 1 5 16 123 sample
