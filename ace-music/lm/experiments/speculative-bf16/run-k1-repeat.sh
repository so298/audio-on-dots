#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
TARGET=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
IDX=${IDX:-../lm-native/model.idx}; IDS=${IDS:-../lm-native/long-replay/fixture.i32}
DRAFT=${DRAFT:-../lm-speculative/draft-local/draft.bf16}; DIDX=${DIDX:-../lm-speculative/draft-local/draft.idx}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
export DRAFT_UNSHIFTED_NORM=1 DRAFT_PROFILE=1 DRAFT_TRACE=1 AUDIT_CHECK=1
unset DRAFT_TILE_BF16 DRAFT_ROW_BLOCK DRAFT_FUSE_KV DRAFT_FUSE_GATE DRAFT_FUSE_ELT DRAFT_DIRECT_MARKOV DRAFT_ROPE_CACHE VERIFY_SKIP_FINAL VERIFY_PARALLEL_KEEP
run(){
 label="$1"; shift
 taskset -c 0-7 python "$MONITOR" "$label" "results/$label" -- env "$@" ./draft-audit-snap "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 1 32 16 123 sample
}
opt=(DRAFT_ROW_BLOCK=1 DRAFT_FUSE_KV=1 DRAFT_FUSE_GATE=1 DRAFT_FUSE_ELT=1 DRAFT_DIRECT_MARKOV=1 DRAFT_ROPE_CACHE=1)
# reverse order versus first K1 pair
run repeat-all-k1 "${opt[@]}"
run repeat-base-k1
run snap-all-k1 "${opt[@]}" VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1
