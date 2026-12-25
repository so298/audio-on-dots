#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
TARGET=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
IDX=${IDX:-../lm-native/model.idx}
IDS=${IDS:-../lm-native/long-replay/fixture.i32}
DRAFT=${DRAFT:-../lm-speculative/draft-local/draft.bf16}
DIDX=${DIDX:-../lm-speculative/draft-local/draft.idx}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
export DRAFT_UNSHIFTED_NORM=1 DRAFT_PROFILE=1 DRAFT_TRACE=1 AUDIT_CHECK=1
unset DRAFT_TILE_BF16 DRAFT_ROW_BLOCK DRAFT_FUSE_KV DRAFT_FUSE_GATE DRAFT_FUSE_ELT DRAFT_DIRECT_MARKOV DRAFT_ROPE_CACHE
run(){
  mode="$1"; k="$2"; shift 2
  label="$mode-k$k"
  taskset -c 0-7 python "$MONITOR" "$label" "results/$label" -- env "$@" ./draft-audit-opt "$TARGET" "$IDX" "$DRAFT" "$DIDX" "$IDS" 234 "$k" 32 16 123 sample
}
if [ "${1:-}" = "smoke" ];then
  run baseline 4
  run all 4 DRAFT_ROW_BLOCK=1 DRAFT_FUSE_KV=1 DRAFT_FUSE_GATE=1 DRAFT_FUSE_ELT=1 DRAFT_DIRECT_MARKOV=1 DRAFT_ROPE_CACHE=1
else
  run baseline 1
  run all 1 DRAFT_ROW_BLOCK=1 DRAFT_FUSE_KV=1 DRAFT_FUSE_GATE=1 DRAFT_FUSE_ELT=1 DRAFT_DIRECT_MARKOV=1 DRAFT_ROPE_CACHE=1
  run tiled 4 DRAFT_TILE_BF16=1
  run rows 4 DRAFT_ROW_BLOCK=1
  run fused 4 DRAFT_FUSE_KV=1 DRAFT_FUSE_GATE=1 DRAFT_FUSE_ELT=1 DRAFT_DIRECT_MARKOV=1 DRAFT_ROPE_CACHE=1
fi
