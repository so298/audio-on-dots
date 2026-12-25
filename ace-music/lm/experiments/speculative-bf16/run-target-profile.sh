#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
TARGET=${TARGET:-../acemusic-cpp/models/ACE-Music-V1-Flash-lm-Q5_K_M.gguf}
IDX=${IDX:-../lm-native/model.idx}; IDS=${IDS:-../lm-native/long-replay/fixture.i32}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE AM_CPU_THREADS=8 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8
unset VERIFY_SKIP_FINAL VERIFY_PARALLEL_KEEP
run(){
  label="$1";width="$2";shift 2
  taskset -c 0-7 python "$MONITOR" "$label" "results/$label" -- env "$@" ./target-profile "$TARGET" "$IDX" "$IDS" 234 "$width" 16
}
# alternate process order to reduce warm-up/VM drift bias.
run verifier-base-w2 2
run verifier-snap-w2 2 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1
run verifier-snap-w3 3 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1
run verifier-base-w3 3
run verifier-base-w5 5
run verifier-snap-w5 5 VERIFY_SKIP_FINAL=1 VERIFY_PARALLEL_KEEP=1
