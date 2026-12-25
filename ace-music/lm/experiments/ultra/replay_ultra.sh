#!/bin/sh
# Existing authorized fixture only; 234-prefix, 749 one-token calls, full music head.
# Usage: replay_ultra.sh MODEL INDEX EXISTING_IDS OUT_DIR
set -eu
if [ "$#" -ne 4 ];then echo "usage: $0 model.gguf model.idx input.i32 output-dir" >&2;exit 2;fi
model=$1;index=$2;ids=$3;out=$4
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
# Select via EXPERIMENT_FLAGS='LM_BITS=1' etc. Exact 8-thread reference remains flags empty.
# env variable assignments only; shell word splitting is intentional, no eval.
flock "${ACE_BENCH_LOCK:-/tmp/ace-bench.lock}" env OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=false LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 ${EXPERIMENT_FLAGS:-} "${NATIVE_BIN:-$here/replay-ultra}" "$model" "$index" "$ids" 234 248044 32801 "${STEPS:-749}" "$out/logits.f32" 2>"$out/timing.txt"
cat "$out/timing.txt"
