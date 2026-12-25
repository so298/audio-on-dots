#!/bin/sh
# Exact prior native vs persistent-worker candidate, 8-thread ABBA.
# Usage: long_abba.sh MODEL MODEL_INDEX EXISTING_IDS PRIOR_NATIVE CANDIDATE_NATIVE
# Builds no model or audio and samples no tokens.
set -eu
if [ "$#" -ne 5 ];then echo "usage: $0 model.gguf model.idx input.i32 old-binary candidate-binary" >&2;exit 2;fi
MODEL=$1;IDX=$2;FIX=$3;OLD=$4;NEW=$5
mkdir -p ultra-results
# Prevent accidentally overwriting existing archived logs.
if [ -e ultra-results/long-run-order.txt ]; then
    echo "Run in an empty working directory to preserve the previous measured logs." >&2; exit 2
fi
for spec in old-A pool-A pool-B old-B;do
 if [ "${spec%%-*}" = pool ];then bin=$NEW;extra=LM_POOL=1;else bin=$OLD;extra=;fi
 date -u +%FT%TZ | tee -a ultra-results/long-run-order.txt
 echo "start $spec" | tee -a ultra-results/long-run-order.txt
 flock "${ACE_BENCH_LOCK:-/tmp/ace-bench.lock}" timeout 240s env OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=false LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 $extra "$bin" "$MODEL" "$IDX" "$FIX" 234 248044 32801 749 "long-$spec.f32" >"ultra-results/long-$spec.txt" 2>&1
 echo "end $spec exit=0" | tee -a ultra-results/long-run-order.txt
 cat "ultra-results/long-$spec.txt"
done
