#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${MODEL:?set MODEL to existing local GGUF}"
: "${IDX:?set IDX to local tensor index}"
MONITOR=${MONITOR:-monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 DIT_TURN=2 DIT_PAIR=1 DIT_QUANT_FAST=1 DIT_NOZERO=1
mkdir -p results/asm results/group results/compact
for m in unit pair turn;do python "$MONITOR" "asm-$m" "results/asm/asm-$m" -- ./asm-bench "$MODEL" "$IDX" "$m";done
for m in single pair;do python "$MONITOR" "group-$m" "results/group/group-$m" -- ./group-bench "$MODEL" "$IDX" "$m";done
python "$MONITOR" compact-q5 results/compact/compact-q5 -- ./compact-bench "$MODEL" "$IDX"
for d in asm group compact;do python summarize.py "results/$d";done
