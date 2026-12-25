#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-../acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf}
IDX=${IDX:-../dit-opt-ultra/model.idx}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 DIT_TURN=2 DIT_PAIR=1 DIT_PAIR_KBLOCK=2 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_WEIGHT_PACK=1
python "$MONITOR" q5ffn-local results/q5ffn-local -- ./q5ffn-bench "$MODEL" "$IDX" 8 930
# Tail and pad paths that differ from 930 tokens; actual model weights.
python "$MONITOR" q5ffn-tail results/q5ffn-tail -- ./q5ffn-bench "$MODEL" "$IDX" 2 49
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1)
# Preserve phase4's debug write-first audit; exact hash is checked.
graph=(DIT_BF_SMALL_FUSE=1 DIT_BF_SPLIT=1 DIT_NORM_FROM=1 DIT_FFN_NORM_Q8=1)
RUNS=2 bash run-velocity.sh q5ffn-poison candidate "${opts[@]}" "${graph[@]}" DIT_NOZERO_F32=1 DIT_POISON_F32=1 DIT_FFN_Q5_FUSE=1
python - <<'PY'
import json
a=json.load(open("results/q5ffn-poison-hash.json"));b=json.load(open("results/reference-hash.json"))
print("q5ffn poison exact",a==b);assert a==b
PY
