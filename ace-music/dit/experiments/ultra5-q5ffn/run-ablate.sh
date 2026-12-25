#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-../acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf}
IDX=${IDX:-../dit-opt-ultra/model.idx}
LATENT=${LATENT:-../acemusic-cpp/specialized-30s-15steps-128-16.wav.latent.f32}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_WEIGHT_PACK=1
base='DIT_FFN_FUSE=1,DIT_ATTN_BATCH=4,DIT_CACHE_BF_WINDOW=1,DIT_ROPE_CACHE=1,DIT_GDN_CONST=1,DIT_PANEL_ACC=1,DIT_PAIR_ACC=1,DIT_PAIR_KBLOCK=2'
g4='DIT_BF_SMALL_FUSE=1,DIT_BF_SPLIT=1,DIT_NORM_FROM=1,DIT_FFN_NORM_Q8=1'
run(){ label="$1";a="$2";b="$3";python "$MONITOR" "$label" "results/$label" -- ./velocity-ablate "$MODEL" "$IDX" "$LATENT" "$a" "$b" "${PAIRS:-4}";}
run ablate-phase4 "$base" "$base,$g4"
run ablate-q5ffn "$base,$g4" "$base,$g4,DIT_FFN_Q5_FUSE=1"
