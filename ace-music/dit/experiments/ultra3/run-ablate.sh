#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
MODEL=${MODEL:-../acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf}
IDX=${IDX:-../dit-opt-ultra/model.idx}
LATENT=${LATENT:-../acemusic-cpp/specialized-30s-15steps-128-16.wav.latent.f32}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_WEIGHT_PACK=1
base='DIT_FFN_FUSE=1,DIT_ATTN_BATCH=4,DIT_CACHE_BF_WINDOW=1,DIT_ROPE_CACHE=1,DIT_GDN_CONST=1,DIT_PANEL_ACC=1,DIT_PAIR_ACC=1,DIT_PAIR_KBLOCK=2'
run(){ label="$1";a="$2";b="$3";python "$MONITOR" "$label" "results/$label" -- ./velocity-ablate "$MODEL" "$IDX" "$LATENT" "$a" "$b" "${PAIRS:-3}";}
# each exact pair is a separate lock acquisition. No weights duplicated.
run ablate-gdn "$base" "$base,DIT_GDN_FUSE=1,DIT_GDN_REVERSE=1"
run ablate-headgroup "$base" "$base,DIT_ATTN_HEADGROUP=1"
run ablate-graph-all "$base" "$base,DIT_GDN_FUSE=1,DIT_GDN_REVERSE=1,DIT_ATTN_HEADGROUP=1"
# only if more investigation necessary
if [ "${EXTRA:-0}" = 1 ];then
 run ablate-scanpair "$base" "$base,DIT_SCAN_PAIR=1"
 run ablate-noffn "$base" "${base/DIT_FFN_FUSE=1,/}"
 run ablate-noacc "$base" "${base/DIT_PANEL_ACC=1,DIT_PAIR_ACC=1,DIT_PAIR_KBLOCK=2/}"
 run ablate-norope-window "$base" "${base/DIT_CACHE_BF_WINDOW=1,DIT_ROPE_CACHE=1,/}"
fi
