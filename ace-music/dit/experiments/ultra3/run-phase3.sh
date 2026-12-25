#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export RUNS=4
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2)
graph=(DIT_ATTN_HEADGROUP=1 DIT_GDN_FUSE=1 DIT_GDN_REVERSE=1)
# Exact same previous phase2 tuned flags; only phase3 cold pack + graph added.
bash run-velocity.sh phase3-new-r1 candidate DIT_PROFILE=1 "${opts[@]}" DIT_WEIGHT_PACK=1 "${graph[@]}"
bash run-velocity.sh phase3-base-r1 phase2 DIT_PROFILE=1 "${opts[@]}"
python - <<'PY'
import json
a=json.load(open("results/phase3-new-r1-hash.json"));b=json.load(open("results/phase3-base-r1-hash.json"))
print("phase3 exact",a==b);assert a==b
PY
