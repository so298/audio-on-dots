#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_FFN_Q5_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1)
export RUNS=3
# Same source/flags/model/input, cold packs then two warm calls per process.
bash run-velocity.sh thp-off-r1 candidate "${opts[@]}"
bash run-velocity.sh thp-on-r1 candidate "${opts[@]}" DIT_WEIGHT_THP=1
bash run-velocity.sh thp-on-r2 candidate "${opts[@]}" DIT_WEIGHT_THP=1
bash run-velocity.sh thp-off-r2 candidate "${opts[@]}"
python - <<'PY'
import json
names=["thp-off-r1","thp-on-r1","thp-on-r2","thp-off-r2"]
r=json.load(open("results/reference-hash.json"))
assert all(json.load(open("results/"+n+"-hash.json"))==r for n in names)
print("all THP outputs exact")
PY
