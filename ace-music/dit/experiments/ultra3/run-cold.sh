#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export RUNS=2
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2)
# Same phase3 binary, identical graph flags; only cold packing differs.
bash run-velocity.sh cold-pack-r1 candidate "${opts[@]}" DIT_WEIGHT_PACK=1
bash run-velocity.sh cold-base-r1 candidate "${opts[@]}"
bash run-velocity.sh cold-base-r2 candidate "${opts[@]}"
bash run-velocity.sh cold-pack-r2 candidate "${opts[@]}" DIT_WEIGHT_PACK=1
python - <<'PY'
import json
a=[json.load(open("results/"+x+"-hash.json")) for x in("cold-pack-r1","cold-base-r1","cold-base-r2","cold-pack-r2")]
print("cold pack exact",all(x==a[0] for x in a));assert all(x==a[0] for x in a)
PY
