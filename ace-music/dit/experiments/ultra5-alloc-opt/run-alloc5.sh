#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1)
RUNS=2 bash run-velocity.sh alloc5-poison candidate "${opts[@]}" DIT_NOZERO_F32=1 DIT_POISON_F32=1
python - <<'PY'
import json
r=json.load(open("results/reference-hash.json"))
assert json.load(open("results/alloc5-poison-hash.json"))==r
print("global-option allocator poison exact")
PY
export RUNS=3
# Identical binary, startup options fixed before main. Graph/pool flags off.
bash run-velocity.sh alloc5-zero-r1 candidate "${opts[@]}"
bash run-velocity.sh alloc5-nozero-r1 candidate "${opts[@]}" DIT_NOZERO_F32=1
bash run-velocity.sh alloc5-nozero-r2 candidate "${opts[@]}" DIT_NOZERO_F32=1
bash run-velocity.sh alloc5-zero-r2 candidate "${opts[@]}"
python - <<'PY'
import json
r=json.load(open("results/reference-hash.json"))
assert all(json.load(open("results/"+n+"-hash.json"))==r for n in ["alloc5-zero-r1","alloc5-nozero-r1","alloc5-nozero-r2","alloc5-zero-r2"])
print("all allocation variants exact")
PY
