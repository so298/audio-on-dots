#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1)
RUNS=3 bash run-velocity.sh strict5-q5-hash candidate DIT_PROFILE=1 "${opts[@]}" DIT_FFN_Q5_FUSE=1
python - <<'PY'
import json
a=json.load(open("results/strict5-q5-hash-hash.json"));b=json.load(open("results/reference-hash.json"))
print("strict5 full exact",a==b);assert a==b
PY
PAIRS=4 bash run-ablate.sh
