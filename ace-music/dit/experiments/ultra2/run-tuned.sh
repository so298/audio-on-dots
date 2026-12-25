#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export RUNS=4
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2)
# Tuned: restore previous Q6 M16 token-lane and single-row GDN scan, direct
# pack disabled except producer-fused SwiGLU. Reverse order vs first screen.
bash run-velocity.sh tuned-new-r2 candidate DIT_PROFILE=1 "${opts[@]}"
bash run-velocity.sh tuned-base-r2 baseline DIT_PROFILE=1
python - <<'PY'
import json
r=json.load(open("results/tuned-base-r2-hash.json"));a=json.load(open("results/tuned-new-r2-hash.json"))
print("tuned exact",r==a)
assert r==a
PY
