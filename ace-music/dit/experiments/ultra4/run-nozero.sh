#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
opts=(DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1)
graph=(DIT_BF_SMALL_FUSE=1 DIT_BF_SPLIT=1 DIT_NORM_FROM=1 DIT_FFN_NORM_Q8=1)
# Poison all default-constructed F32 vector elements before their explicit writes.
# Only numerical exactness is measured here, never timing with poison.
RUNS=2 bash run-velocity.sh f32-poison candidate "${opts[@]}" "${graph[@]}" DIT_NOZERO_F32=1 DIT_POISON_F32=1 DIT_REUSE_F32=1 DIT_POOL_MB=64
python - <<'PY'
import json
r=json.load(open("../dit-ultra2/results/tuned-new-r2-hash.json"));a=json.load(open("results/f32-poison-hash.json"))
print("NaN poison exact",r==a);assert r==a
PY
# Compare graph fusion and allocation options on same fixed input.
export RUNS=4
bash run-velocity.sh f32-new-pool candidate DIT_PROFILE=1 "${opts[@]}" "${graph[@]}" DIT_NOZERO_F32=1 DIT_REUSE_F32=1 DIT_POOL_MB=64
bash run-velocity.sh f32-base-r1 phase3 DIT_PROFILE=1 "${opts[@]}"
bash run-velocity.sh f32-new-graph candidate DIT_PROFILE=1 "${opts[@]}" "${graph[@]}"
bash run-velocity.sh f32-new-nozero candidate DIT_PROFILE=1 "${opts[@]}" "${graph[@]}" DIT_NOZERO_F32=1
python - <<'PY'
import json
names=["f32-new-pool","f32-base-r1","f32-new-graph","f32-new-nozero"]
x=[json.load(open("results/"+n+"-hash.json")) for n in names]
print("all F32 variants exact",all(v==x[0] for v in x));assert all(v==x[0] for v in x)
PY
