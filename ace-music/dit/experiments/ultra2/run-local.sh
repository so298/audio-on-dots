#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
MODEL=${MODEL:-../acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf}
IDX=${IDX:-../dit-opt-ultra/model.idx}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1
python "$MONITOR" quant-unit results/quant-unit -- ./quant-test
for what in pack ffn gemm scan attn;do
  python "$MONITOR" "local-$what" "results/local-$what" -- ./local-bench "$what" "$MODEL" "$IDX" || true
done
