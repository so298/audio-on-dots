#!/usr/bin/env bash
set -euo pipefail
# Use only pre-existing replay JSON with original plan/codes/seeds.
if [ "$#" -ne 7 ]; then
  echo "usage: $0 MONITOR.py DIT-REPLAY MODEL INDEX REPLAY.json PREFIX baseline|ultra" >&2; exit 2
fi
monitor="$1"; exe="$2"; model="$3"; index="$4"; request="$5"; prefix="$6"; mode="$7"
export AM_CPU_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
unset AM_DIT_NATIVE_INDEX DIT_PROFILE DIT_DUMP DIT_FORCE_INPUT DIT_TURN DIT_PAIR DIT_SCAN_VALUES DIT_NORM_VECTOR
if [ "$mode" = ultra ]; then
  export AM_DIT_NATIVE_INDEX="$index"
elif [ "$mode" != baseline ]; then
  exit 2
fi
python "$monitor" "$mode" "$prefix" -- "$exe" "$model" "$request" "$prefix.f32"
if [ "$mode" = ultra ]; then
  grep -q '\[DiT Ultra\] Native CPU backend' "$prefix.log" || {
      echo "Native backend not selected" >&2; exit 4;
  }
fi
