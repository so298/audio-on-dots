#!/bin/bash
# SPDX-License-Identifier: MIT
# Same existing model latent; no LM or DiT sampling.
set -euo pipefail
if [ "$#" -ne 6 ]; then
 echo "usage: $0 NATIVE_FAST MODEL.gguf MODEL.idx EXISTING_LATENT.f32 NEW_OUT_DIR FRAMES(200|750)" >&2; exit 2
fi
native=$1 model=$2 index=$3 latent=$4 out=$5 frames=$6
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
[ ! -e "$out" ] || { echo "Use a new output directory" >&2; exit 2; }
mkdir -p "$out"
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=FALSE NATIVE_OVERLAP=16
if [ "$frames" = 200 ]; then
 export NATIVE_CHUNK=200; keys=(4-a 8-a 6-a 6-b 8-b 4-b)
elif [ "$frames" = 750 ]; then
 export NATIVE_CHUNK=128; keys=(8-long 6-long)
else
 echo "frames must be 200 or 750" >&2; exit 2
fi
for k in "${keys[@]}"; do
 n=${k%-*}; export OMP_NUM_THREADS="$n" AM_CPU_THREADS="$n"
 python3 "$here/../monitor.py" "vae-$frames-$k" "$out/$k" -- "$native" "$model" "$index" "$latent" "$out/$k.f32" "$frames" 1
done
sha256sum "$out"/*.f32 > "$out/hashes.txt"
