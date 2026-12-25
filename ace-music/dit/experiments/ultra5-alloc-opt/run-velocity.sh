#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ "$#" -lt 2 ]; then echo "usage: $0 label baseline|candidate [NAME=value ...]";exit 2;fi
label="$1";mode="$2";shift 2
MODEL=${MODEL:-../acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf}
IDX=${IDX:-../dit-opt-ultra/model.idx}
LATENT=${LATENT:-../acemusic-cpp/specialized-30s-15steps-128-16.wav.latent.f32}
MONITOR=${MONITOR:-../vm-bench/monitor.py}
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1 DIT_TIME=0.55
unset DIT_PROFILE DIT_DUMP DIT_FORCE_INPUT DIT_QUANT_FAST DIT_NOZERO DIT_DIRECT_QPACK DIT_FFN_FUSE DIT_ATTN_BATCH DIT_SCAN_PAIR DIT_PANEL_ACC DIT_PAIR_ACC DIT_TURN_ACC DIT_PAIR_KBLOCK DIT_PAIR_M DIT_PAIR_TBLOCK DIT_FFN_TBLOCK DIT_MTILE DIT_KBLOCK DIT_TBLOCK DIT_OC_GROUPS DIT_TURN_TBLOCK DIT_TURN_M DIT_TURN_KBLOCK DIT_GROUPS DIT_SCAN_ROWS DIT_CACHE_BF_WINDOW DIT_ROPE_CACHE DIT_GDN_CONST DIT_WEIGHT_PACK DIT_ATTN_HEADGROUP DIT_GDN_FUSE DIT_GDN_REVERSE DIT_NOZERO_F32 DIT_POISON_F32 DIT_REUSE_F32 DIT_POOL_MB DIT_BF_SMALL_FUSE DIT_BF_SPLIT DIT_NORM_FROM DIT_FFN_NORM_Q8 DIT_FFN_Q5_FUSE
case "$mode" in baseline) EXE=../dit-opt-ultra/native-final;; phase2) EXE=../dit-ultra2/native-ultra2;; phase3) EXE=../dit-ultra3-pack/native-ultra3;; candidate) EXE=./native-alloc5;; *)exit 2;; esac
mkdir -p raw results
prefix="raw/$label"
python "$MONITOR" "$label" "results/$label" -- env "$@" "$EXE" "$MODEL" "$IDX" "$LATENT" 750 166 12 8 "${RUNS:-4}" "$prefix" -
python - "$prefix" "results/$label-hash.json" <<'PYHASH'
import hashlib,json,sys
from pathlib import Path
p,out=sys.argv[1:]
d={}
for s in ["prompt","lyric","vel"]:
 f=Path(p+"."+s);x=f.read_bytes();d[s]={"bytes":len(x),"sha256":hashlib.sha256(x).hexdigest()}
 f.unlink()
Path(out).write_text(json.dumps(d,indent=2)+"\n")
PYHASH
