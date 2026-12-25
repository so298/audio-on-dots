#!/usr/bin/env bash
# Same-source paired A/B/B/A target replay. Experiment/control flags passed
# as explicit shell words KEY=VALUE (not evaluated as code).
set -euo pipefail
cd "$(dirname "$0")"
label=${LABEL:?set LABEL}
steps=${STEPS:-128}
width=${WIDTH:-1}
MODEL=${MODEL:?set MODEL to authorized target GGUF}
IDX=${IDX:?set IDX to its generated model index}
FIXTURE=${FIXTURE:?set FIXTURE to local replay token IDs}
MON=${MONITOR:-../../../profiles/vm-scaling/lm/monitor.py}
V=${VERIFY:-./target-verify-tune}
export OMP_NUM_THREADS=${WORKERS:-8} AM_CPU_THREADS=${WORKERS:-8} OMP_DYNAMIC=FALSE LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM=1
unset LM_STREAM_TILE8 LM_TILE_ODD LM_STREAM_CORR5 LM_STREAM_CORR6 LM_STREAM_PREP_SUMS LM_STREAM_SIGNED_LO LM_STREAM_MASK5 LM_STREAM_MASK6 LM_STREAM_PREFETCH LM_STREAM_PREFETCH_STRIDE LM_STREAM_PREFETCH_T0 LM_STREAM_Q5_GROUP LM_STREAM_Q6_GROUP VERIFY_TAPS VERIFY_SNAP
if [ "$width" != 1 ];then export VERIFY_TAPS=1 VERIFY_SNAP=1 LM_TILE_ODD=1;fi
read -ra ctl <<< "${CONTROL_FLAGS:-}"
read -ra exp <<< "${EXPERIMENT_FLAGS:-}"
cpus=${CPUS:-0-7}
mkdir -p results
printf 'label=%s\nsteps=%s\nwidth=%s\nworkers=%s\ncpus=%s\ncontrol_flags=%s\nexperiment_flags=%s\n' "$label" "$steps" "$width" "$OMP_NUM_THREADS" "$cpus" "${CONTROL_FLAGS:-}" "${EXPERIMENT_FLAGS:-}" >"results/$label.config.txt"
run(){ local tag="$1";shift;taskset -c "$cpus" python "$MON" "$label-$tag" "results/$label-$tag" -- env "$@" "$V" "$MODEL" "$IDX" "$FIXTURE" 234 248044 32801 "$steps" "$width" "results/$label-$tag.f32"; }
run a1 "${ctl[@]}"
run b1 "${exp[@]}"
run b2 "${exp[@]}"
run a2 "${ctl[@]}"
