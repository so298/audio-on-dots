#!/usr/bin/env bash
# Recipe for the fixed 750-frame 383/16 shape only. All raw output stays in RESULT_DIR.
set -euo pipefail
if (( $#!=7 )) || [[ "$6" != 750 ]];then echo "usage: $0 LABEL BIN MODEL IDX LATENT 750 RESULT_DIR" >&2;exit 2;fi
here="$(cd "$(dirname "$0")" && pwd)"
export NATIVE_ARENA_MIB=830 NATIVE_CHUNK=383
export NATIVE_ARENA_PLAN_FILE="$here/../data/compact30-plan.txt"
unset NATIVE_ARENA_TRACE NATIVE_ARENA_FIT
exec "$here/../../vae-exact-v2/tools/replay.sh" "$@"
