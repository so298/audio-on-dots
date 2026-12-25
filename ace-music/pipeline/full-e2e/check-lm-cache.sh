#!/usr/bin/env bash
# A tiny native-vs-self cache/position check, NOT free-running song or GGML logit parity.
set -euo pipefail
up="$(realpath "$1")"; repo="$(realpath "$2")"; w="$(realpath "$3")"; model="$(realpath "$4")"; idx="$(realpath "$5")"; ids="$(realpath "$6")"
test -s "$w/lm-bridge.o"
c++ -O3 -DNDEBUG -std=gnu++17 -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 -DGGML_SHARED -DGGML_USE_CPU \
  -I"$w/src" -I"$up/ggml/include" -I"$up/vendor/yyjson" -I"$up/build" \
  "$repo/ace-music/lm/integration/adapter_check.cpp" "$w/lm-bridge.o" \
  -L"$up/build" -Wl,-rpath,"$up/build" -lyyjson -lggml -lggml-cpu -lggml-base -lgomp -pthread -o "$w/check-lm-cache"
AM_NATIVE_LM_INDEX="$idx" AM_CPU_THREADS=2 OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE \
 LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 "$w/check-lm-cache" "$model" "$ids"
