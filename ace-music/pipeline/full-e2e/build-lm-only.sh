#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then echo 'usage: build-lm-only.sh PINNED_UPSTREAM OVERLAID_NATIVE_LM_APP_DIR OUTPUT'; exit 2; fi
up="$(realpath "$1")"; w="$(realpath "$2")"; src="$w/src"; b="$up/build"; here="$(cd "$(dirname "$0")";pwd)"
"${CXX:-g++}" -O3 -DNDEBUG -std=gnu++17 -DACE_DIT_ULTRA -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 -DGGML_SHARED -DGGML_USE_CPU -D_FORTIFY_SOURCE=2 -I"$src" -I"$up" -I"$b" -I"$up/vendor/yyjson" -I"$up/ggml/include" "$here/lm-only.cpp" "$src/request.cpp" "$src/model-store.cpp" "$w/bridge.o" "$w/lm-bridge.o" "$b/libyyjson.a" -L"$b" -Wl,-rpath,"$b" -lggml -lggml-cpu -lggml-base -lgomp -pthread -o "$3"
