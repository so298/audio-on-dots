#!/usr/bin/env bash
set -euo pipefail
# Reuse the already created disposable overlay. Compile the native graph and
# the upstream application/solver with separate sets of flags, as the CMake
# adapter does. This isolates solver generic x86 arithmetic from AVX512 kernels.
here="$(cd "$(dirname "$0")" && pwd)"
root="$(realpath "$1")"
work="$(realpath "$2")"
prefix="$work/dit-replay-appflags"
g++ -O3 -std=c++17 -march=native -fopenmp -c "$work/src/dit-ultra-bridge.cpp" -o "$work/dit-ultra-bridge.o"
g++ -O3 -DNDEBUG -std=gnu++17 -DACE_DIT_ULTRA -DGGML_BACKEND_SHARED -DGGML_MAX_NAME=128 \
    -DGGML_SHARED -DGGML_USE_CPU -D_FORTIFY_SOURCE=2 \
    -I"$work/src" -I"$root/ggml/include" -I"$root/vendor/yyjson" \
    "$here/replay.cpp" "$work/src/request.cpp" "$work/src/model-store.cpp" "$work/dit-ultra-bridge.o" \
    "$root/build/libyyjson.a" -L"$root/build" -Wl,-rpath,"$root/build" -lggml -lggml-base -pthread -fopenmp \
    -o "$prefix"
