#!/bin/bash
set -eu
d="$(realpath "${1:-../acemusic-cpp}")"
g++ -O3 -march=native -std=c++17 -DGGML_MAX_NAME=128 -I"$d/src" -I"$d/ggml/include" -I"$d/vendor/yyjson" reference.cpp "$d/build/libyyjson.a" -L"$d/build" -Wl,-rpath,"$d/build" -lggml -lggml-base -pthread -o reference
