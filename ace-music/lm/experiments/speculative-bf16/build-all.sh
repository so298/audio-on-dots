#!/usr/bin/env bash
# caller should hold /tmp/ace-bench.lock; no input model needed
set -eu
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp draft_audit.cpp draft_native.h draft_bf16_tiled.h draft_kernels.h "$work/"
cp -r target "$work/"
cp "$work/target/native_lm_original.h" "$work/target/native_lm.h"
g++ -O3 -march=native -std=gnu++17 -fopenmp "$work/draft_audit.cpp" -o draft-audit-opt
g++ -O3 -march=native -std=gnu++17 -fopenmp draft_audit.cpp -o draft-audit-snap
g++ -O3 -march=native -std=gnu++17 -fopenmp target_profile.cpp -o target-profile
g++ -O3 -march=native -std=gnu++17 -fopenmp kernel_bench.cpp -o kernel-bench
