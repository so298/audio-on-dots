#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-q5ffn' >results/build.log 2>&1
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp q5ffn-bench.cpp -o q5ffn-bench' >results/build-unit.log 2>&1
