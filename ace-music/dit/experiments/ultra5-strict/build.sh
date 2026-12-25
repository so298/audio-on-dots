#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp native.cpp -o native-strict5' >results/build.log 2>&1
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 -fopenmp velocity-ablate.cpp -o velocity-ablate' >results/build-ablate.log 2>&1
