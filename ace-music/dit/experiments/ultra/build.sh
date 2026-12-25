#!/bin/bash
set -eu
# Keep the upstream build's native vector-width preference: forcing width512
# changed the exact floating reduction order on a measured fixture.
g++ -O3 -std=c++17 -march=native -fopenmp native.cpp -o native
g++ -O3 -std=c++17 -march=native -fopenmp mat-test.cpp -o mat-test
g++ -O3 -std=c++17 -march=native -fopenmp shape-bench.cpp -o shape-bench
