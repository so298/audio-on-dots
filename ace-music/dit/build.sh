#!/bin/bash
set -eu
g++ -O3 -std=c++17 -march=native -fopenmp native.cpp -o native
g++ -O3 -std=c++17 -march=native -fopenmp mat-test.cpp -o mat-test
