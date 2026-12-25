#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(realpath "$1")"
work="$(realpath "$2")"
mkdir -p "$work"
cp -r "$root/src" "$work/"
cp "$root/CMakeLists.txt" "$work/"
python "$here/apply.py" "$work"
# Preserve the benchmark's explicit worker count on a pristine pinned checkout.
# This is applied only to the disposable replay copy (never the normal app overlay).
python - "$work/src/backend.h" <<'PYWORKERS'
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
if "AM_CPU_THREADS" not in s:
    anchor="static int backend_cpu_n_threads(void) {"
    if s.count(anchor)!=1: raise RuntimeError("unexpected backend source")
    s=s.replace(anchor,anchor+"""
    if (const char * v = std::getenv("AM_CPU_THREADS")) {
        const int n = std::atoi(v);
        if (n > 0 && n <= 64) return n;
    }""")
    p.write_text(s)
PYWORKERS
# Use the exact flags of the isolated native/reference benchmarks, not -ffast-math.
# Caller should hold /tmp/ace-bench.lock during build and release it before timing.
g++ -O3 -std=c++17 -march=native -fopenmp -DACE_DIT_ULTRA -DGGML_MAX_NAME=128 \
    -I"$work/src" -I"$root/ggml/include" -I"$root/vendor/yyjson" \
    "$here/replay.cpp" "$work/src/request.cpp" "$work/src/model-store.cpp" "$work/src/dit-ultra-bridge.cpp" \
    "$root/build/libyyjson.a" -L"$root/build" -Wl,-rpath,"$root/build" -lggml -lggml-base -pthread \
    -o "$work/dit-replay"
