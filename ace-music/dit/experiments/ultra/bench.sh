#!/bin/bash
set -eu
if [ "$#" -lt 5 ];then echo "usage: bash bench.sh /path/to/model.gguf /path/to/model.idx /path/to/existing.latent.f32 /path/to/reference /path/to/prior-native [outdir]";exit 1;fi
model="$(realpath "$1")";idx="$(realpath "$2")";latent="$(realpath "$3")";ref="$(realpath "$4")";old="$(realpath "$5")";dir="${6:-benchmark-output}";mkdir -p "$dir"
T="${T:-750}";P="${P:-166}";L="${L:-12}";threads="${THREADS:-8}";runs="${RUNS:-4}"
flock /tmp/ace-bench.lock "$ref" "$model" "$latent" "$T" "$P" "$L" "$threads" "$runs" "$dir/ref" > "$dir/ref.log" 2>&1
flock /tmp/ace-bench.lock "$old" "$model" "$idx" "$latent" "$T" "$P" "$L" "$threads" "$runs" "$dir/old" - > "$dir/old.log" 2>&1
DIT_PROFILE=1 flock /tmp/ace-bench.lock ./native "$model" "$idx" "$latent" "$T" "$P" "$L" "$threads" "$runs" "$dir/current" - > "$dir/current.log" 2>&1
for mode in old current;do
 for kind in prompt lyric vel;do OPENBLAS_NUM_THREADS=1 python compare.py "$dir/ref.$kind" "$dir/$mode.$kind" > "$dir/$mode-$kind.json";done
done
for mode in ref old current;do echo "==== $mode ===="; grep -E '^reference velocity|^native velocity|^load|^\[DiT\] Encoded|^peak_rss|^prompt |^lyrics |^window prep' "$dir/$mode.log";done
cat "$dir/current-vel.json"
