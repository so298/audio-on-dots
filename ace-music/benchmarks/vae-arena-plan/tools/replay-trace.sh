#!/usr/bin/env bash
# Size/offset-only allocation trace for fixed existing latent replay.
set -euo pipefail
export NATIVE_ARENA_TRACE=1
unset NATIVE_ARENA_FIT
exec "$(dirname "$0")/../../vae-exact-v2/tools/replay.sh" "$@"
