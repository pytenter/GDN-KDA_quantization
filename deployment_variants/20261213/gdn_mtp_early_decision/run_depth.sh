#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_gpu.sh"
cd "$root"
case "${1:?physical ring length}" in
    16|32) ring=$1 ;;
    *) exit 2 ;;
esac
phase=depth-$ring
if [[ -s "ops/$phase.exit" ]] && [[ $(cat "ops/$phase.exit") == 0 ]] &&
    [[ -s "results/$phase/complete.json" ]]; then
    exit 0
fi
exec flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    phase=$1
    ring=$2
    used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" -lt 256 ]]
    date -u +%FT%TZ > "ops/$phase.start"
    rc=0
    "${GDN_BENCH_PYTHON:-python3}" -B -u source/deep_probe.py \
        "results/$phase" --ring "$ring" > "logs/$phase.log" 2>&1 || rc=$?
    printf "%s\n" "$rc" > "ops/$phase.exit"
    date -u +%FT%TZ > "ops/$phase.end"
    exit "$rc"
' depth "$phase" "$ring"
