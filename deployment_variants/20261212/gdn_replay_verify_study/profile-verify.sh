#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GDN_STUDY_MODE=verify
exec 9>/tmp/gdn-replay-long-gpu0.lock
flock -n 9
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:2 -o results/verify-nodes bash source/run-study.sh speed32 2 results/verify --profile >logs/verify.log 2>&1 && rc=0 || rc=$?
printf '%s\n' "$rc" > logs/verify.exit
exit "$rc"
