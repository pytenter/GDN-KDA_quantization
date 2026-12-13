#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GDN_STUDY_MODE=positions
exec 9>/tmp/gdn-replay-long-gpu0.lock
flock -n 9
bash source/run-study.sh aime30 1 results/positions >logs/positions.log 2>&1 && rc=0 || rc=$?
printf '%s\n' "$rc" >logs/positions.exit
exit "$rc"
