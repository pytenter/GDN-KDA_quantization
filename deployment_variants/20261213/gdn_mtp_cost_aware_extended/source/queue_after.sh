#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 7>ops/queue.lock
flock -n 7
while tmux has-session -t '=gdn-cost-depth' 2>/dev/null; do sleep 10; done
for p in smoke-32 smoke-16 scan-32 scan-16 detail-32 detail-16; do
    if [[ "$p" != smoke-* ]]; then bash source/run_extended.sh "$p"; fi
    test "$(cat "ops/$p.exit")" = 0
    python3 -B source/check_stage.py results/"$p" | tee "ops/$p.checked"
done
date -u +%FT%TZ > ops/depth.closed
