#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MOTIVATION_GPU=${MOTIVATION_GPU:?allocated GPU UUID}
depth=${1:?fixed-depth archive}
test "$(cat ops/qual.exit)" = 0
for phase in original discover dense; do
    if [[ "$phase" = dense && ! -f plan-dense.json ]]; then
        python3 -B source/plan.py . --depth "$depth"
        sha256sum plan-dense.json > ops/dense-plan.sha256
    fi
    if [[ -f "ops/$phase.exit" ]] && [[ "$(cat "ops/$phase.exit")" = 0 ]]; then
        continue
    fi
    bash source/run.sh "$phase"
done
date -u +%FT%TZ > ops/collection.end
