#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
collection=$(cd "${1:?frozen collection root}" && pwd)
collect_session=${2:?collection tmux session}

while [[ ! -f "$collection/ops/collection.end" ]]; do
    if ! tmux has-session -t "=$collect_session" 2>/dev/null; then
        test -f "$collection/ops/collection.end"
        break
    fi
    sleep 10
done
for phase in original discover dense; do
    test "$(cat "$collection/ops/$phase.exit")" = 0
done
python="${GDN_BENCH_PYTHON:-python3}"
if [[ ! -f ops/calibration.json ]]; then
    "$python" -B source/calibrate_online.py "$collection" ops/calibration.json
fi
sha256sum ops/calibration.json > ops/calibration.sha256
rc=0
bash source/bench_online.sh ops/calibration.json || rc=$?
printf '%s\n' "$rc" > ops/driver.exit
date -u +%FT%TZ > ops/driver.end
exit "$rc"
