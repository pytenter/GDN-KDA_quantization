#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
exec 7>ops/launch.lock; flock -n 7
export PYTHONDONTWRITEBYTECODE=1
while [[ -n "${PREDECESSOR:-}" && ! -e "ops/$PREDECESSOR/exit.rc" ]]; do sleep 10;done
sleep 3
if [[ -n "${PREDECESSOR:-}" ]];then test "$(cat ops/$PREDECESSOR/exit.rc)" -eq 0;fi
mkdir -p raw
ID=ops/control-$(date +%Y%m%d-%H%M%S)
mkdir "$ID"
trap 'rc=$?;echo "$rc" >"$ID/exit.rc";exit "$rc"' EXIT
exec >"$ID/control.log" 2>&1
if [[ ! -e frozen/gate.json ]];then
  python3 -B src/supervise.py complete ops/qualified.json
else
  python3 -B src/supervise.py all
fi
