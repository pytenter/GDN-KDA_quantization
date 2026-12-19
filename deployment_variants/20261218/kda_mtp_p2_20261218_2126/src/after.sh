#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 6>ops/backend-diagnostic.lock;flock -n 6
while [[ ! -f ops/formal-complete.json ]]; do sleep 120; done
flock ops/launch.lock true
sleep 5
for b in N3T B; do
  label=backend-$b
  if [[ ! -e ops/$label ]];then bash src/single.sh "$label" "$b" matched; fi
  test "$(cat ops/$label/exit.rc)" = 0
  sleep 3
done
