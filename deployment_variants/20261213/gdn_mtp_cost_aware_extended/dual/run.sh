#!/usr/bin/env bash
# Run from an already prepared dual directory. Let the other lane finish on failure.
set -euo pipefail
cd "$1/dual"
sha256sum --quiet -c ops/dual.sha256
sha256sum --quiet -c ops/post.sha256
bash lane.sh 0 & lane0=$!
bash lane.sh 1 & lane1=$!
rc=0
wait "$lane0" || rc=$?
wait "$lane1" || rc=$?
if (( rc != 0 )); then exit "$rc"; fi
bash post.sh
