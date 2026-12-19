#!/bin/bash
# Overlay ONLY in the independent diagnostic copy. Never alter measured jobs.
set -euo pipefail
cd "$(dirname "$0")"
test "$(cat ops/finalo01.rc)" = 0
umask 077
mkdir diagnostics
cp -pR src diagnostics/
cp history_diag/*.py diagnostics/src/
cp deploy.sh run.sh diagnostics/
cd diagnostics
mkdir ops
for f in private results frozen raw cache;do ln -s "../$f" "$f";done
source private/env
ln -s "../.kda-p2-$P2_GPU_UUID.lock" "../.kda-p2-$P2_GPU_UUID.lock"
bash deploy.sh hist01 closed
