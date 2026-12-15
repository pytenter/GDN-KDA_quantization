#!/usr/bin/env bash
# Prepare an independent two-device run after the parent calibration. No launch here.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
D=$(cd "$1" && pwd)
cd "$D"
test -s ops/frozen.sha256 && test -s prior/closed.json || exit 32
sha256sum -c --quiet ops/frozen.sha256
test ! -e dual
mkdir dual
cd dual
mkdir -p ops logs checks results cache aggregate/online/{k7,k15}
cp -R ../next .
cp "$src"/next/*.py next/
cp "$src"/{deploy.py,lane.sh,post.sh,verify_dual.py,dual_report.py} .
ln -s ../fit fit
ln -s ../panel panel
ln -s ../../panel aggregate/panel
ln -s ../results aggregate/results
ln -s ../../base aggregate/base
ln -s ../../strict-dev.json aggregate/strict-dev.json
cp -R ../{fit,prior,v1,sensitivity,analysis} aggregate/
cp "$src/../RELATED_WORK.md" aggregate/
for stage in cross scan-{16,32} detail-{16,32} probe-{7,15} diagnose-{7,15}; do
    test -d "../results/$stage"
    ln -s "../../results/$stage" "results/$stage"
done
export MOTIVATION_GPU="$EXT_GPU_UUID"
source "$D/source/env_gpu.sh"
test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$EXT_GPU_UUID"
PYTHONPATH="$D/source:$PYTHONPATH" "$python" -B deploy.py
sha256sum plan.json next/*.py lane.sh deploy.py ../ops/frozen.sha256 >ops/dual.sha256
sha256sum post.sh verify_dual.py dual_report.py >ops/post.sha256
