#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec 8>ops/monitor.lock
flock -n 8 || exit 0
while ! test -f ops/done && ! test -f ops/watch.stop; do
 nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits >>ops/gpu.csv || true
 sleep 20
done
