#!/bin/bash
set -euo pipefail
source src/env.sh
export CUDA_VISIBLE_DEVICES=
trap 'rc=$?; echo "$rc" >ops/fastprice.queue.exit' EXIT
while ! test -s ops/ctrl0.queue.exit; do sleep 12; done
test "$(cat ops/ctrl0.queue.exit)" = '0'
if ! test -f results/fastprice/complete.json; then
    RUNNER=onlineS TASK=diagnose BREAKDOWN=1 DIAG_CAP=144 bash src/job4.sh 0 fastprice diagnose --tuning fit/probe.json --repeat 0
fi
"$python" -Bu src/inspectS.py fastprice

