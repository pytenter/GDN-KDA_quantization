#!/bin/bash
set -euo pipefail
source src/env.sh
export CUDA_VISIBLE_DEVICES='' TRAIN_JOBS=5
trap 'rc=$?; echo "$rc" > ops/mainS.queue.exit' EXIT
"$python" -Bu src/queueS.py >>logs/mainS.queue 2>&1

