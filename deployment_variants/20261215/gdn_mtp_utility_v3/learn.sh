#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
trap 'echo $? >ops/predict.exit' EXIT
seq 0 9 | xargs -P 7 -I % "$python" -B -u src/predict3.py %
