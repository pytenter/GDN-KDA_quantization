#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
trap 'echo $? >ops/sweep.exit' EXIT
test -s fit/selection1.json
seq 0 7 | xargs -P 8 -I % "$python" -B -u src/sweep3.py %
