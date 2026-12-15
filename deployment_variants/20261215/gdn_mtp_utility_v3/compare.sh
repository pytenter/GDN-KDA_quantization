#!/bin/bash
source "$(dirname "$0")/env.sh"
trap 'echo $? >ops/ablation.exit' EXIT
seq 0 7 | xargs -P 8 -I % "$python" -B -u src/comparisons3.py %
