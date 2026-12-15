#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=""
trap 'echo $? >ops/driver.exit' EXIT
"$python" -B -u src/drive3.py
