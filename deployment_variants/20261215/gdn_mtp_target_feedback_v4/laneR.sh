#!/bin/bash
set -euo pipefail
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
name=$1
: "${TRAIN_JOBS:=4}"
export TRAIN_JOBS
trap 'rc=$?;echo "$rc" >ops/"$name".queue.exit' EXIT
"$python" -Bu src/queueR.py "$name" >>logs/"$name".queue 2>&1

