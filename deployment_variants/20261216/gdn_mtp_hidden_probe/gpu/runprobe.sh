#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export DEVICE=0
source src/env.sh
tag=$1
trap 'echo $? > "logs/$tag.exit"' EXIT
exec 9>/tmp/gdn-replay-long-gpu0.lock
flock -n 9
test "$MOTIVATION_GPU" = "${HP_GPU_UUID:?Set HP_GPU_UUID to the allocated GPU 0 UUID}"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 23000
export HP_PLAN="${2:-qualification.json}" HP_CAPTURE="${3:-1}" HP_COST="${4:-0}" HP_REPS="${5:-1}"
nvidia-smi -i 0 --query-gpu=name,uuid,memory.free,memory.total,power.limit,driver_version --format=csv > logs/$tag.hw
sha256sum src/*.py runtime/python/sglang/srt/{models/qwen3_5*.py,layers/logits_processor.py,speculative/eagle_worker_v2.py} > logs/$tag.sha256
"$python" -u src/deep_probe.py "$tag" --ring 32
