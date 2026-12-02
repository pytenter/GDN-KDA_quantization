#!/usr/bin/env bash
# A single canonical SGLang cohort, restartable at closed request boundaries.
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>run/gdn.gpu.lock
flock -n 9 || { echo 'GDN GPU is already claimed' >&2; exit 1; }
q=run/gdn_sglang/qualification
mkdir -p "$q"
if [[ ! -s "$q/hf_DAMP16.pt" || ! -s "$q/hf_speed.json" ]]; then bash gdn_sglang.sh hf-bench; fi
if [[ ! -s "$q/kernel_cuda.json" ]]; then bash gdn_sglang.sh fixture; fi
if [[ ! -s "$q/actual_layer_checks.json" || ! -s "$q/qualified.json" ]]; then
    bash gdn_sglang.sh qualify
fi
bash gdn_sglang.sh smoke
bash gdn_sglang.sh formal
bash run.sh gdn score --sglang
bash gdn_sglang.sh readouts
CUDA_VISIBLE_DEVICES='' /srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python -u gdn_sglang_summary.py --complete
