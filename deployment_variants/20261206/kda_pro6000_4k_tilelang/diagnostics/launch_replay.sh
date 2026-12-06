#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mode=${1:?readout mode}
tag=${2:?output tag}
entry=${3:-shadow}
if [[ "$entry" == shadow ]]; then
    runner=diagnostics/measure_layer.py
    plan=results/direct-$mode-b2-r0.plan.json
else
    runner=source/measure.py
    plan=results/dense-dense-b2-r0.plan.json
fi

source "$root/source/environment.sh"
export PRO_MODEL=kda PRO_PRECISION=lq PRO_POLICY=A PRO_BATCH=2 PRO_PHASE=qual PRO_STEPS=64
export PRO_KDA_ORDINARY_STEP=$mode PRO_READOUT_LOGITS=1 DRAFT_KV_POLICY=A DRAFT_KV_BUDGET=0
export GDN_EVIDENCE="$root/qualification/$tag"
mkdir "$GDN_EVIDENCE"
trap 'code=$?; printf "%s\n" "$code" > "$GDN_EVIDENCE/exit.code"' EXIT
echo "Waiting for the PRO 6000 replay lease for $tag"
exec 9>>"$PRO_GPU_LOCK"
flock 9
test -z "$(nvidia-smi -i "$PRO_GPU_UUID" --query-compute-apps=pid --format=csv,noheader)"
echo "Starting $tag"
python -u "$runner" "$root" "$root" "$plan" --context 4096 --repeat 0 >"$GDN_EVIDENCE/worker.log" 2>&1
