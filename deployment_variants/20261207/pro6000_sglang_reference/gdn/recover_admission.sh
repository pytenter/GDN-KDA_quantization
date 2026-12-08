#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
base=$(cd ../.. && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin:$PATH"
exec 10>>"$root/preflight-recovery.lock"
flock -n 10
# Serialize the admission probe after the original batch-four attempts.
flock "$root/campaign.lock" true
mkdir -p qualification/admission
python - <<'PY'
import json
from pathlib import Path
original=json.loads(Path("results/gdn-32K-fp-A-0-b4-r1.plan.json").read_text())
Path("qualification/admission/plan.json").write_text(json.dumps(original[:1])+"\n")
PY
printf '%s\n' 'RUN full-batch admission recovery'
PRO_ADMISSION_DEBUG=1 bash source/point.sh gdn fp A 4 qual 24 32K 0 \
    "$root/qualification/admission/plan.json" "$root/qualification/admission/fp-a-b4" 0 || true
printf '%s\n' 'RUN KDA slot comparison on SM120'
mkdir -p qualification/kda-slot-port
(
    exec 9>>"$base/gpu.lock"
    flock -n 9
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    export CUDA_VISIBLE_DEVICES="${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
    export PYTHONPATH="$root/source:$base/vendor/sglang/python"
    export TRITON_CACHE_DIR="$base/env/cache/sglang-triton"
    python -u source/check_kda_slots.py qualification/kda-slot-port/receipt.json \
        >qualification/kda-slot-port/worker.log 2>&1
) || true
printf '%s\n' 'RUN GDN draft budget qualification'
for policy in C D F; do
    bash source/point.sh gdn lq "$policy" 1 qual 132 32K 0 "$root/qualification/plan-b1.json" \
        "$root/qualification/gdn-lq-$policy-1024-b1" 1024 || true
done
