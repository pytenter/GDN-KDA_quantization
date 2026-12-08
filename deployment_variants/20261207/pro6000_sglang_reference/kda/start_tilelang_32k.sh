#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
base=$(cd "$root/../.." && pwd)
cd "$root"
export PATH="$base/env/sglang/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
exec 10>>"$root/continuation.lock"
flock -n 10

if [[ ! -s qualification/tilelang-commit.json ]]; then
    (
        export CUDA_VISIBLE_DEVICES="${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}" PRO_MODEL=kda CUDA_HOME=/usr/local/cuda-12.8
        export PYTHONPATH="$root/source:$base/vendor/sglang/python" TRITON_CACHE_DIR="$base/env/cache/sglang-triton"
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
        echo 'TileLang staged-delivery check waiting for the PRO 6000 lease'
        exec 9>>"$base/gpu.lock"
        flock 9
        test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
        echo 'START TileLang staged-delivery check'
        python -u source/check_tilelang_commit.py qualification/tilelang-commit.json
    )
fi

for precision in lq fp; do
    for policy in A B; do
        if [[ $policy == A ]]; then
            location=qualification/kda-ar
            trace=0
        else
            location=qualification/kda-nextn
            trace=1
        fi
        mkdir -p "$location"
        for batch in 1 2; do
            evidence="$location/$precision-b$batch"
            if [[ -s "$evidence/exit.code" && $(cat "$evidence/exit.code") == 0 ]]; then
                continue
            fi
            echo "START KDA 32K $precision $policy qualification at batch $batch"
            PRO_TRACE_VERIFY=$trace bash source/point.sh kda "$precision" "$policy" "$batch" qual 40 32K 0 \
                "$root/qualification/paired-b$batch.json" "$evidence" 0
            echo "CLOSED KDA 32K $precision $policy qualification at batch $batch"
        done
    done
done

python -u source/drive.py qual-report
python - <<'PY'
import json
data=json.load(open("results/qualifications.json"))
for p in ("fp","lq"):
    for policy in ("A","B"):
        key=f"kda/{p}/{policy}/0"
        print(key, data[key]["pass_"])
        if p == "lq":
            assert data[key]["pass_"], data[key]
PY
python -u source/drive.py baseline --model kda
python -u source/qualify_windows.py --model kda --budgets 1024 2048 4096 8192 --attempt-tag=-tilelang
python -u source/drive.py windows --model kda
if [[ -s inputs/dual4090-final-budget.json ]]; then
    budget=$(python -c 'import json; print(json.load(open("inputs/dual4090-final-budget.json"))["common_budget"])')
    python -u source/qualify_windows.py --model kda --precision fp --budgets "$budget" --attempt-tag=-tilelang
    python -u source/drive.py main --model kda --budget "$budget"
else
    echo 'The final shared 128K budget is pending. KDA baseline and window measurements are retained.'
fi
