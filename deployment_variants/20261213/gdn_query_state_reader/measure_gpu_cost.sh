#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec flock -n /tmp/gdn-replay-long-gpu0.lock bash -c '
    set -euo pipefail
    test "$(cat ops/cost-trace.exit)" = 0
    sha256sum -c ops/cost-model-source.sha256
    [[ "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256 ]]
    export CUDA_VISIBLE_DEVICES="$MOTIVATION_GPU"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    python="${GDN_BENCH_PYTHON:-python3}"
    export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH"
    export PYTHONPATH="$PWD/runtime/python:${GDN_ANALYSIS_PATH:-$PWD/analysis-libs}"
    export TRITON_CACHE_DIR="$PWD/cache/triton" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    date -u +%FT%TZ > ops/cost.start
    rc=0
    "$python" -B -u source/bench_reader.py "$PWD" "$PWD/cost-models" "$PWD/gpu-cost.json" > logs/cost.log 2>&1 || rc=$?
    printf "%s\n" "$rc" > ops/cost.exit
    date -u +%FT%TZ > ops/cost.end
    exit "$rc"
'
