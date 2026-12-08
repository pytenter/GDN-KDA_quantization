#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
prior=$2
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
mkdir -p "$run/logs"
exec 7>>"$run/owner.lock"
flock -n 7
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
ref="$prior/natural-fp/reference.json"
allow="$prior/fp-fp/acceptance.jsonl"

point() {
    local label=$1
    shift
    if [[ -f "$run/$label/capture-proof.json" ]] && [[ $(cat "$run/logs/$label.exit") = 0 ]]; then
        echo "RESUME $label"
        return
    fi
    echo "START $label"
    local rc=0
    python -B -u "$here/runner.py" "$@" --reference "$ref" --allowlist "$allow" \
        --out "$run/$label" >"$run/logs/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$run/logs/$label.exit"
    test "$rc" = 0 || return "$rc"
    echo "DONE $label"
}

for strategy in B F; do
    for mode in fp lq; do
        case $mode in fp) other=lq;; lq) other=fp;; esac
        common=()
        if [[ $strategy == F && $mode == lq ]]; then
            common=(--common-positions "$run/F-fp-capture/selection.json")
        fi
        point "$strategy-$mode-branch" branch --target "$mode" --strategy "$strategy" \
            --foreign-h "$run/$strategy-$other-capture/hidden.pt" "${common[@]}"
    done
    if [[ ! -f "$run/$strategy-isolation.json" ]]; then
        python -B "$here/audit_native.py" "$run" "$strategy"
    fi

    for mode in fp lq; do
        direct=()
        audit=(--request-audit)
        for pass in 1 2 3 4; do
            planned="$run/$strategy-$mode-plan-$pass"
            if [[ ! -f "$planned/plan-proof.json" ]]; then
                python -B "$here/score_plan.py" --run "$run" --prior "$prior" \
                    --target "$mode" --strategy "$strategy" --out "$planned" "${audit[@]}" "${direct[@]}"
            fi
            if [[ ! -s "$planned/plan.jsonl" ]]; then
                cp "$planned/scored.jsonl" "$run/$strategy-$mode-scored.jsonl"
                break
            fi
            test "$pass" -lt 4
            label="$strategy-$mode-direct-$pass"
            point "$label" score --target "$mode" --strategy "$strategy" --plan "$planned/plan.jsonl"
            direct+=(--direct "$run/$label/acceptance.jsonl")
            audit=()
        done
    done
    if [[ $strategy == B ]]; then
        python -B "$here/aggregate.py" "$run"/B-{fp,lq}-scored.jsonl --old-baseline "$prior" \
            --expect B/native --out "$run/B-summary.json" --markdown "$run/B-tables.md" --strict
    fi
done
python -B "$here/aggregate.py" "$run"/{B,F}-{fp,lq}-scored.jsonl --old-baseline "$prior" \
    --expect B/native --expect F/native --expect F/common --out "$run/summary.json" \
    --markdown "$run/tables.md" --strict

for mode in fp lq; do
    label="ordinary-$mode"
    if [[ ! -f "$run/logs/$label.exit" ]] || [[ $(cat "$run/logs/$label.exit") != 0 ]]; then
        rc=0
        python -B -u "$here/ordinary_audit.py" run --target "$mode" --reference "$ref" \
            --out "$run/$label" >"$run/logs/$label.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" >"$run/logs/$label.exit"
        test "$rc" = 0 || exit "$rc"
    fi
done
for strategy in B F; do
    direct_scores=("$run/$strategy-fp-capture/acceptance.jsonl" "$run/$strategy-lq-capture/acceptance.jsonl")
    for input in "$run/$strategy"-{fp,lq}-direct-*/acceptance.jsonl; do
        if [[ -f $input ]]; then direct_scores+=("$input"); fi
    done
    python -B "$here/ordinary_audit.py" compare --reference "$ref" \
       --ordinary "$run"/ordinary-{fp,lq}/ordinary-top1.jsonl --scores "${direct_scores[@]}" \
       --out "$run/$strategy-ordinary-audit.json"
done
