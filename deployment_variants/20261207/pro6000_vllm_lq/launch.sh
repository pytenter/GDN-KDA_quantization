#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$1
phase=${2:-probes}
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
envdir=${PRO6000_VLLM_ENV:-"$base/env/vllm"}
export PATH="$envdir/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$base/env/cache/vllm"
export TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang"
export TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"

mkdir -p "$root/qualification" "$root/logs"
exec 7>>"$root/owner.lock"
flock -n 7

check_replay() {
  local model=$1 strategy=$2 ordinary candidate evidence suffix=
  if [[ ! -d "$root/smoke/$model-lq-A-4096-b2-r0" || ! -d "$root/smoke/$model-lq-$strategy-4096-b2-r0" ]]; then
    return 0
  fi
  ordinary=$(find "$root/smoke/$model-lq-A-4096-b2-r0" -name greedy_trace.json -print 2>/dev/null | sort | tail -n 1)
  candidate=$(find "$root/smoke/$model-lq-$strategy-4096-b2-r0" -name greedy_trace.json -print 2>/dev/null | sort | tail -n 1)
  if [[ "$model" == kda && -f "$here/kda_mla_graph.py" ]]; then suffix=-mla; fi
  evidence="$root/qualification/$model-$strategy-engine-replay$suffix.json"
  if [[ -n "$ordinary" && -n "$candidate" && ! -s "$evidence" ]]; then
    python -B "$here/check_engine_replay.py" --ordinary "${ordinary%/*}" \
      --speculative "${candidate%/*}" --out "$evidence" --require-equal ||
      printf '%s %s model replay needs review\n' "$model" "$strategy"
  fi
}

case "$phase" in
  probes)
    for model in gdn kda; do
      evidence="$root/qualification/$model-rollback.json"
      if [[ -s "$evidence" ]]; then
        continue
      fi
      log=$(mktemp "$root/logs/$model-rollback.XXXXXX")
      rc=0
      flock "$root/gpu.lock" python -B -u "$here/qualify_gdn_verify.py" \
        --model "$model" --graph --out "$evidence" >"$log" 2>&1 || rc=$?
      printf '%s fixture exit=%s %s\n' "$model" "$rc" "$log"
    done
    python -B -u "$here/matrix.py" "$root" --smoke --model gdn kda \
      --modes fpA lqA fpB lqB --length 4096 --batch 2
    ;;
  early-256)
    python -B -u "$here/matrix.py" "$root" --smoke --modes fpA lqA fpB lqB --length 4096 --batch 2
    rc=0
    flock "$root/gpu.lock" python -B "$here/rift_audit.py" --cuda >"$root/logs/rift-kernels.log" 2>&1 || rc=$?
    printf 'RIFT kernel audit exit=%s\n' "$rc"
    python -B -u "$here/matrix.py" "$root" --smoke --modes fpF lqF --length 4096 --batch 1 2
    for model in gdn kda; do
      check_replay "$model" B
      check_replay "$model" F
    done
    python -B -u "$here/matrix.py" "$root" --modes fpB lqB fpF lqF --length 8192 --batch 256
    ;;
  formal)
    python -B -u "$here/matrix.py" "$root" --modes fpA lqA fpB lqB fpF lqF
    ;;
  recover-kda)
    python -B -u "$here/matrix.py" "$root" --smoke --model kda \
      --modes fpA lqA fpB lqB fpF lqF --length 4096 --batch 2
    check_replay kda B
    check_replay kda F
    python -B -u "$here/matrix.py" "$root" --model kda --modes fpA lqA fpB lqB fpF lqF \
      --length 4096 --batch 32
    ;;
  *)
    printf 'Unknown phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
