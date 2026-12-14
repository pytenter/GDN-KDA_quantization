#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MOTIVATION_GPU=-1
source source/env_gpu.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$root/next:$root/source:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=$root/cache/matplotlib
exec 8>ops/postprocess.lock
flock -n 8
trap 'rc=$?; echo "$rc" >ops/postprocess.exit' EXIT
wait_file(){
  while [[ ! -s $1 ]]; do
      if ! tmux has-session -t '=gdn-cost-followup' 2>/dev/null; then
          echo "did not see $1"; exit 31
      fi
      sleep 120
  done
}
wait_file ops/depth.closed
"$python" -B next/cross_report.py .
for M in 7 15; do
  wait_file ops/diagnose-$M.exit
  test "$(cat ops/diagnose-$M.exit)" = 0
  if [[ ! -f sensitivity/$M/voi-bins.csv ]]; then "$python" -B -u next/sensitivity.py . base "$M"; fi
  "$python" -B next/predictor_cost.py build . "$M"
done
wait_file ops/next.exit
test "$(cat ops/next.exit)" = 0
"$python" -B next/cross_report.py .
"$python" -B next/research_figures.py .
(
    exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-${EXT_GPU_UUID:?}.lock"
    flock -n 9
    export MOTIVATION_GPU="${EXT_GPU_UUID:?Set EXT_GPU_UUID to the allocated GPU UUID}"
    export CUDA_VISIBLE_DEVICES=$MOTIVATION_GPU
    test "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
    for M in 7 15; do
       if [[ ! -s fit/k$M/latency-done.json ]]; then "$python" -B next/predictor_cost.py measure . "$M"; fi
    done
)
"$python" -B next/report_extended.py .
