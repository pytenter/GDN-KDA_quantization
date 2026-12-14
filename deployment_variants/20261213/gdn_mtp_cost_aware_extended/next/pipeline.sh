#!/usr/bin/env bash
# Run after the independent fork scan. Only the rented secondary RTX 4090.
set -euo pipefail
cd "$(dirname "$0")/.."
export MOTIVATION_GPU="${EXT_GPU_UUID:?Set EXT_GPU_UUID to the allocated GPU UUID}"
source source/env_gpu.sh
export PYTHONPATH="$root/next:$root/source:$PYTHONPATH"
export EXT_PROFILE=0 SMOKE=0 MPLBACKEND=Agg
exec 8>ops/followup.lock
flock -n 8
prev=$(readlink -f "$root/base")
test "$prev" = "$(readlink -f "${EARLY_RUN:?Set EARLY_RUN to the previous run directory}")"
stamp(){ date -u +%Y%m%dT%H%M%SZ; }
note(){ echo "$(stamp) $*" | tee -a ops/next-progress; }
trap 'rc=$?; note "supervisor exit=$rc line=$LINENO"; echo "$rc" >ops/next.exit' EXIT
function cpu {
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$python" -B -u "$@"
}
function stage {
  local name=$1; shift
  local log=logs/$name-$(stamp).log rc=0
  if [[ -s ops/$name.exit && $(cat ops/$name.exit) == 0 ]]; then
    cpu next/audit_extended.py stage . "results/$name"
    return
  fi
  (
    exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-${EXT_GPU_UUID:?}.lock"
    flock -n 9
    test "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
    nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=name,uuid,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv > "$log.start.csv"
    sha256sum source/*.py next/*.py next/*.sh > "$log.sha256"
    printf '%q ' "$python" -B -u "$@" > "$log.cmd"
    note "$name $log"
    "$python" -B -u "$@" > "$log" 2>&1 || rc=$?
    printf "%s\n" "$rc" > "ops/$name.process"
    note "$name process=$rc"
    if ((rc)); then exit "$rc"; fi
    cpu next/audit_extended.py stage . "results/$name" | tee "ops/$name.check"
    echo 0 >"ops/$name.exit"
  )
}
function cross {
  stage cross next/cross_run.py results/cross --suite online --tuning base/decision.json --repeat 0
}
function locked {
  sha256sum --quiet -c ops/frozen.sha256
  test -s prior/closed.json
}
function queue {
  local M=$1
  local cfg=fit/k$M/controller.json
  if [[ ! -f $cfg ]]; then
    note "nested fitting K=$M"
    cpu next/fit_extended.py . base "$M" > "logs/fit-$M-$(stamp).log" 2>&1
  fi
  stage "qualify-$M" next/online_extended.py "results/qualify-$M" --tuning "$cfg" --suite qualify --repeat 0
  stage "diagnose-$M" next/online_extended.py "results/diagnose-$M" --tuning "$cfg" --suite diagnose --repeat 0
}
function original {
  local n=0
  for kind in online ar; do
    for panel in primary confirmation; do
      for r in 0 1 2; do
        local part=$kind-$panel-r$r
        if [[ -s base/ops/$part.exit && $(cat "base/ops/$part.exit") == 0 && -s base/results/$part/complete.json ]]; then
           n=$((n+1))
        fi
      done
    done
  done
  echo "$n"
}
note "prerequisite depth/control"
while [[ ! -f ops/depth.closed ]]; do
  if ! tmux has-session -t '=gdn-cost-queue' 2>/dev/null; then test -f ops/depth.closed || exit 33; fi
  sleep 45
done
cpu next/scan_analysis.py .
for M in 7 15; do
  if [[ ! -e fit/k$M/probe.json ]]; then
    cpu next/fit_extended.py . base "$M" --stage probe >"logs/bootstrap-$M-$(stamp).log" 2>&1
  fi
  stage "probe-$M" next/online_extended.py "results/probe-$M" --suite diagnose --tuning "fit/k$M/probe.json" --repeat 0
  for g in speed8 speed32; do test -s "results/probe-$M/costs/$g.json"; done
done
cross
note "await prior sealed formal panel; diagnostic forks completed"
while [[ $(original) -ne 12 ]]; do
  if [[ -e base/ops/formal.exit ]]; then note "missing prior requests"; cpu next/prior.py base .; exit 35; fi
  sleep 120
done
cpu next/prior.py base .
test -s prior/closed.json
cpu next/audit_extended.py original . base
for M in 7 15; do queue "$M"; done
if [[ ! -s ops/frozen.sha256 ]]; then
    sha256sum source/*.py next/{online_extended,extended_segments,extended_cuda,graph_costs}.py fit/k{7,15}/controller.json strict-dev.json panel/{input-tokens,new-test,manifest}.json >ops/frozen.sha256.tmp
    mv ops/frozen.sha256.tmp ops/frozen.sha256
fi
for rep in 0 1 2; do
    case "$rep" in
      0) lanes=("7" "ar" "15");;
      1) lanes=("15" "7" "ar");;
      2) lanes=("ar" "15" "7");;
    esac
    for lane in "${lanes[@]}"; do
      locked
      if [[ $lane == ar ]]; then mode=ar; M=7; else mode=online; M=$lane; fi
      part=$mode-$M-r$rep
      stage "$part" next/online_extended.py "results/$part" --suite "$mode" --repeat "$rep" --tuning "fit/k$M/controller.json"
    done
done
locked
cpu next/audit_extended.py online .
note "online paired and verified"
