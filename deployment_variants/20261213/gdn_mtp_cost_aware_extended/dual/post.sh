#!/usr/bin/env bash
set -euo pipefail
umask 077
U=$(cd "$(dirname "$0")" && pwd)
D=$(dirname "$U")
cd "$U"
exec 8>ops/aggregate.lock
flock -n 8
export MOTIVATION_GPU=-1
source "$D/source/env_gpu.sh"
export PYTHONPATH="$U/next:$D/source:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg MPLCONFIGDIR="$U/cache/mpl"
note(){ date -u "+%FT%TZ $*" | tee -a ops/report.progress; }
trap 'rc=$?; note "post exit=$rc line=$LINENO"; echo "$rc" > ops/report.exit' EXIT
cpu(){ nice -n 10 "$python" -B -u "$@"; }
check(){
   (cd "$D"; sha256sum -c --quiet ops/frozen.sha256)
   sha256sum --quiet -c ops/dual.sha256
   sha256sum --quiet -c ops/post.sha256
   for n in 7 15; do cmp fit/k$n/controller.json aggregate/fit/k$n/controller.json; done
}
check
if [[ ! -s ops/diagnostics.done ]]; then
    note 'audit diagnostics'
    cpu -c 'import sensitivity,v1_ablation; print("offline imports ok")'
    cpu next/cross_report.py aggregate
    for m in 7 15; do
        if [[ ! -s aggregate/sensitivity/$m/voi-bins.csv ]]; then
            note "sensitivity $m"
            cpu next/sensitivity.py aggregate "$D/base" "$m"
        fi
        note "prepare predictor costs $m"
        cpu next/predictor_cost.py build aggregate "$m"
    done
    cpu next/research_figures.py aggregate
    date -u +%FT%TZ >ops/diagnostics.done
fi
note 'waiting for both audited device queues'
until [[ -s ops/gpu0.done && -s ops/gpu1.done ]]; do
    for gpu in 0 1; do
        if [[ ! -s ops/gpu$gpu.done && -s ops/gpu$gpu.exit ]]; then
            note "device $gpu is incomplete"; exit 31
        fi
    done
    sleep 45
done
check
note 'verify exact per-device and combined coverage'
cpu next/audit_extended.py online aggregate
cpu verify_dual.py aggregate
cpu next/research_figures.py aggregate
(
    exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-${EXT_GPU_UUID:?}.lock"
    flock -x 9
    export MOTIVATION_GPU=$("$python" -B next/dualbind.py id 1)
    test "$MOTIVATION_GPU" = "$EXT_GPU_UUID"
    export CUDA_VISIBLE_DEVICES="$MOTIVATION_GPU"
    test "$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
    for m in 7 15; do
        if [[ ! -s aggregate/fit/k$m/latency-done.json ]]; then
            note "post-run predictor checks on original GPU1 cap $m"
            "$python" -B next/predictor_cost.py measure aggregate "$m"
        fi
    done
)
cpu dual_report.py aggregate
check
date -u +%FT%TZ >ops/report.done
note 'merged report and receipt checks complete'
