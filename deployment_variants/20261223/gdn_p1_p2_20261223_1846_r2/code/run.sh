#!/bin/bash
set -eu -o pipefail
umask 077
ROOT12=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$ROOT12/ops/origin")/base.sh"
cd "$ROOT12"
exec 6>ops/master.lock
flock -n 6 || exit 70
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test -e ops/weights_ok
sha256sum -c --quiet ops/outer.sha256
protocol=$(cat ops/protocol)
echo "$(date +%s) master_start" >>ops/timeline
monitor(){
 while :; do
 nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits >>ops/gpu.csv || :
 sleep 15
 done
}
monitor & moni=$!
trap 'kill "$moni" 2>/dev/null || true' EXIT
for trial in 1 2 3;do
 rc=0
 "$PY" -B GDN_P1_P2_4090/pipeline.py --repo "$PWD/repo" --out "$PWD" --adapter "$PWD/code/adapter.py" --protocol "$protocol" || rc=$?
 echo "$(date +%s) pipeline_exit $trial $rc" >>ops/timeline
 echo "$rc" >ops/exit_code
 if [ "$rc" = 0 ]; then break;fi
 if test "$trial" = 3 || find deploy -name '*.divergence.json' -print -quit | grep -q .; then exit "$rc";fi
 sleep 35
done
"$PY" -B code/post.py
echo "$(date +%s) post_done" >>ops/timeline
touch ops/done
