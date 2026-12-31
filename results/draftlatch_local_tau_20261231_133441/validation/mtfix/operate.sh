#!/bin/bash
set -euo pipefail
umask 077
J=$(cd "$(dirname "$0")/.." && pwd)
cd "$J/LocalTau"
source "$J/site.env"
export PYTHON OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset CC CXX CUDAHOSTCXX PYTHONOPTIMIZE
exec 9>"$J/operator.lock"
flock -n 9 || exit 91
mode=$1
mark(){ printf '%s %s %s\n' "$(date -Is)" "$mode" "$*" >>"$J/operator.log"; }
trap 'rc=$?;mark "exit=$rc";exit "$rc"' EXIT
sha256sum --quiet -c "$J/env.sha256"
sha256sum --quiet -c SHA256SUMS
mark begin
if [[ "$mode" == first ]];then
 test ! -e "$RUN"
 mark prepare
 bash "$J/mtfix/launch.sh" prepare "$J/site.env"
 mark prepare_ok
 mode=run
fi
if [[ "$mode" = run || "$mode" = resume ]]; then
 [[ ! -f "$RUN/QUEUE_AUDITED.json" ]]
 while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || [[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|sort -rn|head -1)" -ge 512 ]];do mark waiting_idle;sleep 30;done
 mark driver
 bash "$J/mtfix/launch.sh" "$mode" "$J/site.env"
 mark driver_ok
fi
test -s "$RUN/QUEUE_AUDITED.json" && test -s "$RUN/ANALYZED.json" || exit 73
mark verifying
(cd "$RUN/tables" && sha256sum --quiet -c SHA256SUMS)
cp "$RUN/tables/SHA256SUMS" "$J/tables.before.$(date +%s)"
bash "$J/mtfix/launch.sh" score "$J/site.env"
"$PYTHON" -B verify_points.py "$RUN"
(cd "$RUN/tables" && sha256sum --quiet -c SHA256SUMS)
bash launch.sh status "$RUN"
mark complete
