#!/bin/bash
set -euo pipefail
umask 077
J=$(cd "$(dirname "$0")" && pwd)
cd "$J/LocalTau"
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c "$J/env.sha256"
(cd "$J";sha256sum --quiet -c shared4ret.sha256)
unset CC CXX CUDAHOSTCXX PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
set -a
source "$J/site.env"
set +a
export CT_ORIGIN="${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}" DL_PORT="${DL_PORT:-49710}"
readarray -t paths < <(source "$CT_ORIGIN/base.sh" >/dev/null;printf '%s\n' "$PY" "$V" "$M")
export PY="${paths[0]}" V="${paths[1]}" M="${paths[2]}"
[[ -x "$PY" && -e "$V/src/env_gpu.sh" && -d "$M" && "$PY" -ef "$PYTHON" ]]
if [[ "$2" == inspect ]];then exec "$PY" -B -u "$J/shared4ret.py" "$1" inspect;fi
[[ "$2" == share ]]
exec 9>"$J/operator.lock"
flock -n 9 || exit 91
printf '%s shared4 %s begin\n' "$(date -Is)" "$1" >>"$J/operator.log"
"$PY" -B -u "$J/shared4ret.py" "$1" share
printf '%s shared4 %s verified\n' "$(date -Is)" "$1" >>"$J/operator.log"
exec 9>&-
exec bash "$J/mtfix/operate.sh" resume
