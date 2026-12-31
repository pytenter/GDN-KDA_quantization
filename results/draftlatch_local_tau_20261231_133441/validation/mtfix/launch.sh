#!/usr/bin/env bash
set -euo pipefail
umask 077
FIX=$(cd "$(dirname "$0")" && pwd)
cd "$FIX/../LocalTau"
(cd "$FIX" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c SHA256SUMS
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
op=${1:-check}
case "$op" in
 check)
    for mode in fast full;do FINE_PANEL=$mode "${PYTHON:-python3}" -B -u "$FIX/revalidate.py" check;done
    exit 0 ;;
 status) exec "${PYTHON:-python3}" -B -u "$FIX/revalidate.py" "$@" ;;
 prepare|run|resume|score) ;;
 *) echo 'Use check, prepare, run, resume, status or score'; exit 2 ;;
esac
[[ -f "${2:-}" && "$2" = /* ]] || { echo 'Pass the absolute path of a verified private site.env';exit 2; }
set -a
source "$2"
set +a
export FINE_PANEL="${FINE_PANEL:-fast}"
: "${RUN:?private absolute path}" "${DATA_CACHE:?set DATA_CACHE}"
[[ "$RUN" = /* && "$DATA_CACHE" = /* ]]
if [[ $op == score ]];then exec "${SCORE_PY:-${PYTHON:-python3}}" -B -u "$FIX/revalidate.py" score;fi
: "${PREVIOUS:?private r2}" "${PAPER9:?SpecDec++}" "${PAPER4:?SpecDec++}"
export CT_ORIGIN="${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}" DL_PORT="${DL_PORT:-49710}"
readarray -t paths < <(source "$CT_ORIGIN/base.sh" >/dev/null;printf '%s\n' "$PY" "$V" "$M")
export PY="${paths[0]}" V="${paths[1]}" M="${paths[2]}"
[[ -x "$PY" && -e "$V/src/env_gpu.sh" && -d "$M" ]]
exec "$PY" -B -u "$FIX/revalidate.py" "$op"
