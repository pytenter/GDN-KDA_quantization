#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
cfg="${1:?Use bash run_all.sh /absolute/private/site.env}"
[[ $cfg = /* && -f "$cfg" ]]
sha256sum --quiet -c SHA256SUMS
set -a
source "$cfg"
set +a
: "${RUN:?}" "${SCORE_PY:?}"
[[ $RUN = /* && -x $SCORE_PY ]]
export PYTHON="$SCORE_PY" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
bash launch.sh check
if [[ ! -f "$RUN/QUEUE_AUDITED.json" ]]; then
    if [[ -f "$RUN/identity.json" ]];then
        bash launch.sh resume "$cfg"
    else
        bash launch.sh run "$cfg"
    fi
fi
bash launch.sh score "$cfg"
(cd "$RUN/share" && sha256sum --quiet -c SHA256SUMS)
(cd "$RUN" && sha256sum -c DL1536_Results.zip.sha256)
echo "Complete: $RUN/share/REPORT.zh.md"
