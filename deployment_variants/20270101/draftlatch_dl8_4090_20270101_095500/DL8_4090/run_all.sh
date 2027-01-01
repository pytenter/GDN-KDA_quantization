#!/usr/bin/env bash
# Start once, or resume the same validated experiment. Never change old clocks or processes.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
cd "$(dirname "$0")"
cfg="${1:?Use bash run_all.sh /absolute/new/site.env}"
[[ "$cfg" = /* && -f "$cfg" ]]
sha256sum --quiet -c SHA256SUMS
set -a
source "$cfg"
set +a
: "${RUN:?}" "${SCORE_PY:?use the experiment Python}"
[[ "$RUN" = /* && -x "$SCORE_PY" ]]
export PYTHON="$SCORE_PY"
bash launch.sh check
if [[ ! -e "$RUN/QUEUE_AUDITED.json" ]]; then
    if [[ -e "$RUN/identity.json" ]]; then
        bash launch.sh resume "$cfg"
    else
        bash launch.sh run "$cfg"
    fi
fi
bash launch.sh score "$cfg"
"$SCORE_PY" -B verify.py "$RUN"
(cd "$RUN/share" && sha256sum --quiet -c SHA256SUMS)
"$SCORE_PY" -B export_results.py "$RUN"
echo "Validated: $RUN/share/REPORT.zh.md"
