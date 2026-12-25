#!/usr/bin/env bash
# One invocation on the trusted original server, after setting the four paths in README.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c CHECKSUMS.sha256
: "${PREVIOUS:?private r2}" "${AB4_PY:?Python}" "${RUN:?new private run path}"
if [[ -z "${CT_ORIGIN:-}" ]];then
    CT_ORIGIN=$(cat "$PREVIOUS/ops/origin")
fi
export PREVIOUS CT_ORIGIN AB4_PY RUN
export SPEED_ROOT=${SPEED_ROOT:-"$(dirname "$PREVIOUS")"}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
[[ -x "$AB4_PY" && "$RUN" = /* && "$RUN" != */ ]]
if [[ "$#" -gt 0 ]];then
    [[ "$#" -eq 1 && "$1" == "--resume" && -d "$RUN" ]]
    if [[ -s "$RUN/DONE.json" ]];then
        exec "$AB4_PY" -B score.py "$RUN"
    fi
    if command -v tmux >/dev/null;then exec bash launch.sh --resume;fi
    exec bash run_all.sh --resume
fi
[[ ! -e "$RUN" ]] || { echo 'Existing run. Inspect status.py, then --resume for that path.'; exit 2; }
bash run_all.sh --prepare-only
if command -v tmux >/dev/null;then
    if command -v tmux >/dev/null;then exec bash launch.sh --resume;fi
    exec bash run_all.sh --resume
fi
exec bash run_all.sh --resume
