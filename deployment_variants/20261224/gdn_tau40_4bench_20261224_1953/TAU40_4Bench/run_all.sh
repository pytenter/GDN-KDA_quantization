#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
sha256sum --quiet -c CHECKSUMS.sha256
export REPO="${REPO:-$PWD/upstream}"
: "$REPO" "$RUN" "$PREVIOUS" "$CT_ORIGIN"
[[ "$REPO" == /* && "$RUN" == /* && "$PREVIOUS" == /* && "$CT_ORIGIN" == /* ]]
[[ -f "$CT_ORIGIN/base.sh" ]]
export REPO RUN PREVIOUS CT_ORIGIN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -z "${AB4_PY:-}" ]]; then
 echo "Set AB4_PY to the Python interpreter used in the 4090 environment." >&2; exit 2
fi
export PY="$AB4_PY"
"$PY" -B selftest.py "$REPO"
exec "$PY" -B run.py "$@"
