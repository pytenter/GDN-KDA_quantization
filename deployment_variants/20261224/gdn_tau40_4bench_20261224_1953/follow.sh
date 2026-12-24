#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source ./setup.sh
cd "$WK/TAU40_4Bench"
exec 7>"$WK/follow.lock";flock -n 7 || exit 0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date -Is) watching"
while true;do
 if grep -q 'INCOMPLETE' "$RUN/status.json";then echo "$(date -Is) INCOMPLETE - manual audit required";exit 1;fi
 if test -s "$RUN/DONE.json" && grep -q '"COMPLETE"' "$RUN/status.json";then break;fi
 if flock -n "$RUN/master.lock" true;then echo "$(date -Is) main no longer active - verify before resuming";exit 1;fi
 sleep 30
done
echo "$(date -Is) off-GPU recheck"
sha256sum --quiet -c CHECKSUMS.sha256
"$AB4_PY" -B score.py "$RUN"
(cd "$RUN/tables"; sha256sum --quiet -c CHECKSUMS.sha256)
"$AB4_PY" -B "$WK/release_cpu.py" both
(cd "$WK/export"; sha256sum --quiet -c RELEASE.sha256; cp "$WK/recount.py" .; "$AB4_PY" -B recount.py > "$WK/independent.log")
echo "$(date -Is) all checks passed"
printf 'verified\n' > "$WK/postcomplete"
