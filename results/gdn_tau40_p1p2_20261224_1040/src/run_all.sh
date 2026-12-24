#!/usr/bin/env bash
# Run only after Codex has verified the authorized host, data history and private deployment.
set -euo pipefail
umask 077
: "${RUNROOT:?absolute private batch directory}"
: "${PILOT:?original cross-task deployment directory}"
: "${CACHE:?verified source cache}"
: "${SITE_RUN:?executable GPU adapter, see README.md}"
[[ -x "$SITE_RUN" && "$SITE_RUN" = /* && "$RUNROOT" = /* && "$PILOT" = /* && "$CACHE" = /* ]]
[[ "$RUNROOT" != / ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
here=$(cd -- "$(dirname -- "$0")" && pwd)
PY=${PY:-python3}
mkdir -p "$RUNROOT"
RUNROOT=$(cd "$RUNROOT" && pwd -P)
exec 9>"$RUNROOT/controller.lock"
flock -n 9 || { echo "Another controller is running"; exit 70; }
stage=setup
stamp() {
  printf '%s\t%s\t%s\n' "$(date -Is)" "$stage" "$1" >>"$RUNROOT/events.tsv"
  printf '%s %s\n' "$stage" "$1" >"$RUNROOT/status.tmp"
  mv "$RUNROOT/status.tmp" "$RUNROOT/status"
}
trap 'rc=$?; if ((rc)); then stamp "INCOMPLETE($rc)"; fi' EXIT
stamp running
"$PY" -B - "$here" "$RUNROOT" "$SITE_RUN" <<'PY'
import sys
from pathlib import Path
base,root,adapter=map(Path,sys.argv[1:])
sys.path.insert(0,str(base))
from plan import put,filehash
names=["plan.py","score.py","recheck.py","run_all.sh","site_run.py"]
put(root/"controller.json",dict(files={x:filehash(base/x) for x in names},site=filehash(adapter)))
PY
opts=()
if [[ -n "${EXCLUDE:-}" ]]; then opts+=(--exclude "$EXCLUDE"); fi
if [[ "${FETCH:-0}" == 1 ]]; then opts+=(--fetch); fi
"$PY" -B "$here/plan.py" prepare --root "$RUNROOT" --pilot "$PILOT" --cache "$CACHE" "${opts[@]}"
for phase in P1 P2; do
  d="$RUNROOT/$(basename "$RUNROOT")_$phase"
  if [[ "$phase" = P2 ]]; then
    stage=freeze
    stamp running
    "$PY" -B "$here/plan.py" advance --root "$RUNROOT"
  fi
  stage=$phase
  stamp running
  # Adapter blocks until qualification, both workers and raw audit have succeeded.
  # Do not call the legacy pilot supervisor's old score/report hooks.
  if [[ ! -f "$d/audit_raw.json" ]]; then
    "$SITE_RUN" "$phase" "$d"
  fi
  test -s "$d/audit_raw.json"
  "$PY" -B "$here/score.py" --root "$RUNROOT" --phase "$phase"
  "$PY" -B "$here/recheck.py" --root "$RUNROOT" --phase "$phase"
  stamp audited
done
stage=verify
"$PY" -B "$here/plan.py" verify --root "$RUNROOT"
stamp PASSED
if [[ -n "${SITE_REPORT:-}" ]]; then
  stage=report
  "$SITE_REPORT" "$RUNROOT"
  stamp COMPLETE
fi
