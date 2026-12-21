#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
nx="$(realpath -e "${1:?usage: bash run.sh P43_private_run RUN_ID [cpu|screen|all|status]}")"
id="${2:?choose a fresh run ID for a new experiment}"
mode="${3:-all}"
[[ "$id" =~ ^[a-zA-Z0-9_]+$ && "$mode" =~ ^(cpu|screen|all|status)$ ]]
base="$(dirname "$nx")/kda_r8_quick_${id}"
cd "$here"
sha256sum --quiet -c SHA256SUMS
[[ -z "${PYTHONOPTIMIZE:-}" ]]
if [[ "$mode" == status ]]; then
 for phase in screen confirm; do
  folder="${base}_$phase"
  if [[ -d "$folder" ]]; then
   echo "$phase"; find "$folder"/natural*/receipts/ -name '*.json' | wc -l
   if [[ -f "$folder/public/summary.md" ]]; then head -10 "$folder/public/summary.md"; fi
  fi
 done
 exit 0
fi
mkdir -p "$base"
exec 7>"$base/quick.lock"
flock -n 7 || { echo 'This run is already active'; exit 1; }
stamp="$(sha256sum SHA256SUMS "$nx/bundle/models.json" "$nx/manifest.json")"
if [[ -n "${QS_METHODS:-}" ]]; then
 [[ "$mode" == screen ]] || { echo 'Use screen mode for a custom subset'; exit 1; }
 stamp="$stamp|$QS_METHODS"
fi
if [[ -f "$base/stamp" ]]; then
 [[ "$stamp" == "$(cat "$base/stamp")" ]] || { echo 'Use a fresh run ID for different sources or models'; exit 1; }
else
 printf '%s\n' "$stamp" > "$base/stamp"
fi
source "$nx/env4.sh"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -f "$base/control.sha" ]]; then
 "$PY" -uB "$here/offline.py" "$nx" "$base"
 sha256sum "$base/control.json" > "$base/control.sha"
fi
sha256sum --quiet -c "$base/control.sha"
echo "CPU results $base/offline_gross.csv"
if [[ "$mode" == cpu ]]; then exit 0; fi
for phase in screen confirm; do
 out="${base}_$phase"
 "$PY" -uB "$here/stage.py" "$nx" "$base" "$phase"
 (
  cd "$out"
  source "$out/env4.sh"
  if [[ ! -f ops/gpu_done.json ]]; then
   "$PY" -B "$here/idle.py" "$nx"
   "$PY" -uB driver.py 2>&1 | tee -a logs/quick.log
  fi
  "$PY" -B "$here/report.py" "$out"
  echo "Development report $out/public/summary.md"
 )
 if [[ "$mode" == screen ]]; then break; fi
done
