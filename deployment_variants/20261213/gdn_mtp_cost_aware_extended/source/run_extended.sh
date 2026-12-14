#!/usr/bin/env bash
set -euo pipefail
export MOTIVATION_GPU="${EXT_GPU_UUID:?Set EXT_GPU_UUID to the allocated GPU UUID}"
source "$(dirname "$0")/env_gpu.sh"
cd "$root"
exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-${EXT_GPU_UUID:?}.lock"
flock -n 9
for part in "$@"; do
  ring=${part##*-}
  [[ $ring == 16 || $ring == 32 ]]
  export SMOKE=0 EXT_PROFILE=0
  if [[ "$part" == detail-* ]]; then export EXT_PROFILE=1; fi
  if [[ "$part" == smoke-* ]]; then export SMOKE=1; fi
  if [[ -s results/$part/complete.json && -f ops/$part.exit && $(cat ops/$part.exit) == 0 ]]; then continue; fi
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  log=logs/$part-$stamp.log
  nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > "ops/$part-$stamp.csv"
  used=$(nvidia-smi -i "$MOTIVATION_GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ "$used" -lt 256 ]]
  sha256sum source/*.py source/*.sh strict-dev.json > "ops/$part-$stamp.sha256"
  echo "$stamp $part $log" >> ops/progress
  rc=0
  "$python" -B -u source/deep_probe.py "results/$part" --ring "$ring" > "$log" 2>&1 || rc=$?
  echo "$rc" > "ops/$part.exit"
  echo "$(date -u +%FT%TZ) $part exit=$rc" >> ops/progress
  if ((rc)); then exit "$rc"; fi
done
