#!/usr/bin/env bash
set -euo pipefail
source base.sh
test "$(cat ops/pre.rc)" = 0
gpu
export OMP_NUM_THREADS=1
args=(--engine "$ENGINE" --target "$P2_TARGET" --base "$BASE" --incumbent "$OLD_R4" --features "$FEATURES" --plan "$PLAN" --out "$RUN/train")
mirror(){
 rsync -a --exclude='.partial_*' --exclude='*.safetensors' --exclude='*.partial' --exclude='*.tmp' "$RUN/train/" "$RUN/receipts/"
}
echo "PID $$"; date -u
trap 'rc=$?; if [[ -n "${watch:-}" ]]; then kill "$watch" 2>/dev/null || :;fi;mirror;date -u;exit "$rc"' EXIT
(while true;do mirror; sleep 45;done) 8>&- & watch=$!
case "$1" in
 preflight)
  "$PY" -u launch.py smoke
  "$PY" -u launch.py "${args[@]}" --stage check
  "$PY" -u launch.py "${args[@]}" --stage baseline
  cmp "$RUN/train/old_R4_s446/dev.csv" "$FZ/private/paired/R4/dev.csv"
  ;;
 first|all)
  cmp "$RUN/train/old_R4_s446/dev.csv" "$FZ/private/paired/R4/dev.csv"
  test -s results/A_recheck.json
  test -s results/smoke.json
  "$PY" -u launch.py "${args[@]}" --stage "$1" 2>&1 |tee -a "$RUN/train.log"
  ;;
 *) exit 2;;
esac
