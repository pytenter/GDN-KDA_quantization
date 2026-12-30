#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c CHECKSUMS.sha256
[[ $# -ge 1 && $# -le 2 && "$1" == /* ]] || { echo 'bash launch.sh /absolute/private_runs [--resume|--check]'; exit 2; }
export RUNS="$(realpath "$1")"
export PREVIOUS="${PREVIOUS:-$RUNS/gdn_p1_p2_20261223_1846_r2}"
[[ -f "$PREVIOUS/manifest.private.json" ]] || { echo "Missing r2 at $PREVIOUS. Set PREVIOUS.";exit 2; }
if [[ -z "${CT_ORIGIN:-}" ]];then CT_ORIGIN=$(cat "$PREVIOUS/ops/origin");fi
export CT_ORIGIN
export DL_PORT="${DL_PORT:-49710}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
if [[ "${NEW_HOST:-0}" != 1 ]];then
 python3 -B - <<'PY'
import hashlib,json,os,pathlib
p=pathlib.Path(os.environ['PREVIOUS'])
assert hashlib.sha256((pathlib.Path(os.environ['CT_ORIGIN'])/'base.sh').read_bytes()).hexdigest()==json.loads((p/'manifest.private.json').read_bytes())['base_environment']
PY
fi
readarray -t paths < <(source "$CT_ORIGIN/base.sh" >/dev/null;printf '%s\n' "$PY" "$V" "$M")
export PY="${paths[0]}" V="${paths[1]}" M="${paths[2]}"
[[ -x "$PY" && -e "$V/src/env_gpu.sh" && -d "$M" ]]
"$PY" -B selftest.py
case "${2:-}" in
 --check) exec "$PY" -B -u run.py --check ;;
 --resume) : "${RUN:?set RUN to the existing batch}";[[ -d "$RUN" && -f "$RUN/protocol.json" ]] ;;
 "") export RUN="${RUN:-$RUNS/draftlatch_p0_$(date +%Y%m%d_%H%M%S)}"; [[ "$RUN" == /* ]]; mkdir -m 700 -- "$RUN" ;;
 *) exit 2 ;;
esac
export RUN="$(realpath "$RUN")"
echo "RUN=$RUN"
if [[ "${FOREGROUND:-0}" == 1 ]];then exec "$PY" -B -u run.py;fi
nohup setsid "$PY" -B -u run.py >>"$RUN/driver.log" 2>&1 </dev/null &
echo "pid=$! log=$RUN/driver.log"
echo "python3 -B status.py '$RUN'"
