#!/usr/bin/env bash
# One entry for the original private run tree. All path overrides are optional.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || "$1" != /* || ! -d "$1" || ( $# == 2 && "$2" != --resume ) ]]; then
  echo 'bash oneclick.sh /absolute/path/to/private_runs [--resume]' >&2
  exit 2
fi
parent=$(realpath -- "$1")
shift
sha256sum --quiet -c CHECKSUMS.sha256
export PREVIOUS="${PREVIOUS:-$parent/gdn_p1_p2_20261223_1846_r2}"
[[ -f "$PREVIOUS/manifest.private.json" ]] || { echo 'Set PREVIOUS to the private r2 deployment.' >&2; exit 2; }
export CT_ORIGIN="$(realpath -- "${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}")"
python3 -B - "$PREVIOUS/manifest.private.json" "$CT_ORIGIN/base.sh" <<'PY'
import sys,hashlib,json,pathlib
expected=json.loads(pathlib.Path(sys.argv[1]).read_bytes())['base_environment']
if hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()!=expected:
    raise SystemExit('Wrong base.sh for this private run')
PY
if [[ -z "${AB4_PY:-}" ]];then
  AB4_PY=$(source "$CT_ORIGIN/base.sh" >/dev/null; printf '%s' "$PY")
fi
export AB4_PY
[[ "$AB4_PY" = /* && -x "$AB4_PY" ]] || { echo 'Set AB4_PY to original Python';exit 2; }
if [[ -z "${P2_DIR:-}" && -z "${DATA_CACHE:-}" ]]; then
  short=gdn_tau40_p1p2_20261224_1040
  for d in "$parent/$short/${short}_P2" "$parent/${short}_P2" "$parent/$short/P2"; do
    if [[ -s "$d/private/messages.jsonl" ]];then export P2_DIR="$d";break;fi
  done
  [[ -n "${P2_DIR:-}" ]] || { echo 'Set P2_DIR or DATA_CACHE to your frozen short inputs';exit 2; }
fi
if [[ -z "${SPEED_DIR:-}" && -z "${SPEED_ROOT:-}" ]]; then
  speed="$parent/gdn_speed_tau40_holdout_20261225_121308"
  if [[ -s "$speed/private/selected.json" && -s "$speed/private/inputs.json" && -s "$speed/seal.json" ]];then
    export SPEED_DIR="$speed"
  else
    export SPEED_ROOT="$parent"
  fi
fi
if [[ -n "${SPEED_DIR:-}" ]]; then
  if [[ -s "$SPEED_DIR/deploy/9B/selected.pt" && -s "$SPEED_DIR/deploy/9B/src/paper.py" ]];then
    export PAPER9="${PAPER9:-$SPEED_DIR/deploy/9B}"
  fi
  if [[ -s "$SPEED_DIR/deploy/4B/selected.pt" && -s "$SPEED_DIR/deploy/4B/src/paper.py" ]];then
    export PAPER4="${PAPER4:-$SPEED_DIR/deploy/4B}"
  fi
fi
if [[ $# -gt 0 && -z "${RUN:-}" ]];then echo 'Set RUN to the exact original absolute campaign directory.';exit 2;fi
export RUN="${RUN:-$parent/gdn_formal_4090_$(date +%Y%m%d_%H%M%S)}"
printf 'RUN=%s\n' "$RUN"
exec bash start.sh "$@"
