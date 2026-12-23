#!/bin/bash
# Postprocessing only. Does not launch any inference.
set -euo pipefail
umask 077
ROOT12=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$ROOT12/ops/origin")/base.sh"
cd "$ROOT12"
exec 5>ops/finish.lock
flock -n 5 || exit 74
while ! test -f ops/done;do
 if ! tmux has-session -t '=p12r2' 2>/dev/null; then
   if [ "$(cat ops/exit_code 2>/dev/null || :)" = 0 ] && [ -e sanitized/review.json ];then break;fi
   exit 75
 fi
 sleep 12
done
export OPENBLAS_NUM_THREADS=1
"$PY" -B code/logcheck.py
"$PY" -B code/report12.py
cd sanitized
find . -type f ! -name CHECKSUMS.sha256 -print0|sort -z|xargs -0 sha256sum >CHECKSUMS.sha256
sha256sum -c --quiet CHECKSUMS.sha256
touch ../ops/archive_ready
