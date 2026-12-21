#!/usr/bin/env bash
set -euo pipefail
source base.sh
(cd package;sha256sum -c SHA256SUMS)
awk -F, 'NR>1{gsub(/\r/,"",$2);print $2"  "$1}' fixed/weights.csv >private/checks.sha
(cd "$P2_TARGET";nice -n 12 sha256sum -c "$RUN/checks.sha") >private/checks.log
test "$(grep -c ': OK$' private/checks.log)" = 42
echo 0 >private/weights.rc
"$PY" package/test_ablation.py
"$PY" package/check_p27.py "$P27"
sha256sum "$OLD_R4" "$BASE"
