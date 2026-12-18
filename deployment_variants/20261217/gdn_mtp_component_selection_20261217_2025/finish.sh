#!/bin/bash
set -eu -o pipefail
umask 077
v=${1:-main1}
cd "$N"
bash pull.sh "$v"
test -s "$B/$v/all_complete.json"
"$P" prepare_results.py "$v"
"$P" extract.py "$v"
"$P" analysis.py "$A" "$A/tables"
"$P" report.py "$A"
"$P" package.py "$v"
