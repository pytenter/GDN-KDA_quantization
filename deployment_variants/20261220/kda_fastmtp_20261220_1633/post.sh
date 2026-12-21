#!/usr/bin/env bash
source base.sh
test -s results/speed_summary.csv
"$PY" archive.py final speed
"$PY" report.py results
if ! test -d incremental;then "$PY" prepare_incremental.py;fi
for q in R4 A;do
 if test -s incremental/raw/$q/complete.json;then continue;fi
 (cd incremental;bash stage.sh "$q" "diag-$q-$1" B quality)
done
"$PY" incremental_stats.py
"$PY" archive.py final speed incremental
"$PY" report.py results
