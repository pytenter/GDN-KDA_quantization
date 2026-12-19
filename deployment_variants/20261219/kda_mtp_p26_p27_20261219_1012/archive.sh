#!/usr/bin/env bash
# Run in JOB. Only write in delivery and the archive log; no GPU launch.
set -euo pipefail
umask 077
. private/env
export CUDA_VISIBLE_DEVICES= PYTHON="$PY" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bundle=$PWD/publish
phase=$1
control=$2
exec 5>ops/publication.lock
flock -n 5
trap 'rc=$?; echo "$rc" >"ops/$phase.rc"; exit "$rc"' EXIT
mkdir "delivery/$phase"
d=$PWD/delivery/$phase
package=$d/KDA_P26_P27
mkdir -p "$package/results"
cp -R "$bundle"/{README.md,source_map.json,overlay.patch,recompute.sh,archive.sh,src} "$package/"
export RESULTS="$package/results"
cp frozen/{panel.csv,online.csv,micro.json,protocol.json} results/{inputs.csv,assets.json} "$RESULTS/"
cp "$bundle"/baseline/{cpu.json,weights.csv} "$RESULTS/"
"$PY" -B "$package/src/qualification_export.py" .
"$PY" -B "$package/src/micro_export.py" .
for x in micro_stats mechanism; do "$PY" "$package/src/$x.py"; done
"$PY" "$package/src/make_report.py" --micro
"$PY" "$package/src/test_statistics.py" "$RESULTS"
"$PY" -c 'import sys;sys.path.insert(0,sys.argv[1]);import verify;print("Micro",verify.micro())' "$package/src"
echo "P26_READY $(date -Is)" 
while [[ ! -s "ops/$control.rc" ]]; do sleep 30; done
test "$(cat "ops/$control.rc")" = 0
test -s ops/all-complete.json
echo "ALL_GPU_DONE $(date -Is)"
"$PY" "$package/src/compare_private.py" . > "$d/independent.json"
"$PY" "$package/src/extract.py" .
"$PY" "$package/src/branch_export.py" .
"$PY" -c 'import sys;sys.path.insert(0,sys.argv[1]);import explore;explore.decide()' "$package/src"
for f in natural.csv natural_rounds.jsonl.gz strict_branches.csv labels.csv features.csv anchor_map.csv extra_plan.csv trigger.csv; do cmp "results/$f" "$RESULTS/$f";done
if test -s results/extra_natural.csv;then cp results/extra_natural.csv "$RESULTS/";fi
"$PY" "$package/src/receipts.py" . "$d/independent.json"
bash "$package/recompute.sh"
"$PY" "$package/src/seal.py" zip "$package" "$d/KDA_P26_P27.zip" "$d/replay"
bash "$d/replay/recompute.sh"
diff -rq "$d/replay/results" "$RESULTS"
"$PY" "$package/src/seal.py" check "$d/replay"
(cd "$d"; sha256sum KDA_P26_P27.zip > KDA_P26_P27.zip.sha256;sha256sum -c KDA_P26_P27.zip.sha256)
echo "REPLAY_PASS $(date -Is)" > "$d/COMPLETE"
