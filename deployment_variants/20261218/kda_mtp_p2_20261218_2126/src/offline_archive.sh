#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
exec 8>ops/export.lock;flock -n 8
export CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHON=$P2_TOOLCHAIN_ROOT/.conda/envs/detailmaster/bin/python
export MPLCONFIGDIR="$PWD/cache/mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MIRROR="$PWD"
mkdir -p "$MPLCONFIGDIR"
"$PYTHON" -B export_src/selftest_tables.py
if [[ "${1:-}" = test ]];then exit;fi
while [[ ! -e ops/backend-B/exit.rc || ! -e ops/backend-N3T/exit.rc ]];do
  d=$(ls -td ops/control-2*|head -1)
  if [[ -f "$d/exit.rc" && "$(cat "$d/exit.rc")" != 0 ]]; then echo "supervisor halted, inspect $d";exit 10;fi
  sleep 70
done
test "$(cat ops/backend-B/exit.rc)" = 0
test "$(cat ops/backend-N3T/exit.rc)" = 0
test "$(cat "$(ls -td ops/control-2*|head -1)"/exit.rc)" = 0
label=delivery-$(date +%Y%m%d-%H%M%S)
export RESULTS="$PWD/$label"
mkdir "$RESULTS"
cp frozen/{panel.csv,online.csv,protocol.json} results/{assets.json,inputs.csv} private/reuse_map.csv "$RESULTS/"
bash export_src/finalize.sh
(cd "$RESULTS";sha256sum --quiet -c SHA256SUMS)
tar -czf "$label.tar.gz" "$label"
sha256sum "$label.tar.gz" > ops/delivery.sha256
echo "$label" >ops/delivery.ready
touch ops/CLOSE_MONITOR
