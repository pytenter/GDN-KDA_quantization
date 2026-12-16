#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export P="$(command -v "${P:-python3}")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export U="${ABL_RUN:-$PWD/../../../run/gdn_mtp_v3_component_ablation_20261216}"
export MPLCONFIGDIR="$U/mpl"
mkdir -p "$U"
if [ "${1:-all}" = verify ]; then exec "$P" verify.py;fi
if [ "${1:-all}" = prepare ]; then "$P" prep.py; exit;fi
"$P" p0.py
"$P" first.py
"$P" shortlist.py
bash sweep.sh
"$P" localcv.py
"$P" transfer.py
"$P" supplement.py
"$P" statistics_v3.py
if [ -d ../../../run/gdn_mtp_utility_v3/src ]; then
  "$P" export.py
  "$P" panel.py
  "$P" stage.py
  "$P" gpu/check_panel.py "$U/gpu" pilot
else
  dest="${ABL_RESULTS:-$PWD/../../../results/gdn_mtp_v3_component_ablation_20261216}"
  cp supplemental/independent_inventory.json supplemental/cpu_parity.json "$dest/"
  mkdir -p "$U/gpu"
  cp supplemental/config.json "$U/gpu/config.json"
fi
"$P" assemble.py
"$P" figures.py
"$P" verify.py
"$P" report.py
