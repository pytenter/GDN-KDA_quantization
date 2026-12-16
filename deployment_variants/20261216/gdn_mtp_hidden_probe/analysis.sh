#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python3}
case ${1:-all} in
 pilot|all)
 for f in p0 audit models guard costplan;do echo "== $f"; "$py" -u "$f.py"; done;;
esac
case ${1:-all} in
 stats|all)
 for f in metrics conditional risk;do echo "== $f"; "$py" -u "$f.py"; done;;
esac
case ${1:-all} in
 finish|all)
 for f in verify_live early rollout costread replay table2 figures report renderer integrity;do echo "== $f"; "$py" -u "$f.py";done;;
esac
