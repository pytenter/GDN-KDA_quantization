set -euo pipefail;umask 077
cd "$(dirname "$0")"/..
test -n "$P01_UUID" && test "$P01_UUID" = "$CUDA_VISIBLE_DEVICES"
test "$P01_UUID" = "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
test "$CUDA_DEVICE_ORDER" = PCI_BUS_ID
test -z "${SLURM_JOB_GPUS+x}" && test -z "${NVIDIA_VISIBLE_DEVICES+x}"
source "$(cat ops/origin)"/base.sh
test "$P01_UUID" = "$CUDA_VISIBLE_DEVICES"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE
exec 8>ops/p01.lock;flock -n 8 || exit 73
exec 9>"$P01_SHARED_GPU0_LOCK"
flock 9
test "$P01_UUID" = "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
test -e checks/weights.ok
test ! -e DONE.json
date -Is
"$PY" -B -u code/drive.py

