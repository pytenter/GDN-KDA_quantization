set -euo pipefail
umask 077
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
export MOTIVATION_GPU=-1
if [[ "${DEVICE:-cpu}" != cpu ]]; then
    export MOTIVATION_GPU=$(awk -F', ' -v i="$DEVICE" '$1==i{print $2}' ops/hardware.csv)
    test "$MOTIVATION_GPU" = "$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
    export EXT_GPU_UUID="$MOTIVATION_GPU"
fi
source src/env_gpu.sh
export PYTHONPATH="$PWD/src:$PYTHONPATH" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/cache/gpu${DEVICE:-cpu}/triton" FLASHINFER_WORKSPACE_BASE="$PWD/cache/gpu${DEVICE:-cpu}" SMOKE=0 EXT_PROFILE=0
