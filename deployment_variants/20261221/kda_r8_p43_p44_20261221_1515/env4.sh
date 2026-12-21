set -euo pipefail
umask 077
export E4=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export Y=${SOURCE_RUN:-$(dirname "$E4")/kda_mtp_baselines_20261220_1117}
export FZ=${FZ:-$(dirname "$E4")/kda_fastmtp_20261220_1633}
export AZ=${AZ:-$(dirname "$E4")/kda_fastmtp_ablation_20261220_1848}
export KDA_DATA_ROOT=$(dirname "$(dirname "$(readlink -f "$AZ/private/selected")")")
source "$Y/env.sh"
cd "$E4"
export QHEAD=R8_b08_lr2e-05
export R8="$AZ/private/selected/$QHEAD/model-mtp.safetensors"
export P2_DRAFT="$E4/draft" P26_ROUTE=split16 P26_SPLITS=16 P2_NUMERIC=aligned
export PYTHONPATH="$E4/code:$P2_TOOLCHAIN_ROOT/src/sglang-v0.5.19/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_MODULES_CACHE="$E4/pre/modules"
