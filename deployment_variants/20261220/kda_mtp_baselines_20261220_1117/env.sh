set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${P2_TOOLCHAIN_ROOT:?Set the parent of src/sglang-v0.5.19}"
: "${P2_TARGET:?Set the verified Ling target directory}"
: "${KDA_PYTHON:?Set the Python executable for the private environment}"
export P2_TOOLCHAIN_ROOT P2_TARGET
export P2_REF_TOKENIZER="${P2_REF_TOKENIZER:-}"
export P2_DRAFT="${P2_DRAFT:-$PWD/private/mtp}"
export PY="$KDA_PYTHON"
export PYTHONPATH="$PWD/src:$PWD:$P2_TOOLCHAIN_ROOT/src/sglang-v0.5.19/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRAIN_Q="${TRAIN_Q:-}"
export EVAL_Q="${EVAL_Q:-}"
export PATH="$(dirname "$PY"):$PATH"
if [ -f private/host.json ]; then
 export P2_HOST=$(python -c 'import json;print(json.load(open("private/host.json"))["host"])')
 export SLOT=${SLOT:-0}
 export P2_GPU_UUID=$(python -c 'import json,os;print(json.load(open("private/host.json"))["gpu"][int(os.environ["SLOT"])])')
fi
export P2_NUMERIC=aligned P26_ROUTE=new P26_SPLITS=16
