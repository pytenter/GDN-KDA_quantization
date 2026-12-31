set -euo pipefail
umask 077
cd "$(dirname "$0")"/../LocalTau
sha256sum --quiet -c SHA256SUMS
(cd ../mtfix;sha256sum --quiet -c SHA256SUMS)
set -a;source ../site.env;set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
"$PYTHON" -B -u ../mtfix/revalidate.py check_screen
