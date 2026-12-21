#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SOURCE_RUN="${SOURCE_RUN:-$(dirname "$here")/kda_mtp_baselines_20261220_1117}"
export P27="${P27:-$here/fixed}"
source "$SOURCE_RUN/env.sh"
cd "$here"
export PYTHONPATH="$here/src:$here:$P2_TOOLCHAIN_ROOT/src/sglang-v0.5.19/python"
export KQA="$P2_DRAFT"
