#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
test "$(cat diagnostics/ops/hist01.rc)" = 0
"$PY" export_diag.py diagnostics/ops/hist01 out
