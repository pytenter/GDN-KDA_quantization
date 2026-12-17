#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
bash panel-v2.sh
exec python3 -Bu driver-v2.py
