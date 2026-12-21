#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
LC_ALL=C
export LC_ALL
shasum -a 256 src/*.py src/single.sh > source.sha
shasum -a 256 src/*.py src/single.sh p33 run.sh prepare.sh *.py plans/* source.sha p32d.sha parent.sha > bundle.sha
