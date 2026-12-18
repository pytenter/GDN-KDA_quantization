#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
n=$1;d=$2;fix=$3;stage=$4
orig="$PWD/../gdn_mtp_component_selection_20261217_2025"/main1
(cd "$orig";sha256sum --quiet -c frozen.sha256)
python3 -B tools/build.py "$n" "$d" "$fix" "$stage"
cd "$n"
cp ../tools/{queue.sh,resume.sh,order.py} .
CUDA_VISIBLE_DEVICES='' "${P0_TORCH_PYTHON:?set P0_TORCH_PYTHON}" -B test_probe.py .
find . -type f | LC_ALL=C sort|xargs sha256sum >"../$n.sha";mv "../$n.sha" frozen.sha256
mkdir cache;cp -a "$orig/cache/$d" cache/
sha256sum frozen.sha256
