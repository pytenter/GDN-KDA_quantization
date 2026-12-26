#!/bin/bash
set -eu -o pipefail
umask 077
root=$(cd "$(dirname "$0")"/.. && pwd)
cd "$root"
source "$(cat ops/origin)"/base.sh
cd "$root"
export P12_RUN=$(basename "$root") P12_PHASE=$1
export P12_DIGEST=$(sha256sum protocol.json |cut -d' ' -f1)
model=$2; gpu=$3; stage=$4
export CROSS_AR=${1}AR$gpu
w=deploy/$model; tag=$1$stage$gpu
[[ "$stage" == AR ]] && mode=ar || mode=m1formal
cap=$("$PY" -B -c 'import json;print(json.load(open("queue.json"))["limit"])')
[[ "$cap" == 1024 || "$cap" == 4096 ]]
if [[ $1 == qual ]];then cap=128; if [[ $stage == SD ]];then mode=p1check;fi;fi
if [[ $model == 9B ]];then export M="$V/models/Qwen3.5-9B";fi
sha256sum --quiet -c "$w/checksums"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -d $w/cache/$gpu/triton ]];then
 mkdir -p "$w/cache/$gpu"
 tmp=$(mktemp -d "$w/cache/$gpu/prepare.XXXXXXXX")
 cp -r "${PREVIOUS:?Set PREVIOUS to the private P2 run}/deploy/P2/$model/cache/$gpu/triton" "$tmp/"
 mv "$tmp/triton" "$w/cache/$gpu/triton"
 rmdir "$tmp"
fi
bash "$w/execute.sh" "$gpu" "$tag" "$mode" "$cap" frozen.json
