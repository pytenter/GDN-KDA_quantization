set -euo pipefail
umask 077
cd "$(dirname "$0")"
W="$PWD"
while ! test -f ops/qual4spec0.done;do if test -f ops/qual4spec0.*.log.json;then sleep 1; test -f ops/qual4spec0.done || exit 1;fi;sleep 2;done
(
exec 9>/tmp/gdn-replay-long-gpu0.lock
flock -w 10 9
export MOTIVATION_GPU=$(awk -F', ' '$1==0{print $2}' $V/ops/hardware.csv)
test "$MOTIVATION_GPU" = "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
source $V/src/env_gpu.sh
export TRITON_CACHE_DIR="$W/cache/0/triton" PYTHONPYCACHEPREFIX="$W/cache/bytecode"
"$python" -B shardcheck.py
)
