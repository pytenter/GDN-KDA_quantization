set -euo pipefail;umask 077
test "$P01_UUID" = "$CUDA_VISIBLE_DEVICES"
for m in 9B 4B;do
 w="$PRE/previous/repo/results/gdn_ablation384_20261223_1607/data/$m.sha256"
 (cd "$PRE/models/Qwen3.5-$m";sha256sum --quiet -c "$w")
 echo "$m pass"; sha256sum "$w" |cut -c1-64
done
date -Is
touch checks/weights.ok
