#!/usr/bin/env bash
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
base=$(cd "$root/../.." && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin"
model=$1
schedule=$2
exec 8>>"$root/$model-$schedule.qualification.lock"
flock -n 8 || exit 4
flags="$root/qualification/$model-$schedule"
mkdir -p "$flags"
case "$schedule" in
    ar|nextn) ;;
    *) exit 2;;
esac
policy=A
if [[ "$schedule" == nextn ]]; then policy=B; fi
for precision in fp lq; do
    for batch in 1 2; do
        output="$flags/$precision-b$batch"
        if [[ -e "$output" ]]; then
            echo "existing attempt $output"
            continue
        fi
        echo "start $model $precision $policy b$batch"
        bash source/point.sh "$model" "$precision" "$policy" "$batch" qual 40 32K 0 "$root/qualification/paired-b$batch.json" "$output" 0
        code=$?
        echo "exit $model $precision $policy b$batch $code"
    done
done
