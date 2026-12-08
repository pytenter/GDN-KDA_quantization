#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
base=$(cd ../.. && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin:$PATH"
exec 8>>"$root/gdn-nextn.qualification.lock"
flock 8
for precision in fp lq; do
    for batch in 1 2; do
        original="$root/qualification/gdn-nextn/$precision-b$batch"
        if [ -f "$original/exit.code" ] && [ "$(cat "$original/exit.code")" = 0 ]; then
            continue
        fi
        retry="$original-recovered"
        if [ ! -e "$retry" ]; then
            bash source/point.sh gdn "$precision" B "$batch" qual 40 32K 0 \
                "$root/qualification/paired-b$batch.json" "$retry" 0 || true
        fi
    done
done
python source/drive.py qual-report
python source/drive.py baseline --model gdn --batches 4
