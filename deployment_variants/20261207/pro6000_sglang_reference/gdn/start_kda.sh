#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD"
base=$(cd ../.. && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin:$PATH"
exec 8>>"$root/kda-ready.lock"
flock -n 8
stamp="$root/logs/ling-target.exit"
expected=$(python -c 'import json; print(len(json.load(open("assets/ling-target.json"))["files"]))')
active_status() {
    grep -c '^VERIFIED ' logs/ling-target-fetch.log || true
}
printf '%s\n' "Waiting for $expected verified Ling target files"
while [ "$(active_status)" -ne "$expected" ]; do
    if ! ps -p 15034 -o args= | grep -q 'fetch_model.py'; then
        printf '%s\n' 'Ling target transfer exited before publishing every manifest entry.' >&2
        exit 2
    fi
    sleep 20
done
test "$(cat "$stamp")" = 0
test -s inputs/ling_prompts.json
test -s qualification/kda-slot-port/receipt.json
test "$(sha256sum assets/Ling-MTP-verified/model-mtp.safetensors | cut -d ' ' -f1)" = 43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6
printf '%s\n' 'Model, prompt and slot receipts admitted'
# Wait for the current owner before submitting work on this single GPU.
flock "$base/gpu.lock" true
bash source/qualify.sh kda ar
python source/drive.py qual-report
python source/drive.py kda4k
bash source/qualify.sh kda nextn
python source/drive.py qual-report
python source/drive.py baseline --model kda
python source/summarize.py "$root"
