#!/usr/bin/env bash
set -eu
dir=$1
max_s=${2:-240}
stop_at=$(($(date +%s)+max_s))
while [ "$(date +%s)" -lt "$stop_at" ];do
 if [ -e "$dir/all_complete.json" ] || [ -s "$dir/control.rc" ];then break;fi
 if [ -e "$dir/journal.jsonl" ];then
    if tail -5 "$dir/journal.jsonl" | grep -q '"event": "failed"';then break;fi
 fi
 sleep 15
done
date -u
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
python3 status.py "$dir"
tail -3 "$dir/journal.jsonl" | cut -c 1-400 || :
