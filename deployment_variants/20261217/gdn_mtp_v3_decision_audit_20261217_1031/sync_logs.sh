#!/bin/bash
set -euo pipefail
umask 077
[[ "$GDN_REMOTE_RUN" =~ ^/[-a-zA-Z0-9_./]+$ && "$GDN_REMOTE_RUN" == */"$ID" && "$GDN_REMOTE_RUN" != */../* ]] || exit 2
mkdir -p "$W/logs"
# SS contains the existing authenticated transport only
$SS "cd $GDN_REMOTE_RUN && python3 -B -c 'import json;assert json.load(open(\"state.json\"))[\"event\"]==\"queue_complete\"' && sha256sum --quiet -c frozen.sha256 && sha256sum --quiet -c controller-v2.sha256 && for f in speed*.log failed/panel-v1/speed*.log; do stat -c '%n %W %Y' \"\$f\" \"\${f%.log}.rc\";done" >"$W/logs/times.txt"
$SS "cd $GDN_REMOTE_RUN && tar -cf - *.log *.rc failed choices journal.jsonl state.json controller-v2.sha256 old.json tasks.json" |tar -C "$W/logs" -xf -
