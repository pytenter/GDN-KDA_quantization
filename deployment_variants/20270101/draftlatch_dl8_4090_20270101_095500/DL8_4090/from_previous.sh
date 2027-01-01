#!/usr/bin/env bash
# Copy only known paths from the user's trusted, previously used Bench4090 configuration.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
[[ $# == 2 && $1 == /* && -f $1 && $2 == /* && -d $2 ]] || { echo "Use bash from_previous.sh /absolute/trusted-old.env /absolute/new-parent" >&2;exit 2; }
dest=$(mktemp -d "$2/DL8_4090_$(date +%Y%m%d_%H%M%S).XXXXXXXX")
(
    unset RUN PREVIOUS CT_ORIGIN PAPER9 PAPER4 SCORE_PY BENCH_INPUTS PREV_BENCH
    source "$1" >/dev/null
    : "${RUN:?previous RUN}" "${PREVIOUS:?}" "${PAPER9:?}" "${PAPER4:?}" "${SCORE_PY:?}"
    [[ $RUN == /* && $PREVIOUS == /* && $SCORE_PY == /* && -x $SCORE_PY ]]
    CT_ORIGIN=${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}
    [[ -d $CT_ORIGIN && -d $PAPER9 && -d $PAPER4 && -f $PREVIOUS/manifest.private.json ]]
    for name in PREVIOUS CT_ORIGIN PAPER9 PAPER4 SCORE_PY; do printf '%s=%q\n' "$name" "${!name}"; done
    if [[ -r $RUN/private/messages.jsonl ]];then
        printf 'PREV_BENCH=%q\n' "$RUN"
    elif [[ -n ${BENCH_INPUTS:-} && -r $BENCH_INPUTS/pilot.jsonl && -r $BENCH_INPUTS/holdout.jsonl ]];then
        printf 'BENCH_INPUTS=%q\n' "$BENCH_INPUTS"
    fi
    printf 'RUN=%q\nDL_PORT=50110\n' "$dest/output"
) >"$dest/site.env"
chmod 600 "$dest/site.env"
printf '%s\n' "$dest/site.env"
