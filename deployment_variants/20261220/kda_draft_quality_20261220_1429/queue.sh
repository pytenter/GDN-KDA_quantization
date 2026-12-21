#!/usr/bin/env bash
# Session owner. No lock is held between different tasks. A rejected lease never terminates another job.
set -eu -o pipefail
umask 077
cd "$(dirname "$0")"
source runtime.sh
exec 7>>ops/quality.lock
flock -n 7 || exit 72
attempt=$1;shift
log(){ printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$*" | tee -a ops/queue.tsv; }
for head in "$@";do
 tag=$head-$attempt
 test ! -e ops/$tag
 if test -f raw/$head/complete.json;then log "$head already sealed";continue;fi
 if [[ "$head" != AR ]];then test -s raw/AR/complete.json;fi
 case "$head" in
   AR) block=A1;;
   D) block=UB;"$PY" -uB src/make_context.py;;
   A|B|C) block=B;;
   *)exit 42;;
 esac
 log "start $head $tag"
 rc=0
 bash one.sh "$head" "$tag" "$block" quality >ops/$tag.outer 2>&1 || rc=$?
 printf "%d\n" "$rc" >ops/$tag.rc
 log "exit $head $tag $rc"
 if (( rc!=0 ));then exit "$rc";fi
 test "$(cat ops/$tag/exit.rc)" = 0
 test -s "raw/$head/complete.json"
done
log "done $attempt"
