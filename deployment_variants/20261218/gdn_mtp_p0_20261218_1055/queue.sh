#!/bin/bash
set -eu
umask 077
d=$1;shift
for name in "$@";do
 read -r phase rep < <(python3 -c 'import sys,json;x=json.load(open("tasks.json"))[sys.argv[1]];print(x["phase"],x["rep"])' "$name")
 stamp=$(date +%s)
 log="$name.$stamp"
 echo "$stamp $name $phase $rep"
 rc=0
 bash run.sh "$name" "$d" "$phase" "$rep" "$(sha256sum frozen.sha256|cut -d' ' -f1)" >"$log.log" 2>&1 || rc=$?
 echo "$rc" >"$log.rc"
 if [[ $rc != 0 ]];then exit $rc;fi
 sleep 3
done
