#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
while [[ ! -s speed32-qualify-0-0.rc || ! -s speed32-qualify-1-0.rc ]];do
 if ! tmux has-session -t audit1031qual 2>/dev/null; then echo 'qualification incomplete';exit 6;fi
 sleep 8
done
sha256sum --quiet -c controller.sha256
exec python3 -Bu driver.py
