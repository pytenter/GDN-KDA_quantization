#!/usr/bin/env bash
# Execute on the original KDA GPU host. P31 must point to the private P3.1 job.
# DEST must be a new sibling of that job, to use the same physical-device lock.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
test -n "$P31" && test -n "$DEST" && test -n "$METADATA"
test "$(dirname "$P31")" = "$(dirname "$DEST")"
mkdir "$DEST"; cd "$DEST"
mkdir -m 700 ops cache private frozen results raw
cp -p "$P31"/private/{env,weights.rc,weights.sha,checks.log,inputs.json} private/
ln -s "$P31"/private/reference private/reference
cp "$P31"/results/{assets.json,inputs.csv,models.json} results/
cp "$METADATA"/{anchors.json,history.json,protocol.json} results/
cp -R "$here"/{src,adapt} .
cp "$here"/{shared.py,learn.py,unpack.py,check_gate.py,run.sh,advance.sh,deploy.sh,archive.sh,validate_private.py,crosscheck.py,mean_check.py,mean_check.sh} .
bash deploy.sh scan01 trace32
tmux new-session -d -s kda-p32a-after-pair01 "cd '$PWD' && bash advance.sh scan01 pair01 >ops/after-pair01.log 2>&1"
