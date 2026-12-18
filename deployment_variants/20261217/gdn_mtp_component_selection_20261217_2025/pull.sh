#!/bin/bash
set -eu
umask 077
cd "$B"
v=$1
shift
dest="$B/$v"
mkdir -p "$dest"
host="${GDN_SSH_HOST:?set an SSH alias}"
rsync -az --partial --exclude=cache/ --exclude='*.bf16' --exclude='*.pt' --exclude='*.lock' -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes' "$host:$J/$v/" "$dest/"
