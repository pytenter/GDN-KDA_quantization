set -euo pipefail
p=/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201
cd "$p/staging"
dir=runtime-base-parts
mkdir -p "$dir"
split -b 33554432 -d -a 3 runtime-base.tgz "$dir/part"
(cd "$dir"; sha256sum part* > chunks.sha256)
rsync -rt -e "$p/transport_keys/ssh-transfer" runtime-base.sha256 kda-rental.example.invalid:in/
rsync -rt -e "$p/transport_keys/ssh-transfer" "$dir/chunks.sha256" kda-rental.example.invalid:in/runtime-base-parts/
export p
ls "$dir"/part* | xargs -P 6 -n 1 bash -c 'rsync -rt --timeout=150 --partial --partial-dir=.partial -e "$p/transport_keys/ssh-transfer" "$1" kda-rental.example.invalid:in/runtime-base-parts/' _
date -u > "$p/base_parts_sent.ok"
