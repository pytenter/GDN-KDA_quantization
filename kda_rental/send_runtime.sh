set -euo pipefail
p=/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201
while [ ! -s "$p/staging/runtime.sha256" ]; do
    if ! tmux has-session -t kda-rental-pack-1201 2>/dev/null; then test -s "$p/staging/runtime.sha256" || exit 1; fi
    sleep 5
done
rsync -rt --partial --partial-dir=.partial --timeout=240 --stats -e "$p/transport_keys/ssh-transfer" "$p/staging/runtime.tgz" "$p/staging/runtime.sha256" kda-rental.example.invalid:in/
date -u > "$p/runtime_sent.ok"
