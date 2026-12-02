set -euo pipefail
p=/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201
cd /srv/recurrent-assets/models/Ling-3.0-tiny
rsync -rt --partial --partial-dir=.partial --timeout=180 --stats --exclude=.cache --exclude=__pycache__ --exclude='.git*' --include='*.safetensors' --include='*.json' --include='*.py' --include='*.jinja' --include=README.md --exclude='*' -e "$p/transport_keys/ssh-transfer" ./ kda-rental.example.invalid:in/model/
date -u > "$p/model_sent.ok"
