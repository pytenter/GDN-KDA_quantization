set -euo pipefail
umask 077
source base.sh
id=$(basename "$PWD")
mem=/dev/shm/$id
disk="${KDA_DATA_ROOT:?Set a private scratch directory}/$id"
test "$(df -B1 --output=avail /dev/shm |tail -1)" -gt "$(( $(stat -c%s "$OLD_R4") * 34 + 4294967296 ))"
mkdir -p private results raw "$mem/train" "$disk"/{ops,native,selected}
ln -s "$disk/ops" ops
ln -s "$mem/train" private/train
ln -s "$disk/native" private/native
ln -s "$disk/selected" private/selected
ln -s "$FZ/private/probe" private/probe
ln -s "$FZ/private/rope.pt" private/rope.pt
ln -s "$FZ/private/inputs.json" private/inputs.json
ln -s "$FZ/raw/AR" raw/AR
cp fixed/{inputs.csv,assets.json} results/
df -B1 / "$KDA_DATA_ROOT" /dev/shm > results/disk.before
nvidia-smi --query-gpu=timestamp,uuid,name,memory.total,memory.used,driver_version,power.limit --format=csv >results/gpu.before
sha256sum package/*.py Ling_KDA_FastMTP/*.py verified.py instrument.py runtime.sh base.sh > results/preflight.sha
