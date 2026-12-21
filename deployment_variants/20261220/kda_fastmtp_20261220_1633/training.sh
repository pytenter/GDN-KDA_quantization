source base.sh
gpu
test -s results/features.json
test -s results/service.json
export OMP_NUM_THREADS=4
common=(--target "$P2_TARGET" --base "$BASE" --features "$RUN/features" --accum 2 --windows 16 --scope full --lr 1e-5 --beta 0.6 --seed 446)
case "$1" in
 smoke)
  "$PY" -u train.py --inspect
  root=/dev/shm/$(basename "$PWD")-"$2"
  mkdir "$root"
  mkdir "$root/features"
  "$PY" - "$root/features" <<'PY'
from pathlib import Path
import sys
from pilot import catalog,Config
groups,_=catalog('private/features',Config())
for p,_,_ in groups['train'][:4]+groups['dev'][:2]:
 (Path(sys.argv[1])/p.name).symlink_to(p.resolve())
PY
  "$PY" -u train.py "${common[@]}" --features "$root/features" --out "$root/check" --steps 2 --eval-windows 1 --arms S1 R4
  mkdir -p "ops/$2-receipts"
  (cd "$root/check"; tar --exclude="*.safetensors" -cf - .) | tar -C "ops/$2-receipts" -xf -
  ;;
 formal)
  "$PY" -u train.py "${common[@]}" --steps 256 --eval-windows 4 --out "$RUN/paired" ;;
 *) exit 2;;
esac
