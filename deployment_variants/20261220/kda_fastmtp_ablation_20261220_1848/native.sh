#!/usr/bin/env bash
set -euo pipefail
source base.sh
test -s results/training_all.json
export CUDA_VISIBLE_DEVICES="$SPARE_UUID"
mkdir -p private/probes
exec 7>"$PWD/private/native.lock"; flock -n 7
# The parent is CPU only. single.sh locks the confirmed GPU for each engine.
"$PY" -u deploy.py
mapfile -t arms < <("$PY" -c "import json;print(*[x['tag'] for x in json.load(open('private/train/to_native.json'))['models']],sep='\\n')")
test "${#arms[@]}" = 3
for tag in "${arms[@]}"; do
 if ! test -s "raw/$tag/complete.json";then
  echo "QUALITY $tag $(date -u)"
  bash stage.sh "$tag" "quality-$tag-$(date +%s)" B quality
 fi
done
"$PY" score.py
for tag in "${arms[@]}";do
 meta="private/probes/$tag.json"; if ! test -s "$meta";then
  probe="probe-$tag-$(date +%s)"
  echo "PROBE $probe"
  bash stage.sh "$tag" "$probe" B timing-probe
  printf '{"id":"%s"}\n' "$probe" >"$meta"
 fi
done
"$PY" bridge_check.py
sha256sum src/*.py src/single.sh runtime.sh stage.sh base.sh adapter.py fixed/{natural.csv,panel.csv,weights.csv,inputs.csv,manifest.json,assets.json} package/{design.py,sweep.py,rank_native.py,run_blocks.py} >private/method.sha
ENGINE_ID=$(sha256sum private/method.sha|cut -d' ' -f1)
export ENGINE_ID
echo "NATIVE $ENGINE_ID $(date -u)"
opts=(--models "$RUN/train/to_native.json" --reference "$P27/natural.csv")
trap 'if test -n "${monitor:-}";then kill "$monitor" 2>/dev/null||:;fi' EXIT
nvidia-smi --query-gpu=timestamp,index,uuid,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 15 >> "$RUN/gpu_load.csv" 7>&- & monitor=$!
"$PY" -u package/run_blocks.py "${opts[@]}" --incumbent "$OLD_R4" --adapter "$PWD/adapter.py" --engine-id "$ENGINE_ID" --out "$RUN/native" 2>&1 |tee -a "$RUN/native.log"
kill "$monitor" || :
monitor=
if ! test -s "$RUN/score/decision.json";then
 mark="$RUN/score_$(date +%s)"
 "$PY" -u package/rank_native.py "${opts[@]}" --csv "$RUN/native/natural.csv" --out "$mark"
 ln -s "$mark" "$RUN/score"
fi
echo "SCORED $(date -u)"
