set -eu
for j in -1 0 1 2; do
  "$P" matrix.py "$j" >"$U/main$j.log" 2>&1 || { tail -20 "$U/main$j.log";exit 1; }
  cat "$U/main$j.log"
done
