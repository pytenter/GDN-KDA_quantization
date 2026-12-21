source base.sh
gpu
cd Ling_KDA_FastMTP
sha256sum -c SHA256SUMS
"$PY" test_training.py
"$PY" panel.py "$P27" --keys "$RUN/anchors.csv" > "$RUN/base_audit.json"
cat "$RUN/base_audit.json"
"$PY" check_reference.py --target "$P2_TARGET" --base "$BASE" --reviewed-local-model-code
