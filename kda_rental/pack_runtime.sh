set -euo pipefail
p=/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201
cd "$p/staging"
if [ -s runtime.sha256 ] && sha256sum -c --status runtime.sha256; then exit 0; fi
cd /srv/recurrent-assets
envdir=.conda/envs/ling-sglang-aime26
archives=("$envdir/bin" "$envdir/lib" "$envdir/include" "$envdir/share" "$envdir/compiler_compat" "$envdir/x86_64-conda-linux-gnu" "$envdir/ssl" "src/sglang-v0.5.19/python" "toolchains/ling-aime26-cuda-12.8")
tar --exclude=__pycache__ --exclude='*.pyc' --exclude=.git --exclude=.pytest_cache -cf - "${archives[@]}" | gzip -1 > "$p/staging/runtime.tgz.part"
mv "$p/staging/runtime.tgz.part" "$p/staging/runtime.tgz"
cd "$p/staging"
sha256sum runtime.tgz > runtime.sha256.tmp
mv runtime.sha256.tmp runtime.sha256
date -u
