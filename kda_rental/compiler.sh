set -euo pipefail
p=/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128/run/kda_rental_20261201
cd /srv/recurrent-assets
cc=.conda/envs/spatialcoc
shopt -s nullglob
files=("$cc"/bin/x86_64-conda-linux-gnu-* "$cc"/lib/gcc "$cc"/libexec/gcc "$cc"/x86_64-conda-linux-gnu "$cc"/lib/libstdc++.so* "$cc"/lib/libgcc_s.so* "$cc"/lib/libgmp.so* "$cc"/lib/libmpfr.so* "$cc"/lib/libmpc.so* "$cc"/lib/libisl.so* "$cc"/lib/libbfd* "$cc"/lib/libz*.so* "$cc"/lib/libctf* "$cc"/lib/libsframe* "$cc"/lib/libopcodes* "$cc"/lib/libiconv.so*)
tar -cf - "${files[@]}" | gzip -1 > "$p/staging/compiler.tgz.part"
mv "$p/staging/compiler.tgz.part" "$p/staging/compiler.tgz"
cd "$p/staging"
sha256sum compiler.tgz > compiler.sha256
rsync -rt --timeout=180 --partial -e "$p/transport_keys/ssh-transfer" compiler.tgz compiler.sha256 kda-rental.example.invalid:in/
date -u > "$p/compiler_sent.ok"
