"""Generate an isolated diagnostic collector from the preregistered implementation."""

from pathlib import Path
import sys

source=Path(sys.argv[1]).read_text()
pairs=(
    ('if phase=="test" and os.environ.get("READER_PROFILE_FIXTURE")=="1":',
     'if phase=="qual" and os.environ.get("READER_PROFILE_FIXTURE")=="1":'),
    ('p["samples"]=[points[i] for i in sorted({0,len(points)//2,len(points)-1})]',
     'p["samples"]=points'),
    ('gate=cpu(ring.buffers[2][:,slot:slot+1]),beta=cpu(ring.buffers[3][:,slot:slot+1]),',
     'gate=cpu(ring.buffers[2][:,slot:slot+1]),beta=cpu(ring.buffers[3][:,slot:slot+1]),\n'
     '                            delta=cpu(rp.mamba_pool.mamba_cache.replayssm_d[:,slot:slot+1]),'),
)
for old,new in pairs:
    assert source.count(old)==1
    source=source.replace(old,new)
Path(sys.argv[2]).write_text(source)
