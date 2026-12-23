"""Freeze the adapter after deploying from prepare_batch.py and before pipeline.py."""
from pathlib import Path
import hashlib,json,sys
R=Path(__file__).resolve().parents[1]
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
m=json.loads((R/'manifest.private.json').read_bytes())
assert not (R/'frozen.json').exists() and not (R/'P1').exists()
assert all(sha(R/k)==v for k,v in m['files'].items())
paths={str(f.relative_to(R)):sha(f)for f in sorted((R/'code').iterdir()) if f.is_file()}
(R/'ops/adapter_files.json').write_text(json.dumps(paths,indent=2)+'\n')
(R/'ops/outer.sha256').write_text(''.join(sha(R/q)+'  '+q+'\n' for q in list(paths)+['ops/adapter_files.json','manifest.private.json']))
print('sealed',sha(R/'manifest.private.json'))
