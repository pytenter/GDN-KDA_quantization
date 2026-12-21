"""The existing installation deliberately stripes target shards over two volumes.
Allow only the two frozen matrices from the checked, exact files of this deployment."""
import os,csv,json
from pathlib import Path
import ling_head
from safetensors import safe_open
def read_shared(target,key):
 root=Path(os.environ["P2_TARGET"]).resolve()
 assert Path(target).resolve()==root and key in ('model.word_embeddings.weight','lm_head.weight')
 manifest={r["name"]:r["digest"] for r in csv.DictReader(open('fixed/weights.csv'))}
 index=root/"model.safetensors.index.json"
 assert ling_head.sha(index)==manifest[index.name]
 name=json.loads(index.read_bytes())["weight_map"][key]
 real=(root/name).resolve(strict=True)
 assert name==real.name and real.parent in (root,(Path(os.environ["SOURCE_RUN"])/"private/shards").resolve())
 assert ling_head.sha(real)==manifest[name]
 with safe_open(str(real),framework="pt",device="cpu") as f:
  return f.get_tensor(key)
ling_head.read_shared=read_shared
