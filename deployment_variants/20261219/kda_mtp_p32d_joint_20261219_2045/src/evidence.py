"""Setup-only checks. Do not add synchronizations to live decoding."""
from pathlib import Path
import sys,hashlib
from runner import dest,put
def loaded(model, draft=None):
 import torch
 data={}
 for name,module in sorted(sys.modules.items()):
  if not (name.startswith('sglang.') or name in ['runner','worker','grouped','numeric','numeric_mla','layers','branches','snapshot','telemetry']):continue
  p=getattr(module,'__file__',None)
  if not p or not Path(p).is_file() or not p.endswith('.py'):continue
  data[name]={'location':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()}
 receipt={'sources':data,'target':type(model).__name__,'dtype':str(model.lm_head.weight.dtype),'embedding':list(model.model.word_embeddings.weight.shape),'lm_head':list(model.lm_head.weight.shape)}
 assert model.model.word_embeddings.weight.dtype==model.lm_head.weight.dtype==torch.bfloat16
 assert receipt['embedding'][0]==receipt['lm_head'][0]==157184
 if draft is not None:
  receipt.update(nextn=type(draft).__name__,same_embed=model.model.word_embeddings.weight.data_ptr()==draft.model.word_embeddings.weight.data_ptr(),same_head=model.lm_head.weight.data_ptr()==draft.lm_head.weight.data_ptr())
  assert receipt['same_embed'] and receipt['same_head'],{k:v for k,v in receipt.items() if k!='sources'}
 put(dest/'loaded.json',receipt)
