import os,json,torch,hashlib
from pathlib import Path
def check_mtp(draft):
 from safetensors import safe_open
 base=Path(os.environ['M'])
 mapping=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
 live=dict(draft.named_parameters())
 state={}
 for key,file in mapping.items():
  if not key.startswith('mtp.'):continue
  name=key.replace('mtp.','model.').replace('model.fc','fc').replace('model.pre_fc','pre_fc').replace('.self_attn.','.')
  with safe_open(base/file,framework='pt',device='cpu') as h:orig=h.get_tensor(key)
  part=None
  for alias,joined,num,index in [('q_proj','qkv_proj',3,0),('k_proj','qkv_proj',3,1),('v_proj','qkv_proj',3,2),('gate_proj','gate_up_proj',2,0),('up_proj','gate_up_proj',2,1)]:
   if alias in name:
    name=name.replace(alias,joined)
    part=(num,index)
    break
  assert name in live,(key,name,list(live)[:20])
  val=live[name].detach()
  if part:
   if part[0]==2:val=val.chunk(2,dim=0)[part[1]]
   else:val=val.split([8192,1024,1024],dim=0)[part[1]]
  assert orig.dtype==val.dtype==torch.bfloat16 and torch.equal(orig,val.cpu()),(key,orig.shape,val.shape)
  state[key]=dict(shape=list(orig.shape),sha=hashlib.sha256(orig.view(torch.uint8).numpy()).hexdigest())
 assert len(state)==15
 (Path(os.environ['EARLY_ONLINE_OUT'])/'mtp_check.json').write_text(json.dumps(state))
 print('Q4_MTP_MATCHED',len(state),flush=True)
