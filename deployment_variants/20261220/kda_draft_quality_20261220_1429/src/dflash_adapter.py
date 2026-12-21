"""Tree-free, one anchor + 15 masks. Never loads a target solution or a draft seed."""
import sys,os,json,csv,hashlib,time,platform
from pathlib import Path
sys.path.insert(0,str(Path('upstream/training').resolve()))
import torch
import torch.nn.functional as F
import transformers
from transformers import DynamicCache,Qwen3Config
from safetensors.torch import load_file,safe_open
from specforge.modeling.draft.dflash import DFlashDraftModel
from runner import put,read,rows,ids,h,dest
HERE=Path('models/D')
def sha(p):
 v=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<21),b''):v.update(b)
 return v.hexdigest()
def build(device):
 for x in Path('fixed/upstream.sha').read_text().splitlines():
  digest,name=x.split()
  if name.startswith('training/'):assert sha(Path('upstream')/name)==digest
 info=read('fixed/official.json')
 for f,m in info['files'].items():assert sha(HERE/f)==m['sha256']
 config=Qwen3Config.from_dict(read(HERE/'config.json'))
 config._attn_implementation='sdpa'
 # Load only the learned parameters in BF16, preserving rotary buffers.
 model=DFlashDraftModel(config)
 state=load_file(HERE/'model.safetensors',device='cpu')
 drop=read('results/heads.json')['D']['excluded']
 assert len(drop)==7 and sorted(drop)==sorted(k for k in state if k.startswith('ubtree_selector.'))
 for k in drop:del state[k]
 assert len(state)==58 and set(state)==set(dict(model.named_parameters()))
 assert {w.dtype for w in state.values()}=={torch.bfloat16}
 model.load_state_dict(state,strict=True,assign=True)
 assert all(torch.equal(w,state[k]) for k,w in model.named_parameters())
 assert model.target_layer_ids==[4,8,12,16,22] and model.block_size==16 and model.mask_token_id==156892
 assert model.rotary_emb.inv_freq.dtype==torch.float32
 model.eval().requires_grad_(False).to(device)
 root=Path(os.environ['P2_TARGET'])
 files=read(root/'model.safetensors.index.json')['weight_map']
 def weight(k):
  with safe_open(root/files[k],framework='pt') as f:v=f.get_tensor(k)
  assert v.dtype==torch.bfloat16 and list(v.shape)==[157184,1536]
  return v.to(device),hashlib.sha256(v.view(torch.uint8).numpy()).hexdigest()
 emb,eh=weight('model.word_embeddings.weight')
 head,lh=weight('lm_head.weight')
 configinfo=dict(embedding=eh,head=lh,official=info['revision'],selector_excluded=drop,loaded=sorted(state),rotary_dtype=str(model.rotary_emb.inv_freq.dtype),attention=model.config._attn_implementation,torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),cuda=torch.version.cuda)
 assert configinfo['attention']=='sdpa'
 return model,emb,head,configinfo
def compare(a,b):
 d=a.float()-b.float()
 return dict(neq=int(d.count_nonzero()),max_abs=d.abs().max().item(),rel_l2=(d.norm()/a.float().norm().clamp_min(1e-12)).item())
def compare_run(ref,run):
 u,v=ref['ids'],run['ids']
 return dict(first=next((i+1 for i,(a,b) in enumerate(zip(u,v)) if a!=b),None),
             top1=sum(a==b for a,b in zip(u,v)),logits=compare(ref['logits'],run['logits']),
             layers=[compare(a,b) for a,b in zip(ref['layers'],run['layers'])],block=compare(ref['block'],run['block']))
def verify_equal(diff):
 return diff['first'] is None and not any(x['neq'] for x in [*diff['layers'],diff['block'],diff['logits']])
def sample(model,emb,head,feature,anchor,ctx,cache,ref=False,inspect=False):
 prev=cache.get_seq_length()
 assert 0<=prev<ctx and feature.shape==(1,ctx-prev,7680)
 noise=torch.full((1,16),model.mask_token_id,device=emb.device,dtype=torch.long)
 noise[:,0]=anchor
 position=torch.arange(prev,ctx+16,device=emb.device).view(1,-1)
 marks=[torch.cuda.Event(enable_timing=True) for _ in range(4)] if emb.is_cuda else []
 layers=[];hooks=[]
 if inspect:
  for layer in model.layers:
   hooks.append(layer.register_forward_hook(lambda mod,a,out:layers.append(out.clone())))
 if marks:torch.cuda.synchronize();marks[0].record()
 block=F.embedding(noise,emb)
 if ref:
  y=model(position_ids=position,noise_embedding=block,target_hidden=feature,past_key_values=cache,use_cache=True,is_causal=False)
 else:
  a=model.hidden_norm(model.fc(feature))
  y=block
  rotary=model.rotary_emb(block,position)
  for layer in model.layers:
   y=layer(hidden_states=y,target_hidden=a,attention_mask=None,position_ids=position,past_key_value=cache,use_cache=True,position_embeddings=rotary,is_causal=False)
  y=model.norm(y)
 if marks:marks[1].record()
 logits=F.linear(y[0,1:],head)
 cand=logits.argmax(dim=-1)
 if marks:marks[2].record()
 assert cache.get_seq_length()==ctx+16
 cache.crop(ctx)
 if marks:marks[3].record();torch.cuda.synchronize()
 assert all(cache.get_seq_length(layer_idx=i)==ctx for i in range(5))
 for hk in hooks:hk.remove()
 assert logits.shape==(15,157184) and torch.isfinite(logits).all() and len(layers)==5*int(inspect)
 times=[a.elapsed_time(b) for a,b in zip(marks,marks[1:])]
 return dict(ids=cand.tolist(),block=block,logits=logits,layers=layers,ms=times,prev=prev)
def feature_file(key):
 f=read('private/context/'+key+'.json')
 p=Path(os.environ['QSTORE'])/f['attempt']/(key+'.bf16')
 assert p.stat().st_size==f['limit']*15360 and sha(p)==f['sha256']
 return p,f
def slice_prefix(path,start,ctx,device):
 assert ctx>start
 with open(path,'rb') as stream:
  stream.seek(start*15360);blob=bytearray(stream.read((ctx-start)*15360))
 assert len(blob)==(ctx-start)*15360
 cpu=torch.frombuffer(blob,dtype=torch.bfloat16).reshape(1,ctx-start,7680)
 tok=cpu.to(device)
 assert torch.isfinite(tok).all()
 return tok
def audit(model,emb,head,key):
 p,ctxinfo=feature_file(key)
 cache=DynamicCache()
 checks=[]
 for entry in ctxinfo['starts'][:2]:
  ctx=entry['context'];anchor=entry['bonus']
  full=slice_prefix(p,0,ctx,emb.device)
  y=sample(model,emb,head,full,anchor,ctx,DynamicCache(),ref=True,inspect=True)
  d=sample(model,emb,head,full,anchor,ctx,DynamicCache(),inspect=True)
  z=sample(model,emb,head,full[:,cache.get_seq_length():],anchor,ctx,cache,inspect=True)
  # Prefix is immutable. Evaluate again with a different, isolated dummy future.
  left=[0]*15;right=[1]*15
  before=[a==b for a,b in zip(d['ids'],left)]
  d2=sample(model,emb,head,full,anchor,ctx,DynamicCache(),inspect=True)
  after=[a==b for a,b in zip(d2['ids'],right)]
  assert d['ids']==d2['ids']
  checks.append(dict(key=key,anchor=entry['anchor'],positions=ctx,full=compare_run(y,d),incremental=compare_run(y,z),dummy_future_changed=left!=right,candidate_hashes=[ids(d['ids']),ids(d2['ids'])]))
  put(dest/(key+'.smoke.json'),checks)
  assert verify_equal(checks[-1]['full'])
 assert len(checks)==2
 return checks

@torch.inference_mode()
def main():
 cpu='--cpu' in sys.argv
 if not cpu:
  assert torch.cuda.device_count()==1
  g=torch.cuda.get_device_properties(0)
  assert g.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(g.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES']
 model,emb,head,info=build('cpu' if cpu else 'cuda')
 if cpu:
  for n in (85,123):
   f=torch.zeros(1,n,7680,dtype=torch.bfloat16)
   a=sample(model,emb,head,f,1,n,DynamicCache(),ref=True,inspect=True)
   b=sample(model,emb,head,f,1,n,DynamicCache(),inspect=True)
   assert verify_equal(compare_run(a,b))
  print('D CPU smoke OK',len(info['loaded']),info['attention']);return
 info.update(gpu=g.name,uuid=str(g.uuid),arch=list(torch.cuda.get_device_capability()),start=time.time())
 put(dest/'manifest.json',info)
 index=read('private/context/ready.json')
 assert len(index)==31 and all(sha('private/context/'+k+'.json')==v for k,v in index.items())
 test=['v3-speed8-096','v3-speed32-110']
 checks=[row for key in test for row in audit(model,emb,head,key)]
 incremental=all(verify_equal(r['incremental']) for r in checks)
 put(dest/'gates.json',dict(checks=checks,incremental=incremental))
 print('D gate',incremental,flush=True)
 torch.cuda.reset_peak_memory_stats()
 sealed={}
 for key in sorted(index):
  p,context=feature_file(key)
  q=Path('raw/D')/(key+'.json')
  receipt=q.with_suffix('.sha')
  if not receipt.exists():
   chains=[];cache=DynamicCache()
   for z in context['starts']:
    ctx=z['context'];a=z['anchor']
    if not incremental:cache=DynamicCache()
    feature=slice_prefix(p,cache.get_seq_length(),ctx,'cuda')
    out=sample(model,emb,head,feature,z['bonus'],ctx,cache)
    assert len(out['ms'])==3
    chains.append(dict(key=key,anchor=a,context=ctx,prefix_sha=z['prefix_sha'],ids=out['ids'],candidate_sha=ids(out['ids']),prev=out['prev'],ms=out['ms']))
    del out,feature
   put(q,dict(attempt=dest.name,chains=chains,incremental=incremental,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
   put(receipt,sha(q))
  assert read(receipt)==sha(q)
  sealed[key]=read(receipt)
  print('SEALED D',key,len(read(q)['chains']),len(sealed),flush=True)
 put('raw/D/complete.json',dict(n=len(sealed),files=sealed))
if __name__=='__main__':main()
