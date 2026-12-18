"""P0 only. Device reductions on cloned, pre-extend logits. Not used in timing."""
import torch,os,json,hashlib
from pathlib import Path
from functools import wraps
bank={};meta={};hits=None;capture=False;seen=set()
def inspect_logits(x):
 y=x.clone()
 assert y.ndim==2 and 0<len(y)<=16 and torch.isfinite(y).all()
 ids=y.argmax(-1); counts=(y==y.gather(1,ids[:,None])).sum(-1)
 return y,ids.tolist(),counts.tolist()
def validate(cand,output,top):
 n=len(output)
 assert len(top)==len(cand) and 1<=n<=len(top)
 assert output==top[:n] and cand[1:n]==output[:-1] and (n==len(top) or cand[n]!=top[n-1]),(cand,output,top)
def put(label,x):
 global hits
 if not capture:return
 if not torch.cuda.is_current_stream_capturing():return
 x=x.reshape(rows,-1)
 if label not in bank:
  bank[label]=x.new_empty(16,x.shape[-1]);meta[label]=len(meta)
 assert bank[label].dtype==x.dtype and bank[label].shape[1]==x.shape[-1]
 bank[label][:rows].copy_(x)
 hits[meta[label]].add_(32+rows)
def clear():
 if hits is not None:hits.zero_()
def get(w):
 d=hits.cpu().tolist()
 bad=[(k,d[i])for k,i in meta.items() if d[i]!=32+w]
 assert not bad and len(bank)>=200,(bad[:10],w,len(bank))
 assert all(str(i)+'.core' in bank for i in range(32)) and 'final_norm' in bank
 return {k:v[:w].cpu().clone()for k,v in bank.items()}
def stats(x,y):
 x=x.float();y=y.float();d=x-y
 return dict(ne=int((x!=y).sum()),size=x.numel(),max=d.abs().max().item(),rel=(d.norm()/x.norm().clamp_min(1e-12)).item())
def describe(a,b,m):
 assert a.keys()==b.keys()
 out={};first=None
 for label,x in a.items():
  i=x[:m];j=b[label][:m]
  if torch.equal(i,j):continue
  if first is None:first=label
  if label in (first,'0.ba','0.qkvz','0.core','0.attn','0.mlp','3.core','3.q','3.k','3.v','31.resid','final_norm'):
   u=int((i!=j).any(1).nonzero()[0,0])
   out[label]=dict(row=u,first_row=stats(i[u],j[u]),**stats(i,j))
 return dict(first=first,stats=out)
def record_scope(mode,label,n):
 key=(mode,label,n,bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
 if torch.cuda.is_current_stream_capturing() and key not in seen:
  print('P0_CAPTURE',*key,flush=True);seen.add(key)
def setup(fix,diagnose,ar):
 import numeric
 numeric.install(fix,ar)
 from sglang.srt.models import qwen3_5 as q
 from sglang.srt.layers.logits_processor import LogitsProcessor
 global hits
 # Initialise counters lazily on the first target call in the scheduler, before capture.
 def target(mode):return mode.is_decode() if ar else mode.is_target_verify()
 def attach(cls):
  old=cls.forward
  @wraps(old)
  def decoder(self,*args,**kw):
   global capture,rows,hits
   fb=kw.get('forward_batch',args[3] if len(args)>3 else None)
   if self.layer_id>=32 or fb is None or not target(fb.forward_mode):return old(self,*args,**kw)
   mode='ar' if ar else 'verify';idx=str(self.layer_id)
   if diagnose and hits is None:hits=torch.zeros(512,dtype=torch.int32,device='cuda')
   prior=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
   change=fix=='decoder' and not ar or fix in ('alloff','ba')
   if change:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
   try:
    capture=diagnose;numeric.active=True
    y=old(self,*args,**kw)
    if self.layer_id in (0,31):record_scope(mode,idx,len(y[0]))
    if diagnose:
     put(idx+'.mlp',y[0])
     if y[1] is not None:put(idx+'.resid',y[1])
    return y
   finally:
    capture=False;numeric.active=False
    if change:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prior
  cls.forward=decoder
 for cls in (q.Qwen3_5LinearDecoderLayer,q.Qwen3_5AttentionDecoderLayer):attach(cls)
 head=LogitsProcessor._get_logits
 @wraps(head)
 def get_logits(self,hidden_states,lm_head,logits_metadata,*a,**kw):
  global capture,rows
  if not target(logits_metadata.forward_mode):return head(self,hidden_states,lm_head,logits_metadata,*a,**kw)
  change=fix in ('alloff','ba');prior=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
  if change:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
  try:
   if diagnose:
    capture=True;rows=len(hidden_states);put('final_norm',hidden_states)
   numeric.active=True
   record_scope('ar' if ar else 'verify','lm',len(hidden_states))
   return head(self,hidden_states,lm_head,logits_metadata,*a,**kw)
  finally:
   capture=False;numeric.active=False
   if change:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prior
 LogitsProcessor._get_logits=get_logits
 if not diagnose:return
 def instrument(klass,name,full):
  fn=getattr(klass,name)
  @wraps(fn)
  def att(self,*args,**kw):
   global rows
   if not capture:return fn(self,*args,**kw)
   label=str(self.layer_id)+'.'
   h=kw.get('hidden_states',args[1 if full else 0] if len(args)>int(full) else None)
   rows=len(h);put(label+'x',h)
   def hook(module,inputs,result):
    if full:
     for k,t in zip(('q','k','v'),inputs[:3]):put(label+k,t)
    put(label+'core',result[0] if isinstance(result,tuple) else result)
   handle=self.attn.register_forward_hook(hook)
   aux=None if full else self.norm.register_forward_hook(lambda mod,inputs,res:put(label+'gated',res))
   try:y=fn(self,*args,**kw)
   finally:
    handle.remove()
    if aux is not None:aux.remove()
   put(label+'attn',y);return y
  setattr(klass,name,att)
 instrument(q.Qwen3_5GatedDeltaNet,'forward',False)
 instrument(q.Qwen3_5AttentionDecoderLayer,'self_attention',True)
 old=q.Qwen3_5GatedDeltaNet._forward_input_proj
 @wraps(old)
 def projection(self,x):
  y=old(self,x)
  if capture:
   label=str(self.layer_id)+'.';put(label+'qkvz',y[0]);put(label+'ba',y[1])
  return y
 q.Qwen3_5GatedDeltaNet._forward_input_proj=projection
 if ar:
  from sglang.srt.managers.scheduler import Scheduler
  orig=Scheduler.run_batch
  step={}
  @wraps(orig)
  def run(self,batch,*args,**kw):
   rid=batch.reqs[0].rid if batch.reqs else ''
   live=rid.startswith('early:') and 'warm-' not in rid and batch.forward_mode.is_decode()
   if live:torch.cuda.synchronize();clear();torch.cuda.synchronize()
   y=orig(self,batch,*args,**kw)
   if live:
    i=step[rid]=step.get(rid,0)+1
    if i in [1,2,7,56]:
     torch.cuda.synchronize();d=get(1);l=y.logits_output.next_token_logits
     z,ids,ties=inspect_logits(l)
     file=Path(os.environ['EARLY_ONLINE_OUT'])/(rid.split(':')[2]+'.ar'+str(i)+'.pt')
     torch.save((d,z.cpu()),file)
     print('AR_PROBE',rid,i,len(d),ids,ties,y.can_run_cuda_graph,flush=True)
   return y
  Scheduler.run_batch=run
