from ledger import align,collect,replay,smoke,job
import torch
from runner import put,dest
TAGS={'H1','H3','H5'}
def use_t(method):return method.split('_')[-1] in TAGS
def install(on,D):
 orig=D._draft_extend_for_prefill
 def tail(d,b,hidden,next_ids,*a,**kw):
  if on.c.get('prefilling') and on.want_t:
   on.tbuf.copy_(hidden[-1])
   if align:
    on.source=dict(width=0,row=-1,before='prefill',neighbor=hidden[-2].clone() if len(hidden)>1 else None)
  return orig(d,b,hidden,next_ids,*a,**kw)
 D._draft_extend_for_prefill=tail
def enter(on,w):
 from sglang.srt.layers.logits_processor import LogitsProcessor as LP
 on.tbuf=torch.zeros(1536,dtype=torch.bfloat16,device='cuda')
 on.want_t=False;on.sampling=False
 if align:
  on.orig_lp=LP._compute_lm_head
  def hook(lp,x,head,*args,**kwargs):
   on.last_m=x
   return on.orig_lp(lp,x,head,*args,**kwargs)
  LP._compute_lm_head=hook
def leave(on):
 if align:
  from sglang.srt.layers.logits_processor import LogitsProcessor as LP
  LP._compute_lm_head=on.orig_lp
def keep(on,res,w):
 if not on.want_t:return
 y=res.logits_output
 ix=(res.accept_lens.long()-1).view(-1)
 assert y.hidden_states.shape==(w,1536)
 torch.index_select(y.hidden_states,0,ix,out=on.tbuf.view(1,-1))
 if align:
  j=int(ix[0]);assert 0<=j<w
  on.source=dict(width=w,row=j,before='verify',neighbor=y.hidden_states[(j+1)%w].clone(),logit=y.next_token_logits[j].clone(),id=int(res.next_token_ids.flatten()[j]))
def headcheck(on):
 from numeric import fixed
 u=on.source;w=on.worker.target_worker.model_runner.model.lm_head.weight
 d=on.worker.draft_worker.draft_runner.model
 s=on.seg
 m=s.carry
 assert torch.equal(s.hidden[1],m[0]) and m.shape==(1,1536)
 def check(v,score,token,neighbor,is_target):
  def lm(x):
   if is_target and u['width']:return fixed(x.view(1,-1),w)[0].float()
   return torch.mm(x.view(1,-1),w.T)[0].float()
  y=lm(v);e=(y-score).abs()
  out=dict(argmax_equal=int(y.argmax())==int(score.argmax())==token,max_abs=float(e.max()),prob_error=abs(float(y.softmax(0)[token])-float(score.softmax(0)[token])),neighbor_max_abs=float((lm(neighbor)-score).abs().max()) if neighbor is not None else None)
  assert out['argmax_equal'] and out['max_abs']==0,out
  return out
 return dict(prev_width=u['width'],selected=u['row'],T=check(on.tbuf,u['logit'],u['id'],u['neighbor'],True),M=check(m[0],s.logits[1],int(s.tokens[0,1]),s.static.spec_info.hidden_states[0],False))
def lock(on):
 from branches import digest
 s=on.seg
 if align:
  result=headcheck(on)
  on.sgraph['F1_2'].replay()
  a=(digest(s.values[0,:2,0],s.values[0,1,5],on.tbuf,s.carry),int(on.answer))
  s.logits[2].fill_(float('nan'));s.tokens[:,2].fill_(-1)
  on.sgraph['F1_2'].replay()
  assert a==(digest(s.values[0,:2,0],s.values[0,1,5],on.tbuf,s.carry),int(on.answer))
  result['no_future']=True
 else:result={}
 if collect or align:
  on.sgraph['F1_2'].replay()
 else:
  from p1_kernel import current
  current(s,0);current(s,1)
 if collect or align:
  v=torch.stack((on.tbuf,s.carry[0])).contiguous()
  assert v.dtype==torch.bfloat16
  if collect:on.vec.append(v)
  result.update(T_hash=digest(v[0]),M_hash=digest(v[1]),p1=float(s.values[0,0,0]),p2=float(s.values[0,1,0]),of=float(s.values[0,1,5]))
  on.cur['hidden']=result
 on.before_feature=(on.tbuf.clone(),s.carry[0].clone(),s.values[0,:2,0].clone())
