"""GDN-only P0. Exact closed-loop replay of RAW accepted entries, same order at every history partition.
No cursor movement here. Original scheduler owns acceptance and circular rollback.
Each SM tile loads the checkpoint once and applies the recurrence for all live rows in one kernel.
"""
import torch, triton, triton.language as tl
import importlib
@triton.jit
def _update(h,k,v,g,beta):
 k=k/tl.sqrt(tl.sum(k*k,0)+1.e-6)
 h=h*tl.exp(g)
 d=(v-tl.sum(h*k[None,:],1))*beta
 return h+d[:,None]*k[None,:],d,k

@triton.jit(do_not_specialize=['length'])
def _closed(S,Slot,WP,Base,Flush,RawK,RawV,G,Beta,D,Kbuf,Q,K,V,A,B,AL,DT,O,length,
            QS:tl.constexpr,KS:tl.constexpr,VS:tl.constexpr,AS:tl.constexpr,BS:tl.constexpr,
            AR:tl.constexpr,FOLD:tl.constexpr,FORCE:tl.constexpr,BV:tl.constexpr):
 hv=tl.program_id(0);vh=tl.program_id(1);kh=hv//2
 sk=tl.arange(0,128);sv=vh*BV+tl.arange(0,BV)
 slot=tl.load(Slot).to(tl.int32)
 if slot<0:
  return
 if AR:
  pos=tl.load(WP).to(tl.int32)
  base=0
  flush=pos==31
  if FORCE:flush=flush|(tl.load(Flush)!=0)
 else:
  pos=tl.load(WP+slot).to(tl.int32)
  base=tl.load(Base+slot).to(tl.int32)
  flush=tl.load(Flush+slot)!=0
  if FOLD:
   if not flush:return
  else:
   if flush:
    base=(base+pos)&31
    pos=0
 s=S+((slot*32+hv)*128+sv[:,None])*128+sk[None,:]
 h=tl.load(s).to(tl.float32)
 rk=(slot*16+kh)*32
 rv=(slot*32+hv)*32
 for t in range(0,pos):
  r=(base+t)&31
  k=tl.load(RawK+(rk+r)*128+sk).to(tl.float32)
  v=tl.load(RawV+(rv+r)*128+sv).to(tl.float32)
  g=tl.load(G+rv+r).to(tl.float32)
  beta=tl.load(Beta+rv+r).to(tl.float32)
  h,d,kn=_update(h,k,v,g,beta)
 if FOLD:
  tl.store(s,h)
 else:
  for i in range(0,length):
   r=(base+pos+i)&31
   k=tl.load(K+i*KS+kh*128+sk).to(tl.float32)
   v=tl.load(V+i*VS+hv*128+sv).to(tl.float32)
   q=tl.load(Q+i*QS+kh*128+sk).to(tl.float32)
   a=tl.load(A+i*AS+hv).to(tl.float32)+tl.load(DT+hv).to(tl.float32)
   b=tl.load(B+i*BS+hv).to(tl.float32)
   g=-tl.exp(tl.load(AL+hv).to(tl.float32))*tl.where(a<=20.,tl.log(1.+tl.exp(a)),a)
   beta=1./(1.+tl.exp(-b))
   h,d,kn=_update(h,k,v,g,beta)
   q=q/tl.sqrt(tl.sum(q*q,0)+1.e-6)*0.08838834764831845
   y=tl.sum(h*q[None,:],1)
   tl.store(O+(i*32+hv)*128+sv,y)
   tl.store(RawV+(rv+r)*128+sv,v)
   if not AR:tl.store(D+(rv+r)*128+sv,d)
   if vh==0:
    tl.store(G+rv+r,g)
    tl.store(Beta+rv+r,beta)
    if hv%2==0:
     tl.store(RawK+(rk+r)*128+sk,k)
     if not AR:tl.store(Kbuf+(rk+r)*128+sk,kn)
  if AR:
   if flush:tl.store(s,h)

beta_rings={}
hit=set()
def step(ar,kw):
 q,k,v=kw['q'],kw['k'],kw['v'];a,b=kw['a'],kw['b'];L=q.shape[0]
 state=kw['checkpoint_state']
 assert state.shape[1:]==(32,128,128) and state.dtype==torch.float32 and state.is_contiguous()
 assert kw['use_qk_l2norm_in_kernel'] and abs(kw['scale']-128**-.5)<1e-10 and kw['ssm_state_indices'].numel()==1
 assert q.numel()==k.numel()==L*2048 and v.numel()==L*4096 and 1<=L<=16 and (L==1)==ar
 assert all(x.stride(-1)==1 for x in (q,k,v,a,b))
 assert all(kw[f].is_contiguous() for f in ('g_cache','rawk_cache','rawv_cache','beta_cache','out'))
 assert kw['g_cache'].shape[1:]==(32,32) and kw['g_cache'].dtype==torch.float32
 if L not in hit and torch.cuda.is_current_stream_capturing():
  hit.add(L);print('P0_CLOSED',ar,L,q.stride(),k.stride(),v.stride(),a.stride(),b.stride(),flush=True)
 BV=8
 for fold in ([False] if ar else [True,False]):
  _closed[(32,128//BV)](state,kw['ssm_state_indices'],kw['write_pos'],kw.get('cache_base'),kw.get('is_flush'),
   kw['rawk_cache'],kw['rawv_cache'],kw['g_cache'],kw['beta_cache'],kw['d_cache'],kw['k_cache'],
   q,k,v,a,b,kw['A_log'],kw['dt_bias'],kw['out'],L,q.stride(0),k.stride(0),v.stride(0),a.stride(0),b.stride(0),
   ar,fold,kw.get('is_flush') is not None,BV,num_warps=1,num_stages=1,enable_fp_fusion=False)
def spec(**kwargs):
 step(False,kwargs)
def ordinary(**kw):
 # Keep native one-row SGLang decode/cursor. Its two fp32 ring arrays store raw K and V;
 # beta needs one scalar per head and slot. No candidate or speculative tree allocated.
 x=kw.pop('mixed_qkv')
 assert x.shape==(1,8192)
 q,k,v=x.split((2048,2048,4096),dim=1)
 g=kw['g_cache'];key=g.data_ptr()
 if key not in beta_rings:beta_rings[key]=torch.empty_like(g)
 kw.update(q=q,k=k,v=v,checkpoint_state=kw['initial_state'],rawk_cache=kw['k_cache'],rawv_cache=kw['d_cache'],
           beta_cache=beta_rings[key],is_flush=kw['force_flush'])
 step(True,kw)
 return kw['out'],kw['initial_state']
def install(fix,ar):
 if fix not in ('noreplay','nogdn'):
  if ar:
   from sglang.srt.layers.attention.linear.kernels import gdn_triton
   gdn_triton.fused_recurrent_gdn_replayssm_decode=ordinary
  else:
   mod=importlib.import_module('sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode')
   mod.gdn_replayssm_spec_decode=spec
 if fix not in ('replay','noattn'):
  from align_attention import install_target
  install_target(ar)
