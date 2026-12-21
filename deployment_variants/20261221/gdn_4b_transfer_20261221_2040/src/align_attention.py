"""Target only. GQA, BF16 KV, 32 fixed strided shards, FP32 partials and merge.
The same absolute logical key always belongs to the same tile/split, even as the
boundary between committed pages and the current causal suffix moves.
"""
import triton,triton.language as tl,torch
@triton.jit(do_not_specialize=['w'])
def scan(Q,K,V,Kp,Vp,Ptr,Pages,Part,Stat,w,SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,AR:tl.constexpr):
 group=tl.program_id(0)
 t=tl.program_id(1)*4
 split=tl.program_id(2)
 row=tl.arange(0,16)
 h=group*4+row%4
 r=t+row//4
 d=tl.arange(0,256)
 start=tl.load(Ptr)
 prefix=tl.load(Ptr+1)-start
 length=prefix if AR else prefix+w
 q=tl.load(Q+r[:,None]*SQ+h[:,None]*256+d[None,:],r[:,None]<w,0.)
 mx=tl.full((16,),-float('inf'),tl.float32)
 den=tl.zeros((16,),tl.float32); acc=tl.zeros((16,256),tl.float32)
 for j in tl.range(split*32,length,1024):
  z=j+tl.arange(0,32)
  loc=tl.load(Pages+start+z,mask=z<prefix,other=0).to(tl.int64)
  p=loc[:,None]*1024+group*256+d[None,:]
  kp=Kp+p;vp=Vp+p
  if not AR:
   kp=tl.where(z[:,None]<prefix,kp,K+(z[:,None]-prefix)*SK+group*256+d[None,:])
   vp=tl.where(z[:,None]<prefix,vp,V+(z[:,None]-prefix)*SV+group*256+d[None,:])
  k=tl.load(kp,z[:,None]<length,0.)
  v=tl.load(vp,z[:,None]<length,0.)
  score=tl.dot(q,tl.trans(k))*0.0625
  last=length-w+r
  score=tl.where(z[None,:]<=last[:,None],score,-float('inf'))
  top=tl.maximum(mx,tl.max(score,1))
  # A new shard may have no visible keys in an early causal row. Keep its weight zero.
  pivot=tl.where(top==-float("inf"),0.,top) if not AR else top
  factor=tl.exp(mx-pivot);p0=tl.exp(score-pivot[:,None])
  acc=acc*factor[:,None]+tl.dot(p0.to(v.dtype),v)
  den=den*factor+tl.sum(p0,1);mx=top
 off=(r*16+h)*32+split
 tl.store(Part+off[:,None]*256+d[None,:],acc,(r<w)[:,None])
 tl.store(Stat+off*2,mx,r<w)
 tl.store(Stat+off*2+1,den,r<w)
@triton.jit
def reduce(Part,Stat,O):
 row=tl.program_id(0)
 spl=tl.arange(0,32)+row*32;d=tl.arange(0,256)
 hi=tl.load(Stat+spl*2);den=tl.load(Stat+spl*2+1)
 fac=tl.exp(hi-tl.max(hi,0))
 acc=tl.load(Part+spl[:,None]*256+d[None,:])
 out=tl.sum(acc*fac[:,None],0)/tl.sum(den*fac,0)
 tl.store(O+row*256+d,out)
scratch=None
seen=set()
def forward(q,k,v,o,kp,vp,ptr,pages,ar):
 global scratch
 w=len(q)
 assert kp.shape[1:]==vp.shape[1:]==(4,256) and kp.is_contiguous() and vp.is_contiguous() and o.is_contiguous()
 assert q.shape[1:]==(16,256) and q.stride(1)==256 and q.dtype==kp.dtype==vp.dtype==torch.bfloat16
 assert ptr.numel()>=2 and (w==1)==ar
 if scratch is None:scratch=(torch.empty((16,16,32,256),dtype=torch.float32,device=q.device),torch.empty((16,16,32,2),dtype=torch.float32,device=q.device))
 if w not in seen and torch.cuda.is_current_stream_capturing():
  seen.add(w);print('P0_SHARD',w,ar,32,flush=True)
 scan[(4,triton.cdiv(w,4),32)](q,k,v,kp,vp,ptr,pages,*scratch,w,q.stride(0),k.stride(0),v.stride(0),ar,num_warps=4,num_stages=2)
 reduce[(16*w,)](*scratch,o,num_warps=4)
def install_target(ar):
 if not ar:return
 from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
 base=TritonAttnBackend.__init__
 def hook(self,*a,**kw):
  base(self,*a,**kw)
  def decode(q,kp,vp,o,ptr,pages,*args,**kw):
   assert self.page_size==1 and not self.use_mla and kw['sinks'] is None and kw['score_mod'] is None
   return forward(q,kp,vp,o,kp,vp,ptr,pages,True)
  self.decode_attention_fwd=decode
 TritonAttnBackend.__init__=hook
