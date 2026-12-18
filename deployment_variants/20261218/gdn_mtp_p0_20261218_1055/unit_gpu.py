"""Numerical P0, synthetic only. Same kernels as service; no serving inputs here."""
import os,json,sys,torch
from pathlib import Path
import coherent as c,align_attention as aa,numeric
torch.manual_seed(446)
def dev(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
def zeros(*shape,dtype=torch.bfloat16):return torch.zeros(*shape,dtype=dtype,device='cuda')
def ints(*v):return torch.tensor(v,device='cuda',dtype=torch.int32)
def check(u,v):
 d=u.float()-v.float()
 return dict(ne=(d!=0).sum().item(),max=d.abs().max().item(),rel=(d.norm()/v.float().norm().clamp_min(1e-10)).item())
rep={}
x=dev(16,4096);w=dev(12288,4096)
y=numeric.fixed(x,w)
assert all(torch.equal(y[:i],numeric.fixed(x[:i],w)) for i in range(1,17))
rep['linear']=check(y,x.float()@w.float().T)
assert rep['linear']['rel']<.005
# Strided shards, same logical keys and queries, disjoint page maps. Check
# history/suffix relocation, causal masking and the basis for a one-row AR.
q=dev(16,16,256);k=dev(4096,4,256);v=dev(4096,4,256)
idx=torch.randperm(4096,device='cuda',dtype=torch.int32)
kp,vp=torch.empty_like(k),torch.empty_like(v)
kp[idx.long()]=k;vp[idx.long()]=v
out=torch.empty_like(q)
at=[]
for prefix in [2042,2064,3071]:
 aa.forward(q,k[prefix:prefix+16],v[prefix:prefix+16],out,kp,vp,ints(0,prefix),idx,False)
 for j in range(16):
  t=prefix+j+1
  tmp=torch.empty_like(q[:1])
  aa.forward(q[j:j+1],kp,vp,tmp,kp,vp,ints(0,t),idx,True)
  assert torch.equal(tmp[0],out[j]),(j,check(tmp[0],out[j]))
  sc=torch.einsum('hd,shd->hs',q[j].float(),k[:t].float().repeat_interleave(4,1))/16
  ref=torch.einsum('hs,shd->hd',sc.softmax(1),v[:t].float().repeat_interleave(4,1))
  at.append(check(tmp[0],ref))
assert max(t['rel'] for t in at)<.007
rep['attention']=at
length=80
q,k,v,a,b=dev(length,16,128),dev(length,16,128),dev(length,32,128),dev(length,32),dev(length,32)
s=dev(1,32,128,128).float()
dt=dev(32);al=dev(32).float()
def run(widths,accepted,ar):
 p=0;wp=base=0;state=s.clone()
 args=dict(A_log=al,dt_bias=dt,checkpoint_state=state,d_cache=zeros(1,32,32,128),k_cache=zeros(1,16,32,128),g_cache=zeros(1,32,32,dtype=torch.float32),
           rawv_cache=zeros(1,32,32,128),rawk_cache=zeros(1,16,32,128),beta_cache=zeros(1,32,32,dtype=torch.float32),ssm_state_indices=ints(0),scale=128**-.5,use_qk_l2norm_in_kernel=True)
 seq=[];flush=False;merges=[]
 for n,wid in zip(accepted,widths):
  flush=False if ar else (wp+16>32 or flush)
  if flush:merges.append(p)
  z=slice(p,p+wid);o=torch.empty_like(v[z])
  args.update(q=q[z],k=k[z],v=v[z],a=a[z],b=b[z],out=o,write_pos=ints(wp),cache_base=ints(base),is_flush=ints(int(flush)))
  c.step(ar,args);seq.append(o[:n]);p+=n
  if ar:wp=(wp+1)%32
  else:
   if flush:base=(base+wp)%32;wp=0
   wp+=n;flush=wp+2*wid>32
 return torch.cat(seq),merges
native,_=run([1]*64,[1]*64,True)
for i,(widths,accepted) in enumerate([([4]*32,[2]*32),([16,9,7,3,4,12]*3,[6,8,4,1,2,3]*2+[6,8,2]),([16]*4,[16]*4)]):
 t,merges=run(widths,accepted,False)
 rep['gdn'+str(i)]={**check(t,native[:len(t)]),'merges':merges}
 assert torch.equal(native[:len(t)],t),rep['gdn'+str(i)]
st=s[0].clone();ys=[]
for i in range(64):
 def norm(t):
  u=t.float().repeat_interleave(2,0)
  return u/(u.square().sum(-1,keepdim=True)+1e-6).sqrt()
 ki=norm(k[i]);qi=norm(q[i])*128**-.5
 g=-al.exp()*torch.nn.functional.softplus(a[i].float()+dt.float())
 st=st*g.exp()[:,None,None]
 delta=(v[i].float()-(st*ki[:,None,:]).sum(-1))*b[i].float().sigmoid()[:,None]
 st=st+delta[:,:,None]*ki[:,None,:]
 ys.append((st*qi[:,None,:]).sum(-1))
rep['gdn_ref']=check(native,torch.stack(ys))
assert rep['gdn_ref']['rel']<.005
rep['gpu']=str(torch.cuda.get_device_properties(0).uuid)
print('UNIT_PASS',rep['gpu'],rep['linear'],rep['gdn_ref'])
Path(sys.argv[1]).write_text(json.dumps(rep))
