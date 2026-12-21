import importlib.util,json,torch,os,sys
from pathlib import Path
def load(f,n):
 spec=importlib.util.spec_from_file_location(n,f)
 mod=importlib.util.module_from_spec(spec);sys.modules[n]=mod;spec.loader.exec_module(mod)
 return mod
old=load('history/align_attention_orig.py','old_mod')
new=load('src/align_attention.py','new_mod')
torch.manual_seed(446)
torch.set_float32_matmul_precision('highest')
def empty(n,h):return torch.randn(n,h,256,dtype=torch.bfloat16,device='cuda')
res=[]
for n in [256,269,272,274,289,8656,35000]:
 k0,v0=empty(n,4),empty(n,4);pages=torch.randperm(n,device='cuda',dtype=torch.int32);ptr=torch.tensor([0,n],device='cuda',dtype=torch.int32)
 k,v,q=empty(16,4),empty(16,4),empty(16,16)
 for w in (2,4,6,16):
  def f(what):
   t=torch.empty_like(q[:w])
   what.forward(q[:w],k[:w],v[:w],t,k0,v0,ptr,pages,False)
   return t
  a=f(old);b=f(new)
  mask=torch.isfinite(a);invalid=(~mask).any(dim=(1,2)).nonzero().flatten().tolist()
  assert torch.isfinite(b).all() and torch.equal(a[mask],b[mask])
  exp=[r for r in range(w)if any(j<n+w and j>n+r for j in range(0,1024,32))]
  assert invalid==exp,(invalid,exp,n,w)
  K=torch.cat([k0[pages.long()],k[:w]]).transpose(0,1).float()
  V=torch.cat([v0[pages.long()],v[:w]]).transpose(0,1).float()
  qq=q[:w].transpose(0,1).reshape(4,4,w,256).float()
  scr=(qq@K[:,None].transpose(-2,-1))/16.
  m=(torch.arange(n+w,device='cuda')[None,:] > torch.arange(n,n+w,device='cuda')[:,None])
  ref=(scr.masked_fill(m,-torch.inf).softmax(-1)@V[:,None]).reshape(16,w,256).transpose(0,1)
  err=b.float()-ref
  res.append(dict(prefix=n,width=w,old_nonfinite_rows=invalid,new_nonfinite=0,finite_unchanged=True,max_abs=float(err.abs().max()),rel_l2=float(err.norm()/ref.norm())))
print(len(res),[x for x in res if x['old_nonfinite_rows']],max(x['rel_l2']for x in res),flush=True)
assert any(x['old_nonfinite_rows'] for x in res)
Path('shard_check.json').write_text(json.dumps(res))
