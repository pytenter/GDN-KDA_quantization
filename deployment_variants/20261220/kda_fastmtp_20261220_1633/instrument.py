"""Use the deployed 256K service's RoPE table in both training arms (only if non-default)."""
import torch,os
from pathlib import Path
from ling_head import NextN
def install(path):
 t=torch.load(path,map_location='cpu',weights_only=True)
 assert t['cache'].shape==(4096,64)
 assert abs(t['scaling']-192**(-.5)) < 1e-7, t['scaling']
 def rotary(self,x,pos):
  if not hasattr(self,'_service_table'):
   self._service_table=t['cache'].to(device=x.device)
  c,s=self._service_table[pos].float().unsqueeze(1).chunk(2,-1)
  a,b=x.float()[...,::2],x.float()[...,1::2]
  return torch.cat([a*c-b*s,b*c+a*s],-1).to(x.dtype)
 NextN.rotary=rotary

 def norm(self,x,n):
  z=x.float()
  w=self.get(n+'.weight').to(x.dtype).float()
  return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.c.eps)*w).to(x.dtype)
 NextN.norm=norm
