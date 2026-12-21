import torch
def switch(name):
 if name in ('lean','linear'):return 0,0
 if name.startswith(('lean','linear')) and name[-2:] in ('01','10','11'):return tuple(map(int,name[-2:]))
 return None
def act(m,k,flags):
 if m==15:return k
 # Unchanged decision and host read even if both alternatives lead to m+1.
 stop=torch.where(k==m,k+flags[0 if m==1 else 1],k)
 return torch.where(k<=m+1,stop,-1)
def verify(cap):
 checks=0
 for bits in [(0,0),(0,1),(1,0),(1,1)]:
  for m in range(1,16):
   k=torch.arange(m,16,device='cuda')
   v=torch.empty_like(k)
   g=cap(lambda:v.copy_(act(m,k,bits)))
   g.replay()
   expected=[(m+bits[int(m>1)] if j==m and m<15 else j if j<=m+1 else -1)for j in range(m,16)]
   assert v.tolist()==expected
   checks+=len(expected)
 return dict(exhaustive=checks,cap=15,flags=4,passed=True)
