"""Independent state replay. No imports from the online decision function."""
import math
from collections import deque
class Replay:
 def __init__(self,arm):
  self.arm=arm
  self.buf=deque(maxlen=8)
  self.c=[];self.logs=[[]for _ in range(16)]
  self.total=[0.0]*16
  self.r=None
  self.prev=None
 def check(self,k,a,obs):
  if self.prev is None:assert obs is None
  else:
   assert isinstance(obs,list) and len(obs)==3 and tuple(obs[:2])==self.prev
   x,h,t=obs
   assert type(t)==int and t>0 and 0<=h<=x
   self.buf.append((x,h,t))
   self.logs[x].append(t)
   self.total[x]+=(h+1)*1e9/t
  i=len(self.c)
  z=self.expected(i)
  assert z==k,(self.arm,i,z,k)
  self.c.append(k)
  self.prev=k,a
 def expected(self,i):
  if self.arm=='owo':
   if i<2:return (2,5)[i]
   n=len(self.buf);S=sum(y for _,y,_ in self.buf)
   beta=min(.98,S/(S+sum(x!=y for x,y,_ in self.buf)))
   xsum=sum(x-1 for x,y,t in self.buf)
   ysum=sum(t for x,y,t in self.buf)
   v=sum((x-1)*(n*(x-1)-xsum) for x,y,t in self.buf)
   if v:
    slope=sum((x-1)*(n*t-ysum) for x,y,t in self.buf)/v
    base=(ysum-slope*xsum)/n
    if base>0 and slope>0:self.r=slope/base
   if self.r is None:return (2,5)[i%2]
   return max(range(1,16),key=lambda z:(1-beta**(z+1))/(1+(z-1)*self.r))
  if self.arm=='ucbref':
   if i<7:return [1,2,3,4,1,2,3][i]
   return max(range(1,5),key=lambda z:self.total[z]/len(self.logs[z])+math.sqrt(6*math.log(i+1)/i))
  assert self.arm=='ucbspec'
  if i<15:return i+1
  vals=[]
  for j in range(1,16):
   n=len(self.logs[j])
   r=math.sqrt((1+n)/n**2*(1+2*math.log(15*i*i*math.sqrt(n+1)/.05)))
   vals.append(self.total[j]/n+15*r/2)
  return 1+vals.index(max(vals))
