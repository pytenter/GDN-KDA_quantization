"""Online window-only variants. No model outputs other than completed feedback."""
from collections import deque
from math import log,sqrt,isfinite
METHODS=('owo','ucbspec','ucbref')
PROTOCOL={'owo':{'history':8,'cap':0.98,'initial':[2,5],'cost':'rolling affine total cost vs k-1, positive slope retained on rank loss'},
 'ucbspec':{'action_range':[1,15],'reward':'(accepted+1)/s','confidence':0.05,'radius_scale_tps':15.0,'initial':'ascending once'},
 'ucbref':{'action_range':[1,4],'reward':'(accepted+1)/s','only':'qualification','initial':'1234123','exploration':'common term per released implementation'}}
class Policy:
 def __init__(self,method):
  assert method in METHODS
  self.method=method
  self.t=0
  self.done=deque(maxlen=8)
  self.n=[0]*16
  self.s=[0.0]*16
  self.ratio=None
  self.last=None
 def observe(self,k,a,ns):
  assert self.last==k and type(a)==int and 0<=a<=k and type(ns)==int and ns>0
  self.last=None
  self.t+=1
  self.done.append((k,a,ns))
  self.n[k]+=1
  self.s[k]+=(a+1)*1e9/ns
 def window(self):
  if self.t<2:return [2,5][self.t]
  N=len(self.done)
  S=sum(a for k,a,t in self.done)
  F=sum(a<k for k,a,t in self.done)
  beta=min(.98,S/(S+F))
  # End-to-end price includes validation and carry/extend. k=1 uses
  # an already available MTP seed. Fit b+c*(k-1), from this request only.
  sx=sum(k-1 for k,a,t in self.done)
  sy=sum(t for k,a,t in self.done)
  ss=N*sum((k-1)**2 for k,a,t in self.done)-sx*sx
  if ss:
   c=(N*sum((k-1)*t for k,a,t in self.done)-sx*sy)/ss
   b=(sy-c*sx)/N
   if b>0 and c>0:self.ratio=c/b
  # A noisy decreasing first pair cannot identify a positive slope.
  # Keep collecting different widths instead of extrapolating negative cost.
  if self.ratio is None:return (2,5)[self.t%2]
  r=self.ratio
  return max(range(1,16),key=lambda k:(1-beta**(k+1))/(1+(k-1)*r))
 def pick(self):
  assert self.last is None
  t=self.t
  if self.method=='owo':
   k=self.window()
  elif self.method=='ucbref':
   if t<7:k=1+t%4
   else:
    # The public length code uses a shared bonus with total visits.
    bonus=sqrt(6*log(t+1)/t)
    k=max(range(1,5),key=lambda j:self.s[j]/self.n[j]+bonus)
  elif t<15:k=t+1
  else:
   # Algorithm 4 exploration with section 6.2 throughput. Here 15 is a
   # fixed exploration scale in tok/s, not a bound on throughput.
   def score(j):
    n=self.n[j]
    radius=7.5*sqrt((1+n)/(n*n)*(1+2*log(15*t*t*sqrt(1+n)/.05)))
    return self.s[j]/n+radius
   k=max(range(1,16),key=score)
  self.last=k
  return k
