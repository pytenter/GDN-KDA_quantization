"""Offline fixtures verify controller boundaries and isolate the hidden-state path."""
from paper import Head,dv_step,update
import math,torch
def sample(prob,h):
 a=1
 for m in range(2,15):
  a*=prob[m-2]
  if 1-a>h:return m
 return 15
assert sample([.5,.49]+[.5]*11,.5)==3
assert sample([.99]*14,.7)==15
assert sample([.1]*14,.3)==2
for alpha in [.7,.8,.85,.9]:
 a=(.6,None)
 assert abs(update(a,0,3,alpha)[0]-.601)<1e-14
 assert abs(update(a,15,15,alpha)[0]-.599)<1e-14
 for i in range(1,16):
  for j in range(i+1):
   t=update(a,j,i,alpha)
   assert t[1]==j/i
   u=update(t,0,1,alpha);assert u[1]==t[1]*.5
   assert update(a,j,i,alpha)==t
print('feedback and accumulation boundary fixtures passed')
