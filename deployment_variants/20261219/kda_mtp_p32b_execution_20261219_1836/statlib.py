"""Paired resampling with the prompt as the only sampling unit."""
from shared import *
import numpy as np
from collections import Counter,defaultdict
import math,sys
def index(d):return {r['key']:r for r in rows(d/'inputs.csv')}
def group(xs,f):
 r=defaultdict(list)
 for a in xs:r[f(a)].append(a)
 return r
def ci(x):
 return list(map(float,np.quantile(x,[.025,.975])))
def boot(m,keys):
 keys=sorted(keys)
 rng=np.random.default_rng(20261219)
 weights=np.zeros((10000,len(keys)),np.int32)
 for e in ('high','low'):
  ids=[i for i,k in enumerate(keys) if m[k]['entropy']==e]
  if ids:weights[:,ids]=rng.multinomial(len(ids),[1/len(ids)]*len(ids),10000)
 return weights.astype(float)
def vec(m,cases,*cols):
 by=group(cases,lambda x:x['key'])
 keys=sorted(by);w=boot(m,keys)
 x=np.array([[sum(r[c] for r in by[k]) for c in cols] for k in keys],float)
 return x.sum(0),(w@x).T
def add_ci(out,name,vals):
 out[name+'_low'],out[name+'_high']=ci(vals)
def result(a,b):
 return 100*(a/b-1)
def stats(x):
 return [float(np.mean(x)),float(np.median(x)),float(np.percentile(x,95))]
def formatted(x):
 if x is None or x=='':return '—'
 if isinstance(x,(float,np.floating)):return f'{x:.3f}'
 return str(x)
def table(rows,fields):
 columns=list(fields)
 return '\n'.join('|'+'|'.join(c)+'|' for c in [list(fields.values()),['---']*len(columns)]+[[formatted(r[k]) for k in columns] for r in rows])
