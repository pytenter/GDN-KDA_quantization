"""Unit checks of translated budget, ratio aggregation and old cost surfaces, no generated timings."""
import os,sys
from pathlib import Path
import json,numpy as np
src=Path(__file__).resolve().parent
root=src.parents[2];w=root/'run'/src.name;r=root/'results'/src.name
sandbox=w/'checks/test';sandbox.mkdir(exist_ok=True,parents=True)
for f in ['methods.json','folds.json']:(sandbox/f).write_bytes((r/f).read_bytes())
sys.argv=[sys.argv[0],str(sandbox)]
from summarize import translated,match,weights,fx,meta
for n in range(1,9):
 for end in (1,7,15):
  k=np.array([end]*n)
  for budget in (n,15*n,6*n+1):
   u=translated(k,budget);assert abs(u.sum()-budget)<1e-6 and np.all((1<=u)&(u<=15))
assert len(meta['methods'])==35 and len(set(meta['natural']))==12
d=root/'results/gdn_mtp_v3_multiref_20261216_2140'
import csv
v=list(csv.DictReader((d/'P3_receipts.csv').open()))
for row in csv.DictReader((d/'P3_pairs.csv').open()):
 def data(m):
  u={}
  for t in v:
   if t['m']==m and t['group']==row['group']:
    u.setdefault(t['key'],np.zeros(2));u[t['key']]+=np.array([float(t['n']),float(t['t'])])
  return u
 s=match(data('lean'),data(row['b']))
 for k in ['ratio','lo','hi']:assert abs(float(row[k])-(s[k] if k=='ratio' else s[k]/100+1))<1e-9
print('PASS historical all P3 paired effects and CIs, budget bounds and fractional sums')
