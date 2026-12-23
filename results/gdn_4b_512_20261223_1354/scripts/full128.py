"""Separate historical P1 view. Count each prompt once for selection, with both logical devices together."""
from windows import *
import json,statistics as st
d=root/'data/9B'
F=json.loads((d/'full128_folds.json').read_text())
assert len(F)==128
Q={(x['key'],x['device'],x['method']):x for x in read(d/'full128.csv')}
assert len(Q)==128*22*2 and {k for k,_,_ in Q}==set(F)
rows=[];pick={}
def rate(x,n='decode_tokens',s='decode_seconds'):
 return sum(int(z[n])for z in x)/sum(float(z[s])for z in x)
for k,dev,m in Q:
 u=Q[k,dev,m];a=Q[k,dev,'ar']
 assert all(u[f]==a[f]for f in ('output_tokens','output_sha256','stop','input_sha256')) and F[k]['input_sha256']==u['input_sha256']
for e in ('low','high'):
 for g in ('speed8','speed32'):
  sub=[k for k,x in F.items()if x['group']==g and x['entropy']==e]
  assert len(sub)==32
  for f in range(4):
   train=[k for k in sub if F[k]['fold']!=f]
   hold=[k for k in sub if k not in train]
   assert len(hold)==8
   best=max(range(1,16),key=lambda n:rate([Q[k,d,'fixed'+str(n)]for k in train for d in '01']))
   for k in hold:pick[k]='fixed'+str(best)
   rows.append(dict(entropy=e,band=g,fold=f,k=best,train=24,test=8))
save(root/'tables/9B/full128_selection.csv',rows)
out=[]
names={'A1':'ar','M1':'linear11','Utility-V3':'v3','SVIP':'svip-tuned','DV':'dv','SpecDec++':'specpp','S-fast':None,'CV15':None,**{'Fixed-'+str(i):'fixed'+str(i)for i in range(1,16)}}
for scope in ('8K','32K','all'):
 units=[(dev,g) for dev in '01' for g in ('speed8','speed32')if scope=='all' or g[5:]+'K'==scope]
 for label,m in names.items():
  def method(k):
   if label=='S-fast':return 'svip-h16'if F[k]['group']=='speed8'else 'svip-h24'
   return m or pick[k]
  sets=[[Q[k,dev,method(k)]for k in F if F[k]['group']==g]for dev,g in units]
  records=sum(sets,[])
  ref=[[Q[k,dev,'linear11']for k in F if F[k]['group']==g]for dev,g in units]
  def relative(*args):return math.expm1(st.mean(math.log(rate(x,*args)/rate(y,*args))for x,y in zip(ref,sets)))*100
  out.append(dict(method=label,scope=scope,n_questions=len(records)//2,n_records=len(records),decode=rate(records),e2e=rate(records,'output_tokens','seconds'),M1_decode_pct=relative(),M1_e2e_pct=relative('output_tokens','seconds')))
save(root/'tables/9B/full128.csv',out)
print('Historical only, 128 prompts, both GPUs, rows:',len(Q))
