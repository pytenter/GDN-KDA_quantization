"""Only metadata before commitments; this program never reads L or the model scores."""
import os,json,hashlib,numpy as np,collections
from pathlib import Path
I=Path(os.environ['U'])/'input'
f=next(Path('run').glob('gdn_mtp_cost_aware_extended_*/results/scan-32'))
plan=json.loads((f/'plan.json').read_text())
def put(n,x):
 with (I/n).open('x') as h:json.dump(x,h,ensure_ascii=False,indent=1)
def H(s):return hashlib.sha256(('446:'+s).encode()).hexdigest()
with np.load(I/'prior/data/strict.npz') as raw:cv=dict(zip(raw['key'],raw['fold'].tolist()))
cases=[];ex=[];test=[]
for g in ('speed8','speed32'):
 def eligible(p):return [x for x in p['samples'] if x['distance_to_archived_stop']>=16]
 choices=sorted([q for q in plan if q['group']==g],key=lambda p:(-len(eligible(p)),H(p['key'])))
 kept=choices[:16]; assert set(cv[p['key']] for p in kept)==set(range(4))
 warm={next(p['key'] for p in kept if cv[p['key']]==j) for j in range(4)}
 for q in choices:
  ok=eligible(q);n=min(32,len(ok)) if q in kept else 0
  keep=[ok[int((j+.5)*len(ok)/n)] for j in range(n)]
  for x in q['samples']:
   if x not in keep:ex.append([g,q['key'],x['position'],x['prefix_sha256'],'end' if x not in ok else 'question_cap' if q not in kept else 'position_cap'])
  if not n:continue
  a=dict(q,samples=keep,fold=cv[q['key']]);cases.append(a)
  if q['key'] in warm:test.append(dict(a,samples=[keep[j] for j in (0,n//2,n-1)]))
 print(g,collections.Counter(cv[p['key']] for p in kept),[len(eligible(p)) for p in kept],sum(len(p['samples']) for p in cases if p['group']==g))
for file,x in [('cases.json',cases),('qualification.json',test),('excluded-plan.json',ex)]:put(file,x)
