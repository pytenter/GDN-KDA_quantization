"""Label each round before it starts, using only previously emitted text. Descriptive only."""
from initial import *
from collections import Counter,defaultdict
import gzip
tab=defaultdict(Counter);qa=[]
for g in ['speed8','speed32']:
 with gzip.open(Path(os.environ['A'])/'receipts'/(g+'_natural.csv.gz'),'rt')as f:
  v={(r['key'],r['arm'],int(r['rep'])):r for r in csv.DictReader(f)}
 for key in sorted(k for k,t in fold.items()if t['group']==g):
  for arm in ['lean11','svip-plus']:
   for rep in (0,1):
    a,u=rec(g,key,arm,fold[key]['device']^rep)
    x=v[key,arm,rep]
    assert int(x['device'])==fold[key]['device']^rep and int(x['N'])==sum(r['after']-r['before'] for r in u) and abs(sum(r['wall_ns']for r in u)/1e9-float(x['clock']))<1e-8 and x['out_sha']==digest(a) and abs(float(x['dup4'])-dup(a))<1e-10
    seen=set();repeated=set()
    for right in range(128,len(a)+1):
     word=tuple(a[right-128:right])
     if word in seen:repeated.add(right)
     seen.add(word)
    subt=defaultdict(Counter)
    for row in u:
     i=row['before']
     n=row['after']-i
     z=Counter(N=n,R=1,K=row['k'],L=min(row['accepted'],n),ns=row['wall_ns'])
     flag=int(i in repeated)
     assert 1<=n<=row['k']+1
     tab[g,arm,flag].update(z)
     subt[flag].update(z)
    assert sum(r['N']for r in subt.values())==len(a)-1
    for flag,r in subt.items():
     qa.append(dict(group=g,key=key,arm=arm,rep=rep,repeat128=flag,**r))
save('repeat_by_prompt',qa)
rows=[]
for (g,m,flag),z in sorted(tab.items()):
 total=sum(tab[g,m,f]['N'] for f in (0,1))
 r=dict(group=g,arm=m,repeat128=flag,**z,share_pct=100*z['N']/total,per_round=z['N']/z['R'],mean_k=z['K']/z['R'],accept_pct=100*z['L']/z['K'],scheduler_tps=z['N']*1e9/z['ns'])
 rows.append(r);print(g,m,flag,*(round(r[k],3) for k in ('share_pct','per_round','mean_k','accept_pct','scheduler_tps')))
save('repeat_by_arm',rows)
