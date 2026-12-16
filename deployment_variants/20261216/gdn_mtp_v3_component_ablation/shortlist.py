from policy import *
stepsets=[(1,),(1,2),(1,2,3,4),(1,2,3,4,6)]
risks=[0,.05,.10,.15,.25,.50]
def d4(l):return Rule('D4',risk=l) if l else Rule()
A=list(dict.fromkeys([Rule('S'+str(n)) for n in range(11)]+[Rule(m,f) for f in FEATS for m in ('S3','S4','S10')]))
B=list(dict.fromkeys([Rule(m) for m in ('D1','D2','D3','D4')]+[Rule('D2',f) for f in FEATS]+[Rule(steps=s) for s in stepsets]+[d4(l) for l in risks]))
registry={q.id():q for q in A+B}
def label(q):
 s=q.feat+' '+q.mode
 if q.heads():
  s+=' b'+''.join(map(str,q.steps))
  if q.mode=='D4':s+=' r'+str(q.risk)
 if not q.lock:s+=' stop'
 return s
def params(q):
 ms=q.schedule()
 first=sum((dim(q.feat,m)+1)*15 for m in ms)
 hd=0
 if q.heads():
  hd=sum(36*sum(m+d<q.cap for d in q.steps) for m in ms)*(1+(q.mode=='D4' and q.risk>0))
  if q.mode in ('S11','S12'):hd=sum(2+3*sum(m+d<q.cap for d in q.steps) for m in ms if m<q.cap-1)
 return first+hd
def row(q,b,j):
 o=oof(q,b,j);r=dict(mask=b,clock=j,id=q.id(),label=label(q),family='A' if q in A else 'B',params=params(q))
 for g in GG:
  use=G[o['i']]==g
  r[g]=rate(o['n'][use],o['t'][use]);r[g+'fee']=o['ctrl'][use].mean()*1e6;r[g+'calls']=(o['path'][use]!=0).sum()/use.sum()
 return r
def select(rows,b,family,group='all',j=-1):
 # Common V3 denominator cancels in GM ranking. Constant archived rates only for secondary scaling on full development.
 rs=[r for r in rows if int(r['mask'])==b and r['family']==family and int(r['clock'])==j]
 groups=GG if group=='all' else [group]
 # Training-side scale for weaker band comparison, no held-out rows.
 denom={g:price(g,b,j)['rho'] for g in groups}
 if b==15 and j==-1:denom={g:next(float(t['tok_s']) for t in csvin(w/'01_reproduction.csv') if t['method']=='V3' and t['group']==g) for g in groups}
 for func in [lambda r:np.prod([float(r[g]) for g in groups])**(1/len(groups)),lambda r:min(float(r[g])/denom[g] for g in groups)]:
  top=max(map(func,rs));rs=[r for r in rs if func(r)>=top*.997]
 winner=min(rs,key=lambda r:(int(r['params']),sum(float(r[g+'fee']) for g in groups),sum(float(r[g+'calls']) for g in groups),r['label']))
 return registry[winner['id']]
if __name__=='__main__':
 rows=[]
 for j in [-1,0,1,2]:
  for b in [15,14,13,11,7]:
   for q in A+B:rows.append(row(q,b,j))
   csvout(u/'ranking.csv',rows)
   print(j,b,*(label(select(rows,b,fam,j=j)) for fam in ['A','B']),flush=True)
  csvout(w/f'ranking_clock{j}.csv',[r for r in rows if r['clock']==j])
