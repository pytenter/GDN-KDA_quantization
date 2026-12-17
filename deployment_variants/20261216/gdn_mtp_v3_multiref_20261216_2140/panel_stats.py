"""Validate raw native fork receipts; summarize without counting a prefix as an iid source."""
from common import *
fields='n t k accepted waste checks reads bursts graph width peak'.split()
nt=lambda rows:np.array([[r[x] for x in fields]for r in rows],float)
def card(p):
 return read(p/'memory.json')['peak_mib'] if (p/'memory.json').exists() else None
def inputs(panel):return {p['key']:p for p in read(X/panel/'new-test.json')['prompts']}
def folders(phase):return sorted((X/'out').glob(phase+'-*-*'))
def load(phase):
 high=phase=='highref'; meth=hi if high else arms;rr=2 if high else 3;panel='high' if high else 'old'
 plans=[8,64,256,1024] if high else [8,32,64,128,256,512,1024,2048]
 if phase=='cost':plans=[32,256]
 ps=inputs(panel);ids=read(X/panel/'input-tokens.json')
 res=[];survey=[];equals=[];seen=set()
 off={(x['key'],x['m']):x for x in natural(X/'out','hi' if high else 'off',ps) if not x['rep']}
 for p in folders(phase):
  if not (p/'complete.json').exists():raise ValueError('incomplete '+str(p))
  pk=card(p);dev=int(p.name.split('-')[1])
  for f in sorted((p/'requests').glob('*.json')):
   a=read(f);k=a['key'];src=a['method'];g=a['group'];tok=a['ids'];pre=ids[k]['input_ids']
   assert (k,src) not in seen;seen.add((k,src));assert tok==off[k,src]['ids'] and digest(tok)==a['output_sha256']
   assert digest(pre)==ps[k]['input_sha256']==a['input_sha256'] and src in refs
   raw=(p/'rounds'/f.name).read_bytes();assert sha(raw)==a['rounds_sha256'];rounds=json.loads(raw);last=set()
   for j in plans:
    z=next((r for r in rounds if r['before']>=j),None)
    why=a['finish']['type'] if z is None else ('shared_start' if z['before']in last else 'ok')
    b=z['before'] if z else None
    head=dict(key=k,group=g,source=src,plan=j,device=dev)
    survey.append(dict(**head,generated=b,offset=b-j if b else None,why=why,end=len(tok),same_free=True))
    if why!='ok':continue
    last.add(b);u=read(p/'cross'/f'{g}-{k}-{src}-{b}.json')
    assert u['finished'] and j in u['plan'] and u['position']==len(pre)+b-1 and u['prefix']==digest(pre+tok[:b]) and u['device']==dev
    if phase=='cost':continue
    assert len(u['rows'])==rr*len(meth)
    for (rep,),rows in groupby(u['rows'],'repeat').items():
     assert set(r['method']for r in rows)==set(meth) and len(rows)==len(meth) and 0<=rep<rr
     for r in rows:
      m=r['method'];cand=r['cand'];out=r['output'];depth=r['k'];w=depth+1
      assert r['graph'] and w==r['verify_width']==len(cand) and tok[b-1]==cand[0] and r['wall_ns']>0
      assert len(out)==r['n'] and 1<=len(out)<=w and cand[1:len(out)]==out[:-1]
      clip=next((i+1 for i,c in enumerate(out)if c in (248044,248046)),len(out))
      n=min(4096-b,clip,len(out));accepted=min(n,len(out)-1)
      if m==src:
       assert tok[b:b+n]==out[:n] and n==z['after']-b,(p,k,src,b)
      if m in fixed:assert depth==int(m[5:]) and not r['actions']
      res.append(dict(**head,generated=b,prefix=u['prefix'],state=u['state'],m=m,rep=rep,n=n,t=r['wall_ns']*1e-9,k=depth,accepted=accepted,waste=depth-accepted,checks=len(r['decisions']),reads=r['reads'],bursts=sum(int(c>0) for c in r['bursts']),graph=int(r['graph']),width=w,peak=pk,position=u['position'],order=r['order'],clip=n!=len(out),raw_n=len(out),cand=cand,out=out[:n],cand_sha=digest(cand),out_sha=digest(out[:n]),flush=int(u['ring0'][2])))
   actual=list((p/'cross').glob(f'{g}-{k}-{src}-*.json'))
   assert len(actual)==len(last),(p,k,src,len(actual),len(last))
 prefix={'main':'P1','highref':'P3','swap':'swap','cost':'P2_cost'}[phase]
 save(prefix+'_coverage',survey)
 if phase=='cost':return
 assert len(seen)=={'main':96,'swap':12,'highref':192}[phase]
 for _,rows in groupby(res,'key','plan').items():
  ss=set(i['source']for i in rows)
  for r in rows:r['common']=len(ss)==3
  if len(ss)==3:
   by={x['source']:x['prefix']for x in rows}
   equals.append(dict(key=rows[0]['key'],group=rows[0]['group'],plan=rows[0]['plan'],unique=len(set(by.values())),ac=by['lean']==by['v3'],asvip=by['lean']==by['svip-tuned'],csvip=by['v3']==by['svip-tuned']))
 save(prefix+'_same',equals);save(prefix+'_raw',({k:v for k,v in r.items()if k not in ('cand','out')} for r in res))
 return res
def compare(a,b):
 st=pairs(a[:,:2],b[:,:2]);w=weights(len(a));n=a[:,0]-b[:,0];dt=1000*(a[:,1]-b[:,1])
 for j,x in [('n',n),('ms',dt)]:
  st[j+'_diff']=x.mean();st[j+'_lo'],st[j+'_hi']=interval(w@x/len(x))
 return st
def summary(rows,prefix):
 report=[];by=[];diag=[];units=[];changes=[];power=[]
 for (g,),raw in groupby(rows,'group').items():
  s=[x for x in raw if x['common']];keys=sorted(set(x['key']for x in s));modes=sorted(set(x['m']for x in s))
  table=groupby(s,'source','m','key')
  agg={(src,m):np.stack([nt(table[src,m,k]).mean(axis=0) for k in keys]) for src in refs for m in modes}
  for m in modes:agg['all',m]=np.mean([agg[ss,m]for ss in refs],axis=0)
  comparisons=[('lean',m) for m in modes if m!='lean']+[('stats','double')]
  for src in refs+['all']:
   pp=[r for r in raw if src in ('all',r['source'])]
   for m in modes:
    h=dict(group=g,source=src,m=m)
    a=agg[src,m];tot=a.sum(0);allraw=nt([r for r in pp if r['m']==m]);n_all,t_all=allraw.sum(0)[:2];ii=[x for x in pp if x['m']==m]
    rec=dict(**h,prompts=len(keys),eligible=len(set((r['source'],r['key'],r['plan'])for r in ii if r['common'])),available=len(set((r['source'],r['key'],r['plan'])for r in ii)),weighted_n=tot[0],weighted_seconds=tot[1],tps=tot[0]/tot[1],raw_n=n_all,raw_s=t_all,raw_tps=n_all/t_all,ms=a[:,1].mean()*1000,max_mib=max(x['peak']for x in ii))
    report.append(dict(rec,**dict(zip(fields,a.mean(0)))))
    for k,v in zip(keys,a):units.append(dict(**h,key=k,**dict(zip(fields,v))))
   for ma,mb in comparisons:
    a,b=agg[src,ma],agg[src,mb]
    ta=sorted((t for t in pp if t['common'] and t['m']==ma),key=lambda x:(x['source'],x['key'],x['plan'],x['rep']))
    tb=sorted((t for t in pp if t['common'] and t['m']==mb),key=lambda x:(x['source'],x['key'],x['plan'],x['rep']))
    eq=sum(u['out']==v['out'] for u,v in zip(ta,tb));com=sum(u['out'][:n]==v['out'][:n]for u,v in zip(ta,tb)for n in [min(u['n'],v['n'])])
    by.append(dict(group=g,source=src,a=ma,b=mb,matched=len(ta),equal_output=eq,common_output=com,**compare(a,b)))
    if src=='all' and ma=='lean' and mb in ('double','v3','svip-tuned'):power.append(plan_power(g,'fork',mb,a,b))
  W=weights(len(keys))
  for ma,mb in [('lean','v3'),('lean','svip-tuned')]:
   def rate(source,m):
    v=agg[source,m];return np.r_[v[:,0].sum()/v[:,1].sum(),(W@v[:,0])/(W@v[:,1])]
   aa,ab,ba,bb=rate(ma,ma),rate(ma,mb),rate(mb,ma),rate(mb,mb)
   control=(aa-ab+ba-bb)/2;trajectory=(aa-ba+ab-bb)/2
   np.testing.assert_allclose(control+trajectory,aa-bb,rtol=1e-9,atol=1e-10)
   for label,v in [('controller',control),('trajectory',trajectory),('diagonal',aa-bb)]:
    lo,up=interval(v[1:]);diag.append(dict(group=g,a=ma,b=mb,part=label,tps=v[0],lo=lo,hi=up))
   for x,y in itertools.combinations(refs,2):
    v=rate(x,ma)-rate(x,mb)-rate(y,ma)+rate(y,mb)
    lo,up=interval(v[1:]);changes.append(dict(group=g,a=ma,b=mb,s1=x,s2=y,diff=v[0],lo=lo,hi=up))
 for suffix,table in [('matrix',report),('pairs_fork',by),('units',units),('diagonal',diag),('source_change',changes),('power',power)]:save(prefix+'_'+suffix,table)
 return report
def plan_power(g,mode,mb,a,b):
 # Delta method for log ratio of ratios of cluster means. No iid assumption across starts.
 u=lambda v:v[:,0]/v[:,0].mean()-v[:,1]/v[:,1].mean()
 z=u(a)-u(b);K=len(z);sd=z.std(ddof=1);W=weights(K)
 sig=np.sqrt(np.clip((W@(z*z)-(W@z)**2/K)/(K-1),0,None));factor=2.48647486
 available=395 if g=='speed8' else 413
 r=dict(group=g,mode=mode,b=mb,n=K,sigma=sd,available=available,mde_pct=100*math.expm1(factor*sd/math.sqrt(available)))
 for level in ([2,3,5] if mb=='svip-tuned' else [-1]):
  scale=factor/math.log1p(level/100)
  ns=np.ceil((sig*scale)**2)
  r[f'n_{level}']=max(2,math.ceil((sd*scale)**2))
  r[f'lo_{level}'],r[f'hi_{level}']=interval(ns)
 return r
if __name__=='__main__':
 for ph in sys.argv[1:]:
  r=load(ph); print(ph,len(r or []))
  if r:summary(r,{'main':'P1','highref':'P3','swap':'swap'}[ph])
