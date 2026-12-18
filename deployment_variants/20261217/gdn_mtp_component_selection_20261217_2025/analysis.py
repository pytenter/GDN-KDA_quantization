"""From anonymised, immutable observations to development-only paired estimates."""
from pathlib import Path
import numpy as np,sys,csv,collections,hashlib,math,json,gzip,statistics,itertools
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
def read(f):return json.loads((root/f).read_bytes())
def save(f,v):(out/f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
def load(g,s):
 with gzip.open(root/'receipts'/(g+'_'+s+'.csv.gz'),'rt')as f:return list(csv.DictReader(f))
def group(rows,*keys):
 d=collections.defaultdict(list)
 for v in rows:d[tuple(v[k]for k in keys)].append(v)
 return d
def export(name,rows):
 assert rows,name
 with (out/(name+'.csv')).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def num(v,k):return float(v[k])
def avg(rows,k):return statistics.mean(num(v,k)for v in rows)
def tot(rows,k):return sum(num(v,k)for v in rows)
def div(n,t):return n/t if t else None
def tps(a):return a[...,0]/a[...,1]
def pct(a,b):return (a/b-1)*100
def interval(x):return np.quantile(x,[.025,.975]).tolist()
def paired(a,b,ia,ib):
 x=tps(a.sum(0));y=tps(b.sum(0));med=tps(a)/tps(b)
 lo,hi=interval(pct(ia,ib))
 return dict(estimate_pct=pct(x,y),lo=lo,hi=hi,ratio=x/y,median_pct=np.median(med-1)*100,wins=int((med>1).sum()),ties=int((med==1).sum()),prompts=len(a))
def vec(x):return np.array([num(x,k)for k in ('N','T')])
def rates(x):return {m:tps(v.sum(0))for m,v in x.items()}
def boot(x,b):
 draws=np.random.default_rng(446).integers(0,b,size=(10000,b));counts=np.zeros((len(draws),b))
 np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
 return {m:tps(counts@v)for m,v in x.items()}
tables=collections.defaultdict(list)
def add(name,**values):tables[name].append(values)
meta=read('methods.json');folds=read('folds.json');ins=meta['internal'];arms=ins+['svip-tuned','fast','dv','specpp','svip-plus','fixed3']
assert len(arms)==19 and len(set(arms))==19
groups=['speed8','speed32'];S='svip-plus'
data={};bootstr={};ids={};quality={};mflags={};reads={};caps={};rank={}
actions=[(z+a,z+b)for z in ['linear','lean']for a,b in [('10',''),('01',''),('11','10'),('11','01')]]
actions+=[('lean'+ab,'linear'+ab)for ab in ['','10','01','11']]
controls=[('lean','noadd'),('linear','linno'),('c4no','risk'),('c4','c4no'),('lean','c4'),('linear','c4')]
comparisons=list(dict.fromkeys(actions+controls+[(m,o)for m in ins for o in [S,'fast','svip-tuned','dv','specpp','fixed3','ar','lean']if m!=o]))
def prepared(g):
 keys=ids[g]=sorted(k for k,r in folds.items()if r['group']==g);assert len(keys)==32
 nat=load(g,'natural');gs=group(nat,'key','arm')
 assert len(nat)==1280 and len(gs)==640
 for k in keys:
  for a in arms+['ar']:
   rows=gs[k,a];assert len(rows)==2 and {int(r['device'])for r in rows}=={0,1}
   for x in rows:
    assert int(x['rep'])^int(x['device'])==folds[k]['device']
    assert x['input']==folds[k]['input_sha256'] and float(x['T'])>0
    assert int(x['N'])==int(x['length'])-int(x['first_packet']) and int(x['length'])<=4096
 data[g,'natural']={a:np.stack([sum(vec(z)for z in gs[k,a])for k in keys])for a in arms+['ar']}
 reads[g]={a:np.array([[tot(gs[k,a],'reads'),tot(gs[k,a],'N')]for k in keys])for a in ins}
 quality[g]=gs;caps[g]={a:np.array([tot(gs[k,a],'cap')for k in keys])for a in arms+['ar']}
 swap=load(g,'swap')
 for (m,),r in group(nat,'arm').items():
  s=tot(r,'N')/tot(r,'T');v=[x for x in swap if x['arm']==m]
  add('T5_natural',group=g,arm=m,requests=len(r),prompts=len(keys),N=int(tot(r,'N')),T=tot(r,'T'),tps=s,mean_s=avg(r,'seconds'),ttft=avg(r,'ttft'),length=avg(r,'length'),EOS=64-int(tot(r,'cap')),cap=int(tot(r,'cap')),N_per_round=div(tot(r,'N'),tot(r,'rounds')),mean_k=div(tot(r,'K'),tot(r,'rounds')),reads_per_1k=1000*tot(r,'reads')/tot(r,'N'),dup4_pct=avg(r,'dup4')*100,local_pct=avg(r,'local')*100,swap_equal=int(tot(v,'hash_equal')),different_AR=sum(int(x['first_vs_ar'])>0 for x in r),non_emitting=int(tot(r,'non_emit')))
 for (m,d),r in group(nat,'arm','device').items():
  add('T6_devices',group=g,arm=m,device=d,tps=tot(r,'N')/tot(r,'T'),length=avg(r,'length'),requests=len(r))
 for (a,s,p),r in group(load(g,'segments'),'arm','anchor','lo').items():
  add('T6_segments',group=g,arm=a,anchor=s,position=p,prompts=len({x['key']for x in r}),requests=len(r),rounds=tot(r,'rounds'),N_per_round=tot(r,'N')/tot(r,'rounds'),checks_per_round=tot(r,'checks')/tot(r,'rounds'),round_clock_tps=tot(r,'N')/tot(r,'clock'))
 for (arm,edge),r in group(load(g,'milestones'),'arm','end').items():
  add('T6_stream_segments',group=g,arm=arm,through=edge,prompts=len({x['key']for x in r}),requests=len(r),N=tot(r,'N'),T=tot(r,'T'),tps=tot(r,'N')/tot(r,'T'))
 px=load(g,'prefix');runs=group(px,'key','plan','source','rep')
 assert all(len(v)==19 and len({(r['prefix'],r['state'],r['seed'],r['pages'],r['snapshot'])for r in v})==1 for v in runs.values())
 cols={(k,int(p),s,int(i)):{v['arm']:v for v in z}for (k,p,s,i),z in runs.items()}
 assert all(set(z)==set(arms)for z in cols.values())
 main={(k,p)for k,p,s,i in cols if p<=1024 and all((k,p,a,b)in cols for a in ('v3','lean','svip-tuned')for b in (0,1))}
 selected={j:v for j,v in cols.items()if j[:2] in main}
 assert len(selected)==6*len(main) and set(j[0] for j in selected)==set(keys)
 def arr(v,m):
  x=v[m];return [num(x,t) for t in ('N','T','k','L','checks','reads')]
 for scope,part in [('main',selected),('all',cols)]+[(src,{j:v for j,v in selected.items() if j[2]==src})for src in ['lean','v3','svip-tuned']]:
  idx=collections.defaultdict(list)
  for j,v in part.items():idx[j[0]].append(v)
  vals={}
  for m in arms:
   z=np.stack([np.mean([arr(v,m)for v in idx[k]],axis=0)for k in keys]);vals[m]=z[:,:2]
   n,t,k,l,c,r=z.mean(0)
   add('T4_prefix',group=g,scope=scope,arm=m,prompts=len(z),starts=len(part)//2,N=n,ms=t*1000,tps=n/t,k=k,L=l,checks=c,reads=r)
  if scope=='main':data[g,'prefix']=vals
 flags={}
 for x in load(g,'flags'):
  if (x['key'],int(x['plan']))in main:
   flags[x['key'],int(x['plan']),x['source'],frozenset([x['a'],x['b']])]=tuple(int(x[k])for k in ['nested','compatible','same_candidates','same_output'])
 for a,b in comparisons:
  if b=='ar':continue
  stats=[];strict=[];marg=[]
  for j,v in selected.items():
   x,y=v[a],v[b];k=j[:3]+(frozenset((a,b)),);nested,compat,sd,so=flags[k]
   if j[-1]==0:
    delta=int(x['N'])-int(y['N'])
    stats.append((x['k']==y['k'],x['actions']==y['actions']and x['visited']==y['visited'],delta,delta>0,delta==0,delta<0,sd and so))
   marg.append((num(x,'T')-num(y,'T'))*1000)
   if nested and compat and x['terminal']==y['terminal']=='0':strict.append((j[0],vec(x),vec(y)))
  if strict:
   bykey=collections.defaultdict(list)
   for k,x,y in strict:bykey[k].append(np.r_[x,y])
   n,t,n0,t0=np.mean([np.mean(v,0)for v in bykey.values()],0)
   dr=pct(n/t,n0/t0)
  else:dr=None
  r=np.array(stats)
  add('T1_actions',group=g,a=a,b=b,starts=len(stats),k_agree=r[:,0].mean(),path_agree=r[:,1].mean(),delta_N=r[:,2].mean(),positive=r[:,3].mean(),zero=r[:,4].mean(),negative=int(r[:,5].sum()),non_positive=1-r[:,3].mean(),same_candidate_delivery=int(r[:,6].sum()),delta_ms=np.mean(marg),strict_starts=len(strict)//2,strict_pct=dr)
 for s in ('natural','prefix'):
  x=data[g,s];bts=bootstr[g,s]=boot(x,len(keys))
  for a,b in comparisons:
   if b not in x:continue
   rec=dict(group=g,scope=s,a=a,b=b,**paired(x[a],x[b],bts[a],bts[b]))
   add('paired',**rec)
   if (a,b) in actions:add('T1_switch',**rec)
   if (a,b) in controls:add('T2_predict',**rec)
   if b==S:
    for k,v in zip(keys,tps(x[a])/tps(x[b])):add('per_prompt',group=g,scope=s,arm=a,key=k,fold=folds[k]['fold'],ratio=v)
  for z in ('lean','linear'):
   def effect(r):return r[z+'11']-r[z+'10']-r[z+'01']+r[z]
   lo,hi=interval(effect(bts));add('T1_interactions',group=g,scope=s,base=z,tps_interaction=effect(rates(x)),lo=lo,hi=hi)
 print(g,'prefix',len(cols)//2,'main',len(main)*3,'natural',len(nat))
def accounting(g):
 rows=load(g,'cost')
 assert all(r['equal']=='1' and (r['events']=='1')==(int(r['rep'])==3)for r in rows)
 for (a,),items in group(rows,'arm').items():
  z={k:v for (k,),v in group(items,'variant').items()}
  def measure(v):return [r for r in z[v]if r['events']=='0']
  di=[r for r in z['online'] if r['events']=='1']
  online=measure('online')
  def gpu_mean(k):
   # DV decides on the host. Spec++ has no standalone feature event.
   # Keep non-applicable timings blank. Reject missing expected events.
   assert di
   if (a,k) in {('dv','predict'),('specpp','feature')}:
    assert all(r[k]=='' for r in di),(a,k)
    return ''
   assert all(r[k]!='' for r in di),(a,k)
   return avg(di,k)
  c={v:avg(measure(v),'ms')for v in z}
  add('T3_cost',group=g,arm=a,origins=len(di),**c,segment_minus_plain=c['segment']-c['plain'],empty_minus_segment=c['empty']-c['segment'],device_minus_segment=c['device']-c['segment'],online_minus_empty=c['online']-c['empty'],k=avg(online,'k'),N=avg(online,'N'),L=avg(online,'L'),wasted=avg(online,'wasted'),checks=avg(online,'checks'),reads=avg(online,'reads'),sync=avg(online,'sync_ms'),**{f'gpu_{k}':gpu_mean(k)for k in ['draft_total','predict','feature','target_verify','draft_extend']})
  for v in di:
   m,k=int(v['last']),int(v['k'])
   v['stop_type']='first'if k==1 else 'limit'if k==15 and m==14 else 'fill'if k==m+1 else 'later'
  for (label,),q in group(di,'stop_type').items():
   add('T3_stops',group=g,arm=a,stop=label,count=len(q),k=avg(q,'k'),N=avg(q,'N'),wasted=avg(q,'wasted'),reads=avg(q,'reads'))
 on={(r['key'],r['plan'],r['arm'],r['rep']):r for r in rows if r['events']=='0' and r['variant']=='online'}
 for a in ins:
  pairs=[]
  for (k,p,t,i),x in on.items():
   if t!=a:continue
   y=on[k,p,S,i]
   if all(x[c]==y[c] for c in ('draft','output','k','N')):
    pairs.append([num(x,c)-num(y,c)for c in ['reads','sync_ms','ms']])
  add('T3_matched_Splus',group=g,arm=a,origins=len(pairs)//3,**(dict(zip(['reads','sync_ms','ms'],np.mean(pairs,0)))if pairs else {}))
 for a,b in actions+controls:
  for view in ['online','segment','empty','device','plain']:
   units={(v['key'],v['plan'],v['rep'],v['arm']):v for v in rows if v['variant']==view and v['events']=='0'}
   diffs=[num(v,'ms')-num(units[k,p,r,b],'ms') for (k,p,r,m),v in units.items()if m==a]
   add('T3_switch',group=g,a=a,b=b,variant=view,n=len(diffs),ms=np.mean(diffs))
 for z in ['lean','linear']:
  for col in ['ms','reads','sync_ms']:
   q=[num(on[k,p,m,r],col)-num(on[k,p,z+'10',r],col)-num(on[k,p,z+'01',r],col)+num(on[k,p,z,r],col)for k,p,m,r in on if m==z+'11']
   add('T3_interaction',group=g,base=z,metric=col,n=len(q),delta=np.mean(q))
def pick(omit=-1):
 panel=[]
 for a in ins:
  readout=[];v={}
  for g in groups:
   use=np.array([folds[k]['fold']!=omit for k in ids[g]])
   h='8' if g=='speed8'else '32'
   readout.append(tps(reads[g][a][use].sum(0))*1000)
   for s,metric in [('natural','R'),('prefix','P')]:
    z=data[g,s];v[metric+h]=tps(z[a][use].sum(0))/tps(z[S][use].sum(0))
  eligible=all(vv>=.99 for vv in v.values())
  row=dict(omit=omit,arm=a,**v,G=math.sqrt(v['R8']*v['R32']),eligible=int(eligible),reads_1k=np.mean(readout),complexity=2 if a.startswith('lean')or a=='noadd'else 1 if a.startswith('linear')or a=='linno'else 0)
  row['blocked_by']='|'.join(n for n,t in v.items()if t<.99)
  panel.append(row)
 ranked=sorted(panel,key=lambda r:(-r['G'],r['arm']))
 good=[v for v in ranked if v['eligible']]
 winner=None
 if good:
  pool=[v for v in good if v['G']>=.99*good[0]['G']]
  low=min(v['reads_1k']for v in pool)
  winner=min((v for v in pool if v['reads_1k']<=low*1.01),key=lambda v:(v['complexity'],v['arm']))['arm']
 for i,v in enumerate(ranked):
  v.update(rank=i+1,chosen=int(v['arm']==winner));add('T7_candidates',**v)
 return winner,ranked[0]['arm']
def stability(g,a):
 gs=quality[g];keys=ids[g]
 for b in [S,'fast','dv','specpp']:
  for mode in ['all','both_EOS','either_cap','AR_EOS','AR_cap']:
   pairs=[]
   for key in keys:
    for i in (0,1):
     x,y,ar=(next(v for v in gs[key,name]if int(v['rep'])==i)for name in (a,b,'ar'))
     cap=bool(int(x['cap'])or int(y['cap']))
     if dict(all=True,both_EOS=not cap,either_cap=cap,AR_EOS=not int(ar['cap']),AR_cap=int(ar['cap']))[mode]:pairs.append((key,vec(x),vec(y)))
   row=dict(group=g,a=a,b=b,stratum=mode,n=len(pairs),prompts=len(set(k for k,_,_ in pairs)))
   if pairs:row['pct']=pct(tps(sum(x for _,x,_ in pairs)),tps(sum(y for _,_,y in pairs)))
   add('T6_termination',**row)
  xx=data[g,'natural'][a];yy=data[g,'natural'][b]
  for i,k in enumerate(keys):
   x,y=xx[i],yy[i];wa=x[1]/xx[:,1].sum();wb=y[1]/yy[:,1].sum()
   add('T6_influence',group=g,a=a,b=b,key=k,within=(tps(x)-tps(y))*(wa+wb)/2,share=(tps(x)+tps(y))*(wa-wb)/2,omit_pct=pct(tps(xx.sum(0)-x),tps(yy.sum(0)-y)),ratio=tps(x)/tps(y))
for g in groups:prepared(g);accounting(g)
winner,observed=pick()
held=[]
for fold in range(4):
 chosen,obs=pick(fold);held.append(chosen)
 for g in groups:
  for s in ('natural','prefix'):
   q=data[g,s];use=[folds[k]['fold']==fold for k in ids[g]]
   row=dict(group=g,scope=s,fold=fold,arm=chosen,n=sum(use),best_observed=obs)
   if chosen:
    x=q[chosen][use];y=q[S][use]
    row.update(pct=pct(tps(x.sum(0)),tps(y.sum(0))),median=np.median(pct(tps(x),tps(y))),wins=int(sum(tps(x)>tps(y))))
   add('T7_crossfold',**row)
focus=winner or observed
for g in groups:stability(g,focus)
alerts=[]
for x in tables['paired']:
 if x['a']!=focus or x['b'] not in [S,'dv','fast','specpp']:continue
 if x['estimate_pct']<=(0 if x['scope']=='natural' else -1):alerts.append([x['group'],x['scope'],x['b'],'direction'])
 if x['scope']=='natural' and x['median_pct']<=0:alerts.append([x['group'],x['scope'],x['b'],'median'])
for x in tables['T6_influence']:
 if x['omit_pct']<=0:alerts.append([x['group'],'natural',x['b'],'prompt leverage']);break
for x in tables['T6_termination']:
 if x['stratum']=='both_EOS' and x.get('pct',-1)<=0:alerts.append([x['group'],'natural',x['b'],'EOS subset'])
for g in groups:
 for b in [S,'dv','fast','specpp']:
  for name in ['local','dup4']:
   def quality_stat(k):return statistics.mean(avg(quality[g][j,k],name)for j in ids[g])
   if quality_stat(focus)>quality_stat(b)+.01:alerts.append([g,'quality',b,name])
for name,rows in tables.items():export(name,rows)
decision=dict(development_only=True,independent_test_run=False,independent_items_opened=0,hardware='2 x RTX 4090, TP1, bs=1',candidate=winner,best_observed_G=observed,chosen_by_fold=held,frequency=dict(collections.Counter(x or 'none' for x in held)),alerts=alerts,
 status='no_candidate' if winner is None else 'retain_for_follow_up' if alerts else 'prepare_independent_confirmation',scope='development; all confidence intervals descriptive after selection',open_questions=['task quality not measured','generalisation to sealed split','sensitivity to termination and long repetitions'])
save('candidate.json',decision)
print(decision['status'],winner,observed)
