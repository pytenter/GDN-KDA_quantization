"""Join out-of-fold predictions, matched fixed costs, independent controller trials."""
from cost import *
from learn import sigmoid

def validate_action(row,tag,z,yp,bank,prior,states):
 fold=str(z['fold']);b=z['band'];actions=row['actions']
 if tag=='OLD':
  from math import exp
  old=prior[fold];x=states['p1'];q=old['heads']['1']
  val=(x-q['mean'][0])/q['std'][0]
  p=np.minimum.accumulate(sigmoid(np.clip(val,-12,12)*np.array(q['w'][0])+q['b']))
  act=1+int(np.argmax(1+np.cumsum(p)[:4]-np.array(old['cost'][b]['charge'][:4])))
  assert act in [1,2] and row['k']==act and actions==[[1,act,act]]
  return 0
 price=bank[fold]['cost'][b]
 m=1 if tag[0]=='D' else 2 if tag[0]=='E' else None
 steps=[m] if m is not None else ([1,2] if row['k']>1 else [1])
 for j,m in enumerate(steps):
  prob=yp[tag[1:]+'_'+str(m)];cut=price['q'+str(m+1)]
  actual=actions[j][1]
  if bool(actual)!=(prob>cut):assert abs(prob-cut)<5e-5
  assert actions[j]==[m,actual,m+actual]
 assert actions[-1][-1]==row['k']
 err=abs(row['value']-prob)
 assert err<5e-5,(z['key'],z['pos'],tag,err)
 return err

def analytic(d,early=False):
 aa,zs=observations(d)
 yps={v['prefix_sha']:v for v in stream(d/'probabilities.jsonl.gz')}
 a={v['prefix_sha']:v for v in aa}
 bank=read(d/'short.json');prior=read(d/'models.json')
 b0={x['prefix_sha']:x for x in stream(d/'branch_branches.jsonl.gz')} if not early else {}
 mix={x['prefix_sha']:x for x in stream(d/'both_branches.jsonl.gz')} if (d/'both_branches.jsonl.gz').exists() and not early else {}
 trials=[];heads=[];choices=[];first=[];third=[];gaps=[];overview=[];blocks=[]
 for band in BANDS:
  boot=Boot(rows(d/'inputs.csv'),band)
  zz=[z for z in zs if z['band']==band and z['strict']]
  ix=boot.indexes(zz)
  n,t=matrices(zz);j=np.arange(len(ix))
  depth=n[:,3]-1;prefixes=[x['prefix_sha'] for x in zz]
  s=[a[p] for p in prefixes];yo=[yps[p] for p in prefixes]
  kinds={k:np.full(len(j),k) for k in (0,1,2,3)}
  for k,ks in [('O12',[1,2]),('O23',[2,3]),('O123',[1,2,3])]:kinds[k]=oracle(n,t,ks)
  def trial(z,r,name):
   checks=[v for v in r['branches'] if v.get('policy')==name and v['kind']=='qualification']
   assert len(checks)==1
   v=checks[0];k=v['k'];p=z['prefix_sha']
   assert v['N']==z['n'+str(k)] and z['key']==r['key'] and z['turn']==r['turn']
   assert all(abs(e-a[p][col])<1e-7 for e,col in zip(r['history'],hist_names))
   err=validate_action(v,name,z,yps[p],bank,prior,a[p])
   tx=[]
   for rep in range(3):
    pair=[q for q in r['branches'] if q.get('policy')==name and q['rep']==rep]
    vs={q['kind']:q for q in pair}
    assert len(pair)==2 and all(q['k']==k and q['raw_hash']==v['raw_hash'] and q['N']==v['N'] for q in pair)
    assert vs['live']['actions']==v['actions'] and vs['preset']['preset']==k
    dt=(vs['live']['wall_ns']-vs['preset']['wall_ns'])/1e6
    trials.append(dict(key=z['key'],band=band,prefix_sha=p,policy=name,pos=z['pos'],k=k,N=v['N'],rep=rep,live_ns=vs['live']['wall_ns'],preset_ns=vs['preset']['wall_ns'],diff_us=dt*1e3,prob_error=err))
    tx.append(dt)
   return k,np.mean(tx)
  for arm in list(kinds)+['OLD']+['D'+g for g in groups(1) if g!='F1']+['E'+g for g in groups(2)]+(['CF2'] if mix and mix[prefixes[0]]['branches'] else []):
   if arm in kinds:k=kinds[arm];dt=np.zeros(len(j))
   elif early:
    if arm=='OLD':continue
    m=1 if arm[0]=='D' else 2
    k=np.array([m+int(yp[arm[1:]+'_'+str(m)]>bank[str(z['fold'])]['cost'][band]['q'+str(m+1)]) for yp,z in zip(yo,zz)])
    dt=np.zeros(len(j))
   else:
    pool=mix if arm=='CF2' else b0
    u=[trial(z,pool[z['prefix_sha']],arm) for z in zz]
    k=np.array([v[0] for v in u]);dt=np.array([v[1] for v in u])
   label={0:'Native2',1:'P1',2:'P2',3:'P3'}.get(arm,arm)
   N=n[j,k];T=t[j,k];net_t=T+dt
   rate=lambda N,T:1000*N.sum()/T.sum()
   r0=rate(N,T);r1=rate(N,net_t);base=rate(n[:,2],t[:,2]);native=rate(n[:,0],t[:,0])
   bs=boot.dist(ix,N,net_t);b2=boot.dist(ix,n[:,2],t[:,2]);b0rate=boot.dist(ix,n[:,0],t[:,0])
   central=100*(r1/base-1);lo,hi=ci(100*(bs/b2-1))
   if label in ('O12','O23','O123'):
    ks=[int(c) for c in label[1:]];lo,hi=oracle_ci(n,t,ks,boot,ix)
   ol,oh=ci(100*(bs/b0rate-1))
   zl,zh=ci(100*(boot.dist(ix,N,T)/b2-1))
   costlo,costhi=ci(boot.dist(ix,dt*1e3,np.ones(len(j))))
   counts=[np.count_nonzero(k==m) for m in (1,2,3)]
   ident=dict(band=band,policy=label,n=len(zz),prompts=len(set(ix)))
   heads.append(dict(**ident,rate0=r0,zero_pct=100*(r0/base-1),zero_lo=zl,zero_hi=zh,fee_us=np.mean(dt)*1e3,budget_us=1e3*(N.sum()*1000/base-T.sum())/len(N),rate_net=r1,net_pct=central,lo=lo,hi=hi,native_pct=100*(r1/native-1),native_lo=ol,native_hi=oh,N=N.sum(),wall_ms=T.sum(),net_wall_ms=net_t.sum(),k1=counts[0],k2=counts[1],k3=counts[2]))
   if label in ('O12','O23','O123'):heads[-1].update(zero_lo=lo,zero_hi=hi)
   for fold in range(4):
    f=np.array([z['fold']==fold for z in zz])
    blocks.append(dict(**ident,fold=fold,fold_n=f.sum(),net_gain=100*(rate(N[f],net_t[f])/rate(n[f,2],t[f,2])-1)))
   if arm in kinds:continue
   for l,z in enumerate(zz):
    choices.append(dict(key=z['key'],fold=z['fold'],band=band,policy=label,pos=z['pos'],prefix_sha=z['prefix_sha'],L3=depth[l],k=k[l],N=N[l],ms0=T[l],delta_us=dt[l]*1e3))
   overview.append(dict(**ident,fee_us=dt.mean()*1e3,lo=costlo,hi=costhi,median_us=np.median(dt)*1e3,budget_us=heads[-1]['budget_us'],room_us=heads[-1]['budget_us']-dt.mean()*1e3))
   if label[0] in ('D','E','C'):
    group={'D':'O12','E':'O23','C':'O123'}[label[0]]
    ko=kinds[group];rO=rate(n[j,ko],t[j,ko])
    gaps.append(dict(**ident,oracle=group,ceiling_pct=100*(rO/base-1),zero_pct=heads[-1]['zero_pct'],net_pct=central,gap_choice_pp=100*(rO-r0)/base,gap_control_pp=100*(r0-r1)/base,regret_pp=100*(rO-r1)/base))
   if label[0]=='D' or label=='OLD':
    stop=k==1
    def conditional(mask):return 100*stop[mask].mean() if mask.any() else ''
    first.append(dict(**ident,stop_pct=100*stop.mean(),two_pct=100*(k==2).mean(),stop_L0=conditional(depth==0),stop_L1=conditional(depth==1),stop_L2plus=conditional(depth>=2),correct=((depth<2)&stop).sum(),L1_count=(depth==1).sum(),missed_L1=((depth==1)&~stop).sum(),missed_safe=((depth<2)&~stop).sum(),false_stop=((depth>=2)&stop).sum(),lost=(n[:,2]-N).sum(),saved_ms=(t[:,2]-T).sum(),net_pct=central))
   if label[0]=='E':
    add=(k==3);win=(depth==3);wrong=add&~win
    third.append(dict(**ident,add_pct=100*add.mean(),added=add.sum(),success=(add&win).sum(),success_pct=100*win[add].mean() if add.any() else '',wrong=wrong.sum(),wrong_ms=(T-t[:,2])[wrong].sum(),miss=(win&~add).sum(),recall_pct=100*add[win].mean() if win.any() else '',fee_us=dt.mean()*1e3,net_pct=central))
 for name,v in [('T5_stops',first),('T6_add',third),('T7_pairs',heads),('T8_overhead',overview),('T9_gaps',gaps),('fold_net',blocks),('choices',choices),('live_preset',trials)]:
  if v:write(d/(('zero_' if early else '')+name+'.csv'),v)
if __name__=='__main__':analytic(Path(sys.argv[1]),'--zero' in sys.argv)
