from evaluate import paired
from learn import *
from scipy.stats import rankdata
def select(table,**filters):
 return [r for r in lines(O/(table+'.csv')) if all(r[k]==str(v) for k,v in filters.items())]
def onepick(table,**filters):
 r=select(table,**filters);assert len(r)==1,(table,filters);return r[0]
def aux():
 cal=[];cases=[];prefixes=[];distro=[];estimate=[];diagnostics=[];added=[];pooled=[];preval=[];oracle_test=[]
 overlap=[];thresholds=[];longfit=[];evals=[];
 raw=lines(O/'table1.csv');aggs=lines(O/'all.csv')
 for g in glist:
  orig=stack(g,'V3');idx=orig['index'];s=classes(orig);m=orig['actionk'];loss=np.maximum(L[idx]-m,0)
  for st in [1,2,3]:
   for j in range(15):
    z=(s==st)&(loss==j)
    distro.append(dict(group=g,stage=st,miss=j,rows=z.sum(),share=z.sum()/(s==st).sum(),lost=j*z.sum()))
  rs=[load(R/f'pred-V3-{g}-{r}.npz') for r in range(3)]
  a=cat(rs);i=a['id'];rep=a['rep'];legal=a['legal'];s=a['stage'];true=a['truth'];index=np.arange(len(i));m=a['m']
  def result(method):
   return dict(sec=a[method+'__sec'],y=a[method+'__y'])
  b=paired(i)
  for key in ['C1','C4','C5','M1','cal_rho','cal_rho_time','M5offset','M3','M4','M5','M6','M7','M7c']:
   for ref in (['M0'] if key not in ['M5','M5offset'] else ['M0','M4']):
    added.append(dict(group=g,method=key,reference=ref,**b(result(key),result(ref))))
  base=result('V3')
  for k in ['M0','M1','M3','M4','M5','M5offset','M6','M7','M7c','M3_F1','M5_F1','chosen_F2']:
   j=a[k+'__k'];y=a[k+'__y'];b0=a['O5__k'];dy=y-a['orig_y'];t0=a[k+'__sec']-a['orig_sec'];fee=a[k+'__fore']+fees[g][1]*a[k+'__new']
   for st in (0,1,2):
    q=(s==st) if st else np.ones(len(i),bool)
    cnt=lambda x:np.sum(x&q)/3
    op=(b0>m);ch=j>m;overlap.append(dict(group=g,method=k,stage=st,extended=cnt(ch),opportunities=cnt(op),intersection=cnt(ch&op),exact_d=cnt(ch&op&(j==b0)),too_short=cnt(ch&op&(j<b0)),too_long=cnt(ch&op&(j>b0)),no_extra=cnt(ch&(dy==0)),first_error_before=cnt(ch&(L[i]<m)),at_boundary=cnt(ch&(L[i]==m)),useful_n=sum(dy[q])/3,oracle_n=sum((a['O5__y']-a['orig_y'])[q])/3,ms_no_fee=sum((t0-fee)[q])*1e3/3,fees_ms=sum(fee[q])*1e3/3))
   for label in ['V3','static','noearly']:
    for p in (0,1,3,5):
     value=rate(result(label)['y'],result(label)['sec'])*(1+p/100)
     thresholds.append(dict(group=g,method=k,ref=label,hurdle_pct=p,required_tps=value,observed=rate(y,a[k+'__sec']),module_free=rate(y,a[k+'__sec']-fee),budget_all_us=1e6*(y.sum()/value-(a[k+'__sec']-fee).sum())/a[k+'__new'].sum(),tokens_short=(value*a[k+'__sec'].sum()-y.sum())/3))
  for f in range(4):
   for rep0 in range(3):
    f0=R/'models'/f'{g}-{rep0}-{f}'
    with f0.with_suffix('.pkl').open('rb') as h:par=pickle.load(h)
    ix=par['test_idx'];keep=V3[ix];ix=ix[keep]
    ok=(rep==rep0)&(cv[i]==f)&(s<3)
    assert np.array_equal(i[ok],ix)
    rr=m[ok];s0=s[ok]
    for typ in CAL+['M1']:
     typ0=par['selection']['cal'] if typ=='M1' else typ
     v=par['survival_'+typ0][keep];cost=par['calibrators'][typ0]
     num=sum((2*len(x[1]) if x[0]=='iso' else 3 if typ=='depth' else 1 if typ=='temperature' else 2) for x in cost.values())
     evals.append(dict(group=g,fold=f,rep=rep0,tag=typ,cal=typ0,coeff_or_knots=num))
     for j in (8,12,15):
      future=(rr<j);truth=L[ix]>=j
      for st in (0,1,2):
       valid=future&((s0==st) if st else True)
       if not valid.any():continue
       y0=truth[valid];p0=v[valid,j-1]
       longfit.append(dict(group=g,tag=typ,depth=j,stage=st,n=len(p0),pred=p0.sum(),actual=y0.sum(),error2=np.square(p0-y0).sum(),nll=-np.log(np.where(y0,p0,1-p0).clip(1e-9,1)).sum()))
  for key in ['M5','M3','M1','M4','M0','M6','M7','M7c']:
   p=a[key+'__pred'];dn=a[key+'__y']-a['orig_y'];ch=a[key+'__k']-m;dt=1000*(a[key+'__sec']-a['orig_sec'])
   for js,d in enumerate(DS):
    use=legal[:,js];order=np.argsort(p[use,js],kind='stable')
    for h,set0 in enumerate(np.array_split(order,10)):
     u=index[use][set0]
     cal.append(dict(group=g,method=key,d=d,decile=h+1,rows=len(u),prompts=len(set(K[i[u]])),pred=p[u,js].mean(),true=true[u,js].mean(),pos=(true[u,js]>0).mean()))
    for tag,mask in [('all',use),('long8',use&(L[i]>=8)),('short',use&(L[i]<=m)),('early',use&(L[i]>m))]:
     u=index[mask];r=(true[u,js]>0);x=p[u,js]
     auc=(rankdata(x)[r].sum()-r.sum()*(r.sum()+1)/2)/r.sum()/(~r).sum() if r.any() and not r.all() else None
     z=dict(group=g,method=key,d=d,subset=tag,n=len(u)//3,auc=auc,mean_pred=x.mean(),mean_true=true[u,js].mean(),truth_pos=r.mean(),pred_pos=(x>0).mean(),net_mae=abs(x-true[u,js]).mean())
     if key in ('M0','M1'):
      h=a['f_predN_'+('raw' if key=='M0' else 'm1')][u,js];y=a['dn'][u,js]
      z.update(pred_n=h.mean(),true_n=y.mean(),n_mae=abs(h-y).mean())
     estimate.append(z)
   act=ch>0;loser=act&(dn==0)
   item=dict(group=g,method=key,extra=act.sum()/3,added=dn.sum()/3,useful_ms=dt[act&~loser].sum()/3,waste_ms=dt[loser].sum()/3,unchanged_ms=dt[~act].sum()/3,net_ms=dt.sum()/3,no_reward_pct=100*loser.sum()/act.sum())
   for st in (1,2):item[f's{st}_changed']=(act&(s==st)).sum()/3
   diagnostics.append(item)
   if key not in ('M5','M1','M0'):continue
   for j in index:
    b0=dict(group=g,method=key,rep=rep[j],id=i[j],key=K[i[j]],prefix=A['prefix'][i[j]],stage=s[j],m=m[j],L=L[i[j]],y0=a['orig_y'][j],ms0=a['orig_sec'][j]*1000,k=m[j]+ch[j],y=a[key+'__y'][j],ms=a[key+'__sec'][j]*1000,rate=a[key+'__y'][j]/a[key+'__sec'][j],rho=a['rho'][j],new_fee_us=a[key+'__new'][j]*fees[g][1]*1e6,fore_us=a[key+'__fore'][j]*1e6,split_us=splits[g][m[j],m[j]+ch[j]]*1e6)
    for h,d in enumerate(DS):
     if legal[j,h]:b0.update({k+str(d):v for k,v in [('pred',p[j,h]),('true',true[j,h]),('dn',a['dn'][j,h]),('costms',1000*a['dt'][j,h])]})
    prefixes.append(b0)
   if key=='M5':
    for st in (1,2):
     for kind,mask in [('missed_long',(L[i]>=8)&(ch==0)&(a['top']>0)),('wasted',loser)]:
      ids=index[mask&(s==st)&(rep==0)]
      # Choose closest to the median regret among these cases.
      if not len(ids):continue
      j=ids[np.argsort(a['top'][ids]-dn[ids]+a['rho'][ids]*dt[ids]/1000)[len(ids)//2]]
      cases.append(dict(kind=kind,**prefixes[len(prefixes)-len(index)+j]))
  for js,d in enumerate(DS):
   u=legal[:,js]
   for cost in ('f_dt','f_dt5'):
    x=a[cost][u,js];y=a['dt'][u,js]
    preval.append(dict(group=g,d=d,clock=cost,n=len(x)//3,pred_ms=x.mean()*1000,true_ms=y.mean()*1000,mae_ms=abs(x-y).mean()*1000))
  roll={k:rate(a[k+'__y'],a[k+'__sec']) for k in ['V3','static','noearly','Oracle']}
  for sc in scopes:
   for name in ['O'+str(j) for j in range(10)]:
    for price in ['charged','raw','ledger','reference']:
     rows=[r for r in raw if r['group']==g and r['panel']=='V3' and r['scope']==sc and r['rep']!='3' and r['method']==name and r['pricing']==price]
     if not rows:continue
     assert len(rows)==3
     f={k:np.mean([float(x[k]) for x in rows]) for k in ['tokens','seconds','eligible','extended','d','extraN','extra_ms']}
     speed=f['tokens']/f['seconds'];pooled.append(dict(group=g,scope=sc,method=name,pricing=price,tps=speed,vsV3=100*(speed/roll['V3']-1),vsNoearly=100*(speed/roll['noearly']-1),vsStatic=100*(speed/roll['static']-1),gap_closed=100*(speed-roll['V3'])/(roll['Oracle']-roll['V3']),**f))
     if price=='charged':
      a0=cat([load(R/f'oracle-V3-{g}-{rep0}-{sc}-{int(name[1:])}.npz') for rep0 in range(3)])
      assert np.array_equal(a0['id'],i)
      for ref in ('V3','static','noearly'):oracle_test.append(dict(group=g,scope=sc,method=name,reference=ref,**b(a0,result(ref))))
 agg=defaultdict(lambda:np.zeros(5))
 for r in longfit:agg[r['group'],r['tag'],r['depth'],r['stage']]+=np.array([r[j] for j in ['n','pred','actual','error2','nll']])
 lk=[dict(group=g,tag=k,depth=j,stage=st,n=count/3,pred=a/count,actual=b/count,brier=c/count,nll=d/count) for (g,k,j,st),(count,a,b,c,d) in agg.items()]
 for name,z in [('long_calibration',lk),('calibration_params',evals),('overlap',overlap),('thresholds',thresholds),('score_bins' ,cal),('example_errors',cases),('loss_distribution',distro),('gain_diagnostics',estimate),('cost_parts',diagnostics),('secondary_pairs',added),('table1_rotate',pooled),('marginal_time',preval),('oracle_pairs',oracle_test)]:
  write(O/(name+'.csv'),z)
 write(O/'prefix_decisions.csv.gz',prefixes)
 # Export AR separately in the presentation table. These are not replay rates.
 write(O/'table6_with_reference.csv',lines(O/'table6.csv')+[dict(panel='historical-online-only',group=r['group'],method='AR',tps=r['decode_tok_s'],prompts=r['prompts']) for r in lines(D/'AR.csv')])
 # Display copies. Raw CSV stays lossless.
 out=O/'tables_3dp';out.mkdir(exist_ok=True)
 def fmt(k,v):
  if k in ['bin','id','prompt','prefix','value','timestamp','path','key']:return v
  try:return f'{float(v):.3f}' if ('.' in v or 'e' in v) else v
  except ValueError:return v
 for f in sorted(O.glob('*.csv')):
  if f.name in ['stops.csv','reproduction.csv']:continue
  write(out/f.name,({k:fmt(k,v) for k,v in d.items()} for d in lines(f)))
if __name__=='__main__':aux()
