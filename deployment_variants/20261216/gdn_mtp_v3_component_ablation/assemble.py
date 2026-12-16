from statistics_v3 import *
import shutil,gzip
names=['01_reproduction','02_features','03_cost','04_factorial','05_controllers','06_continuation','07_depth','08_price','09_attribution','10_transfer','11_candidates','12_confirmation']
def render_csv(name,values):
 def fmt(v):
  if isinstance(v,(float,np.floating)):return '%.3f'%v
  if isinstance(v,str) and ('.' in v or 'e-' in v):
   try:return '%.3f'%float(v)
   except ValueError:pass
  return v
 csvout(w/(name+'.csv'),[{k:fmt(v) for k,v in r.items() if v!=''} for r in values])
def cost_tables():
 source=csvin(inp/'requests.csv');bench=csvin(inp/'bench.csv');rc=csvin(inp/'costs.csv')
 records=[]
 for g in GG:
  a=[r for r in source if r['method']=='v3' and r['group']==g]
  b=[r for r in rc if r['group']==g and r['fold']=='0'];mdl=spec(g,0)['model']
  mean=lambda key:np.median([float(r[key]) for r in b])
  ratio=lambda k,v:sum(float(r[k]) for r in a)/sum(float(r[v]) for r in a)
  records.append(dict(group=g,probe_host_us=mean('fee_us'),feature_graph_us=mean('feature_gpu_us'),prediction_graph_us=mean('prediction_gpu_us'),model=mdl,logistic_isolated_us=np.median([float(r['gpu_graph_us']) for r in bench if r['model']==mdl]),probe_readback_us=mean('readback_us'),gain_head='not isolated',argmax='not isolated',online_switch_us_round=ratio('switch_ns','rounds')*.001,online_sync_us_check=ratio('sync_ns','checks')*.001,online_wall_ms_round=ratio('wall_ns','rounds')*1e-6,online_checks=ratio('checks','rounds')))
 csvout(w/'overhead.csv',records)
def complexity(g):
 sp=spec(g,0)
 return sum((dim(sp['model'].split('-')[1],m)+1)*15 for m in range(1,15))+sum(sum((len(a)+1)*len(b) for a,b in c['layers']) for c in sp['heads'].values())
def allstats():
 cost_tables()
 raw=csvin(u/'matrix-1.csv')
 for r in raw:
  if r['method'] in ['C','S17']:r['parameters']=str(complexity(r['group']))
  if r['phase']=='P3' and r['fit_type']=='frozen' and r['early']=='0':r['lock_ahead']='0'
  if r['phase']=='P4' and r['method']=='S10':r['lock_ahead']='0'
 for k,v in enumerate(names):
  if k in (0,8,10,11):continue
  render_csv(v,[r for r in raw if r['phase']=='P'+str(k)])
 # Preserve full-precision source and publish three-decimal tables.
 for name in (names[0],names[8]):
  shutil.copy(w/(name+'.csv'),u/(name+'_raw.csv'))
  render_csv(name,csvin(w/(name+'.csv')))
 finalists=[];pareto=[];lin=[];cf=[];perf=[]
 for g in GG:
  rr=[r for r in raw if r['group']==g and (r['phase']=='P10' or r['phase']=='P9' and r['method'].endswith('U3'))]
  ref=next(r for r in rr if r['method']=='C')
  for r in rr:
   method=r['method']
   for basis in ['C']:
    r.update(vs_V3_pct=(float(r['tok_s'])/float(ref['tok_s'])-1)*100)
   if method.endswith('U3'):r['rule']='nested selection'
   if method=='C':r['rule']=spec(g,0)['model']+' '+spec(g,0)['kind']
   finalists.append(r)
  for method in ['P10_A','P10_B','P10_C','P4_S3','P4_S4','P4_S10','P4_S14']:
   r=by(loadr(method),g);i=r['i'];k=r['k'];n=r['n'];t=r['t']
   for variant in ['observed','drop_fees','drop_split','fill_to_L','cut_waste','min3','cap7','long_only','median_clock']:
    k2={'min3':k.clip(3),'cap7':k.clip(max=7),'cut_waste':np.minimum(k,L[i].clip(1)),'fill_to_L':np.maximum(k,L[i]),'long_only':np.where(L[i]>=8,np.maximum(k,L[i]),k)}.get(variant,k)
    base=pick(np.median(H[i],axis=-1) if variant=='median_clock' else T[i],k2)
    tt=base+(0 if variant=='drop_fees' else r['ctrl'])+(0 if variant=='drop_split' else r['seg'])
    cf.append(dict(group=g,method=method,change=variant,changed=int((k!=k2).sum()),n=int(pick(Y[i],k2).sum()),rate=rate(pick(Y[i],k2),tt),delta=rate(pick(Y[i],k2),tt)-rate(n,t)))
  for name in ('A','B'):
   q=select(csvin(u/'ranking.csv'),15,name)
   for cost in ['C5','C6','C9']:
    a=by(oof(replace(q,cost=cost)),g);lin.append(dict(method=name,group=g,cost=cost,**metrics(a)))
 for name in ['A','B']:
  y=[r for r in finalists if r['method']==name]
  for r in y:r['gm_relative']=np.prod([1+s['vs_V3_pct']/100 for s in y])**.5
 render_csv(names[10],finalists)
 csvout(w/'loss_counterfactuals.csv',cf);csvout(w/'finalist_cost_cross.csv',lin)
 for row in csvin(w/'ranking_clock-1.csv'):
  if row['mask']!='15':continue
  y=dict(row,gm=np.sqrt(float(row[g8])*float(row[g32])),checks=(float(row[g8+'calls'])+float(row[g32+'calls']))/2,params=int(row['params']))
  pareto.append(y)
 for p in pareto:
  for col in ['checks','params']:
   p['frontier_'+col]=not any(a[col]<=p[col] and a['gm']>=p['gm'] and (a[col]<p[col] or a['gm']>p['gm']) for a in pareto)
 csvout(w/'pareto.csv',sorted(pareto,key=lambda y:-y['gm']))
 for j in range(3):
  for r in csvin(u/f'matrix{j}.csv'):perf.append({k:r[k] for k in ['phase','group','method','clock','tok_s','depth','committed','control_us','total_n','total_s']})
 csvout(w/'clock_rotations.csv',perf)
 cfg=read(u/'gpu/config.json')
 confirmed=[]
 for g in GG:
  for method in cfg['methods'][g]:
   confirmed.append(dict(group=g,method=method,independent_eligible=read(w/'independent_inventory.json')[g].get('eligible',0),fork='pending',natural='pending',stress='pending',repeats=3,seed=1,cap=4096,quality='external grades required'))
 render_csv(names[11],confirmed)
 stats0=[]
 for g in GG:
  for f in range(4):
   m=15^(1<<f)
   for cc in ('C1','C2','C4'):
    obj=fit(Rule('S3',cost=cc),g,m,-1)
    stats0.append(dict(group=g,fold=f,cost=cc,threshold=obj['th']))
 csvout(w/'thresholds.csv',stats0)
 for name in ('P10_A','P10_B','P10_C','P9_A_U3','P9_B_U3','P3_refit_A00','P3_refit_A10','P3_refit_A01','P3_refit_A11'):
  r=loadr(name)
  with gzip.open(w/(name+'.csv.gz'),'wt') as f:
   wr=csv.writer(f);wr.writerow('group prompt_id prefix fold k actual_accepted n control_us split_us time_s checks actions'.split())
   for j in range(N):
    p=r['path'][j];k=r['k'][j]
    wr.writerow([G[j],ID[j],ds['prefix'][j],F[j],k,min(k,L[j]),r['n'][j],r['ctrl'][j]*1e6,r['seg'][j]*1e6,r['t'][j],(p!=0).sum(),' '.join(f'{a}/{p[a]}' for a in np.where(p)[0])])
if __name__=='__main__':allstats()
