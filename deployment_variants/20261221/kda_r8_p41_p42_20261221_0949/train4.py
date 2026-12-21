from math4 import *
from fit import fit,torch
import ast
tree=ast.parse((D/'train_reference.py').read_text())
exec(compile(ast.Module(body=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='grade'],type_ignores=[]),'train_reference.py','exec'))
Z=D/'frozen';P=D/'public'
def read_phase(stage,role):
 jobs=[r for r in rows('jobs.csv') if r['stage']==stage]
 assert len(jobs)==status_counts[stage]==len(paths(stage))
 assert read(Path(stage)/'closed.json')['rc']==0
 seen={}
 for j in jobs:
  key=j['key']
  assert sealed(stage,key)
  u=read(Path(stage)/'receipts'/f'{key}.json')
  op=Path(stage)/'ops'/u['op']
  if op not in seen:
   seen[op]=verify_engine(op,role)
   assert (op/'exit.rc').exists()
  d=read(D/u['doc']);trace(d,seen[op])
  yield key,d,op
status_counts={'collectA':31,'collectB':128}
def inputs():
 meta=md();old=labels();a=[];extra=[];results=[];counts=[];qual=[];short=[]
 for key,d,op in read_phase('collectA','A'):
  match(d,key);w=meta[key];y=d['ids']
  for k,pos in sorted(old):
   if k!=key:continue
   nm=f'{key}-{pos}'
   z=read(op/(nm+'.inc'))
   check=read(op/(nm+'-15.check'));seal1=read(op/(nm+'-15.seal'))
   same=read(op/(nm+'.ok'))
   assert z['chain']==old[k,pos]['candidate_sha']==ids(seal1['ids'])==check['proposal_sha']
   assert z['state']==check['checkpoint'] and z['L']==int(old[k,pos]['L15'])==check['accepted']
   assert same['restored'] and z['ref']['rel_l2']<1e-4
   assert z['labels']==[int(j<=z['L']) for j in range(1,16)]
   assert all(0<=s<=1 for s in z['prob']) and len(z['prob'])==15
   if same['full']:
    for depth in [1,3,5]:
     v=read(op/f'{key}-{pos}-{depth}.seal');c=read(op/f'{key}-{pos}-{depth}.check')
     assert v['ids']==seal1['ids'][:depth] and c['accepted']==min(depth,z['L'])
     short.append(dict(key=k,anchor=pos,k=depth,L=c['accepted'],common=1))
   r=dict(key=k,anchor=pos,prefix_sha=check['prefix_sha'],band=band(w),entropy=w['entropy'],fold=int(w['fold']),L=z['L'])
   qual.append(dict(**r,chain=z['chain'],restored=1,nudges=same['forced_reject_for_alignment'],state_error=z['ref']['rel_l2']))
   timings=[]
   for dep in range(1,16):
    ns=z['timing'][str(dep)];e=z['events'][str(dep)]
    assert len(ns)==3 and all(type(t)==int and t>0 for t in ns) and e['target']['ms']>0
    timings.append(ns)
    results.append(dict(**r,k=dep,N=min(z['L'],dep)+1,ns1=ns[0],ns2=ns[1],ns3=ns[2],med_ns=int(st.median(ns)),**{k+'_ms':v['ms'] for k,v in e.items()}))
   a.append(dict(**r,prob=z['prob'],ns=timings))
 table(P/'anchors.csv',qual);table(P/'fixed_times.csv',results);table(P/'early_stop.csv',short)
 assert len(a)==246 and len(short)==93
 for b in BANDS:
  values=[r['L'] for r in a if r['band']==b]
  assert (len(values),round(st.mean(min(i,5) for i in values),3),round(st.mean(values),3))==((127,2.937,3.37) if b=='8K' else (119,2.966,3.529))
 q={r['key']:r for r in rows(Y/'results/extra_inputs.csv')}
 for key,d,op in read_phase('collectB','B'):
  assert d['cap']==192 and d['input_sha']==q[key]['ling_sha256'] and q[key]['role']=='train'
  kept=0
  for t in d['trace']['rounds']:
   pos=t['before'];valid=d['n']-pos>=16
   assert t['candidate'][0]==d['ids'][pos-1] and t['k']==15 and t['before0']==pos
   assert t['L']==next((j for j in range(15) if t['pred'][j]!=t['candidate'][j+1]),15)
   assert t['pred'][:t['N']]==d['ids'][pos:pos+t['N']]
   assert all(0<=v<=1 for v in t['prob']) and len(t['prob'])==15
   if not valid:continue
   assert t['N']==t['L']+1
   extra.append(dict(key=key,anchor=pos,state=t['state'],prob=t['prob'],L=t['L'],labels=[int(t['L']>=j) for j in range(1,16)]))
   kept+=1
  total=len(d['trace']['rounds'])
  counts.append(dict(key=key,input_sha=d['input_sha'],output_sha=d['output_sha'],n=d['n'],stop=d['finish']['type'],total=total,kept=kept,remaining_lt16=total-kept))
 assert len(counts)==128 and set(q).isdisjoint(meta)
 table(P/'external_coverage.csv',counts)
 a.sort(key=lambda r:(r['key'],r['anchor']))
 put(Z/'train.json',extra);put(Z/'panel.json',a)
 return a,extra
def arrays(a):
 return np.asarray([r['prob'] for r in a],np.float32),np.asarray([r['L'] for r in a])[:,None]
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 Z.mkdir(exist_ok=True);P.mkdir(exist_ok=True)
 regress()
 a,extra=inputs();z=md();x,L=arrays(a);xe,Le=arrays(extra)
 y=(L>=KS).astype('f');ye=(Le>=KS).astype('f')
 n=1+np.minimum(L,KS)
 tm=np.array([r['ns'] for r in a],dtype=np.int64)*1e-9
 t=tm.mean(2);med=np.median(tm,2)
 fold=np.array([r['fold'] for r in a]);bands=np.array([r['band'] for r in a])
 old=read(Y/'results/models.json')
 prior={(int(r['fold']),r['band']):r for r in rows('old_cost.csv')};byfold=[]
 costs=[];bounds=[];grade_rows=[];record=[];tab=[];refs=[];effects=[]
 models={s:{} for s in S};exkeys=sorted({r['key'] for r in extra})
 for b in BANDS:
  mask=bands==b
  tab+=curves(n[mask],med[mask],b,read('protocol.json')['ranges'])
 table(P/'T2.csv',tab)
 for f in range(4):
  tr=fold!=f;testkeys=sorted(k for k in z if int(z[k]['fold'])==f);base=old[str(f)]
  trainkeys=sorted({a[i]['key'] for i in np.where(tr)[0]})
  assert len(testkeys)==8 and set(testkeys)==set(base['test']) and not set(testkeys)&set(trainkeys+exkeys)
  heads={};cost={}
  for m in range(1,15):
   model=fit(np.vstack([x[tr,:m],xe[:,:m]]),np.vstack([y[tr],ye]),446)
   heads[str(m)]=model.serialize()
  for b in BANDS:
   u=tr&(bands==b);times=t[u].mean(0);speeds=n[u].sum(0)/t[u].sum(0)
   rho=float(speeds.max());slope,intercept=np.polyfit(KS,times,1);pred=intercept+slope*KS
   assert min(intercept,slope)>0 and 10<rho<1000
   cost[b]=dict(seconds=pred.tolist(),charge=(rho*pred).tolist(),rho=rho)
   for age,params in [('old',base['cost'][b]),('R8',cost[b])]:
    if age=='old':
     q0=prior[f,b]
     assert float(q0['rho_tok_s'])==params['rho'] and abs(float(q0['slope_s'])+params['seconds'][0]-params['seconds'][1])<1.e-12
    sec=np.array(params['seconds']);res=times-sec
    costs.append(dict(fold=f,band=b,price=age,n_R8=int(u.sum()),n_train=int(u.sum()) if age=='R8' else int(prior[f,b]['n']),rmse_fit_ms=float(np.sqrt(np.mean(res**2))*1e3) if age=='R8' else float(prior[f,b]['rmse_ms']),intercept_s=2*sec[0]-sec[1],slope_s=sec[1]-sec[0],rho=params['rho'],ref_k=int(speeds.argmax()+1) if age=='R8' else int(prior[f,b]['ref_k']),rmse_R8_ms=np.sqrt(np.mean(res**2))*1e3,**{f'charge{k}':params['charge'][k-1] for k in range(1,16)},**{f'residual_ms{k}':res[k-1]*1e3 for k in range(1,16)}))
  for i,s in enumerate(S):
   model=dict(train=trainkeys,external=exkeys,test=testkeys,heads=heads if i%2 else base['heads'],cost=cost if i>=2 else base['cost'])
   models[s][str(f)]=model
   for b in BANDS:bounds.append(scan(model,f,b,s,x[(fold==f)&(bands==b)]))
   refs.append(dict(fold=f,method=s,n_extra=len(extra),n_dev=int(tr.sum()),fit=len(extra)+int(tr.sum()),head_sha=sig(model['heads']),cost_sha=sig(model['cost']),train_sha=sig(trainkeys),test_sha=sig(testkeys)))
 for f in map(str,range(4)):
  m0,m1,m2,m3=[models[tag][f] for tag in S]
  assert m0['heads']==m2['heads']==old[f]['heads'] and m1['heads']==m3['heads']
  assert m0['cost']==m1['cost']==old[f]['cost'] and m2['cost']==m3['cost']
  assert len(m0['test'])==8 and set(m0['train']+m0['external']).isdisjoint(m0['test'])
 put(Z/'models.json',models);table(P/'bindings.csv',refs);table(P/'T4.csv',costs);table(P/'T3_bounds.csv',bounds)
 for s in S:
  pr=np.empty((len(a),14,15))
  margins=np.empty((len(a),15))
  for i,r in enumerate(a):
   M=models[s][str(r['fold'])];b=r['band'];price=M['cost'][b]['charge']
   l,steps=actions(x[i],M,b)
   if s=='C0':assert l==2 and len(steps)==1
   for m in range(1,15):
    pr[i,m-1]=predict(x[i],M['heads'],m)
    alt=x[i].copy();alt[m:]=1.-alt[m:]
    assert np.array_equal(pr[i,m-1],predict(alt,M['heads'],m))
   margins[i]=np.diff([0]+price)
   record.append(dict(key=r['key'],anchor=r['anchor'],band=b,fold=r['fold'],method=s,k=l,m=len(steps),actions=json.dumps(steps),N=int(n[i,l-1]),wall_ns=int(st.median(r['ns'][l-1]))))
  for b in BANDS:
   sel=bands==b
   for m in range(1,15):
    for j in range(1,16):
     p=pr[sel,m-1,j-1];v=y[sel,j-1];fee=margins[sel,j-1];close=abs(p-fee)<=.05
     for f in range(4):
      mask=fold[sel]==f;near=close&mask
      byfold.append(dict(band=b,fold=f,method=s,m=m,j=j,pred=p[mask].mean(),freq=v[mask].mean(),charge=fee[mask].mean(),near_n=int(near.sum()),near_p=p[near].mean() if near.any() else 'NA',near_y=v[near].mean() if near.any() else 'NA',**grade(p[mask],v[mask])))
     grade_rows.append(dict(band=b,method=s,m=m,j=j,pred=p.mean(),freq=v.mean(),charge=fee.mean(),near_n=int(close.sum()),near_p=p[close].mean() if close.any() else 'NA',near_y=v[close].mean() if close.any() else 'NA',**grade(p,v)))
  for b in BANDS:
   u=[r for r in record if r['method']==s and r['band']==b];rate=sum(r['N'] for r in u)*1e9/sum(r['wall_ns'] for r in u)
   cs=Counter(r['k'] for r in u);cnt=len(u)
   effects.append(dict(band=b,method=s,count=cnt,tok_s=rate,mean_k=st.mean(r['k'] for r in u),mean_N=st.mean(r['N'] for r in u),first_continue_pct=100*sum(r['m']>1 for r in u)/cnt,**{f'ge{j}_pct':100*sum(r['k']>=j for r in u)/cnt for j in (3,4,5)},**{f'k{j}':cs[j] for j in range(1,16)}))
 table(P/'T3_folds.csv',byfold);table(P/'T3.csv',grade_rows);table(P/'T5.csv',effects);table(P/'oof.csv',record)
 def contrasts(b):
  r=[next(x['tok_s'] for x in effects if x['band']==b and x['method']==s) for s in S]
  return dict(band=b,C1_C0=r[1]-r[0],C2_C0=r[2]-r[0],C3_C0=r[3]-r[0],interaction_tok_s=r[3]-r[1]-r[2]+r[0])
 table(P/'T5_delta.csv',[contrasts(b) for b in BANDS])
 put(Z/'ready.json',dict(model=sha(Z/'models.json'),decisions=sha(P/'oof.csv'),external=len(extra),sources={s:sha(D/s/'sources.json') for s in ['collectA','collectB']},protocol=sha('protocol.json'),jobs=sha('jobs.csv'),time=time.time()))
 print('frozen',read(Z/'ready.json')['external'])
if __name__=='__main__':main()
