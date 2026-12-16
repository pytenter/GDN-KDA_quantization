"""Checks on rebuilt models and locked held-out decisions. No training in this script."""
from learn import *
import frozen as v
from itertools import product
tests=[]
def record(test,observations,note):
 tests.append(dict(test=test,observations=observations,result="PASS",note=note))
assert sha(S/'protocol.json')=='69611d3937c62c384ec10b325b82b5bac371f49be6c7150e3a2a1fd570fdc454'
assert len(set(zip(P,A['prefix'])))==3579
assert len(set(A['prompt_id']))==len(set(zip(A['prompt_id'],cv)))
assert set(K[V4])<=set(K[V3]) and not A['hist'][V3].any()
for row in lines(R/'isolation.csv'):
 assert not set(row['train_ids'].split())&set(row['test_ids'].split()) and row['overlap']=='0'
record("fold isolation",28,"prompt ID and fold masks, auxiliary overlaps checked")
assert np.allclose(t,np.nanmean(A['clocks'],axis=2),rtol=0,atol=1e-12)
assert np.all((np.isfinite(A['clocks']).sum(2)==A['reps'][:,None])&(n==1+np.minimum(L[:,None],J)))
assert (n[L==0]==1).all() and (n[L==15]==J+1).all() and (L==0).any() and (L==15).any()
assert (A['reason']=='').all()
record('accounting',n.size,'strict actual N, first rejection and full acceptance through depth 15, clocks check')
# Boundary test: use supplied N rather than forcing the +1 identity for EOS.
k=np.array([1,14,15]);end=np.array([2,15,15]);caps=np.array([1,14,15])
yc=np.minimum(J+1,caps[:,None]);assert not (pick(yc,end)-pick(yc,k)).any()
ok=(k[:,None]+DS<=15)
assert choose(np.ones((3,3)),ok).tolist()==[1,1,0]
assert choose(np.zeros((3,3)),ok).sum()==0
assert take(np.ones((3,3)),np.zeros(3,int)).sum()==0
record('boundary unit checks',3,'synthetic EOS cap for accounting only, tie->stop, no action above 15')
# A tiny exhaustive cross-check on measured rows.
for g in glist:
 idx=ii[V3&(G==g)][:3];q=oracle(n[idx],t[idx],np.ones((3,15),bool))
 check=max(rate(pick(n[idx],a),pick(t[idx],a)) for a in map(np.array,product(range(1,16),repeat=3)))
 assert abs(rate(pick(n[idx],q+1),pick(t[idx],q+1))-check)<1e-10
record("fractional objective",2*15**3,"exhaustive real 3-row subsets")
c=0;matches=0;affected=0;num=0;models=0;sign=0
for g in glist:
 for fold in range(4):
  bit=15^one(fold);r=stop(g,bit);idx=r['index'];m=r['actionk'];spec=books[g,fold]
  heads=read(D/f'{g}-{fold}-logit.json');fmt='F1' if g=='speed8' else 'F12'
  hidden=np.where(J[None,:,None]<=m[:,None,None],X[idx],np.nan)
  for j in range(1,15):
   x=v.features(v.tensor(hidden[:,:j]),None,fmt,None)
   pos=m>=j
   h=v.survival(v.apply(v.bind(heads[str(j)],'cpu'),x),'logit')
   assert np.allclose(h.numpy()[pos],B['P'][idx[pos],j-1],atol=2e-6,rtol=0)
   dec=v.policy(h[pos],j,spec,v.entry(spec,j)).numpy()
   assert np.array_equal(dec,r['act'][pos,j]);c+=pos.sum()
  for rep in (3,0,1,2):
   z=build(g,r,bit,fitclock(rep),valclock(rep));i=z['i'];s=view(r,m<15)
   feat=inputs(hidden[m<15],z['m'],ctx[i],s,z['feat'][3][:,-18:-3],z['dt'],A['hist'][i])
   for a,b in zip(feat,z['feat']):assert np.array_equal(a,b) and np.isfinite(a).all()
   # For inference expose no future clock, acceptance count, target outcome or labels.
   clean={a:z[a] for a in ['p','stage','legal','m','dt','rho','dt5']};clean['feat']=feat
   f=R/'models'/f'{g}-{rep}-{fold}'
   with f.with_suffix('.pkl').open('rb') as fd:par=pickle.load(fd)
   p=load(f.with_suffix('.npz'));sel=par['selection']
   assert np.array_equal(p['idx'],i) and np.array_equal(par['test_idx'],i)
   for key in ['train_idx','v4_train_idx']:
    assert not set(K[i])&set(K[par[key]])
   assert all(not b&one(fold) and not b&one(v0) and v0!=fold for b,v0,*_ in sel['inner'])
   def verify(name,a,scores):
    global matches,models
    assert np.array_equal(p[name][:,0],a),name
    if scores is not None:assert np.allclose(p[name][:,1:4][z['legal']],scores[z['legal']],atol=1e-9)
    matches+=len(a);models+=1
   for typ,cal in par['calibrators'].items():
    pr0=applycal(clean['p'],clean['stage'],cal);assert np.array_equal(pr0,par['survival_'+typ])
    val=expected(pr0,z['m'])-z['rho']*z['dt']
    verify('cal_'+typ,choose(val,z['legal']),val)
    if typ==sel['cal']:verify('M1',choose(val,z['legal']),val)
    if typ=='raw':
     verify('M0',choose(val,z['legal']),val)
     for j,rho in enumerate(par['rhos']):
      e=expected(pr0,z['m'])-rho*z['dt5' if j==5 else 'dt']
      verify('C'+str(j),choose(e,z['legal']),e)
   for meth,model in par['models'].items():
    y=infer(clean,model)
    if meth=='M6':y=y[0]
    if meth=='M2':a=actionrisk(y,sel['threshold'],sel['depth_index'],z['legal']);y=None
    else:a=choose(y,z['legal'])
    verify(meth,a,y)
   num+=len(i)
   # Analytic identity for observed increments with 15 treated as right-censored.
   assert np.array_equal(expected(z['surv'],z['m']),z['dn'])
   assert np.allclose(z['label'],z['dn']-z['rho']*z['actual'])
   assert np.array_equal(p['C0'],p['M0'])
 for panel in ('V3','V4'):
  st=stack(g,panel);ix=st['index']
  for rep in ([0,1,2,3] if panel=='V3' else [3]):
   h=load(R/f'pred-{panel}-{g}-{rep}.npz');m=h['m'];assert np.array_equal(ix,h['id'])
   for key in h:
    if not key.endswith('__new') or not h[key].any():continue
    pref=key[:-3];k=h[pref+'k'];active=h[key]
    sc=active.astype(bool)
    assert np.isin(k-m,[0,1,2,4]).all() and (k<=15).all() and np.all(k[~sc]==m[~sc]) and not sc[m==15].any()
    sec=pick(valclock(rep)[ix],k)+st['actioncost']+splits[g][m,k]+active*fees[g][1]+h[pref+'fore']
    assert np.allclose(sec,h[pref+'sec'],atol=1e-12,rtol=0),pref
    assert np.allclose((sec-h['orig_sec']-active*fees[g][1]-h[pref+'fore']),pick(valclock(rep)[ix],k)-pick(valclock(rep)[ix],m)+splits[g][m,k],atol=1e-12)
    affected+=len(k)
   sign+=int(((h['stage']==1)&(h['M0__k']>m)).sum())
record('past-only V3',c,'unseen tail replaced with NaNs, observed logits, policy path checked')
record('past-only new models',matches,f'{models} replay blocks, {num} eligible row-rotations, no supervision in inference')
record('cost and legal sets',affected,'original bill once, common fees cancel, one split at most, no S3 calls')
record('survival identity',num,'actual increments equal cumulative indicators for strict rows')
write(O/'checks.csv',tests)
print(tests,'S1 price rotation changes incl aux',sign)
