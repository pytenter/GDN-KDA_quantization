"""CPU audit, independent of the aggregation and fitting entry points."""
from lib4 import *
from recompute4 import verify,eq
import numpy as np
P=D/'public';Z=D/'frozen'
def engines(stage,partial=False):
 info=read('manifest.json');role='A' if stage in ('collectA','cost','naturalA') else 'B'
 dev=info['cards'][role];locations={}
 if not partial:
  assert read(D/stage/'closed.json')['rc']==0
  assert len(paths(stage))==sum(j['stage']==stage for j in rows('jobs.csv'))
 for p in paths(stage):
  u=read(p);op=D/stage/'ops'/u['op']
  if op not in locations:
   m=read(op/'manifest.json');cfg=read(op/'graphs.json')
   assert m['visible']==dev and m['numeric']=='aligned' and m['splits']==16
   assert read(op/'physical.json')['sha']==R8SHA and read(op/'physical.json')['role']==role
   assert read(op/'sidecar.json')['raw']=={k:v[-1] for k,v in read(AZ/'results/tensor_hashes.json')[Q].items()}
   assert len(cfg['grouped'])==90 and len(cfg['states'])==15 and min(cfg['kda_captures'].values())>=18
   assert read(op/'loaded.json')['same_head'] and read(op/'loaded.json')['same_embed']
   if not partial:
    assert int((op/'exit.rc').read_text())==read(op.with_suffix('.json'))['rc']
   locations[op]=cfg['states']
  assert u['protocol']==info['protocol'] and all(sha(D/n)==v for n,v in u['files'].items())
  d=read(D/u['doc']);key=u['key']
  seq=d['ids'];assert hashlib.sha256(np.array(seq,dtype='<u4').tobytes()).hexdigest()==d['output_sha']
  assert len(seq)==u['n']==d['n']==d['decode_n']+1 and d['first_n']==1
  assert d['decode_ns']+d['ttft_ns']==d['total_ns']
  if stage!='collectA':assert d['decode_ns']==d['end_ns']-d['first_ns']>0 and d['first_ns']-d['start_ns']==d['ttft_ns']
  if stage!='collectA':assert d['end_ns']-d['start_ns']==d['total_ns']
  count=1
  for t in d['trace']['rounds']:
   k=t['k']
   assert t['graph']==locations[op][str(k)] and t['w']==t['ext_w']==t['rows']==k+1
   assert t['fold']==1 and t['ext_split']==16 and t['before']==count
   assert t['N']==min(len(seq)-count,t['L']+1) and 0<=t['L']<=k and t['logical']==t['L']+1
   count+=t['N']
  assert count==len(seq) and len(d['trace']['rounds'])==u['rounds']
  if stage!='collectB':
   ref=read(FZ/'raw/AR'/(key+'.json'))
   assert d['input_sha']==ref['input_sha'] and seq==ref['ids'] and d['finish']==ref['finish'] and d['cap']==4096
  yield u,d,op
def external(partial=False):
 train={r['key']:r for r in rows(Y/'results/extra_inputs.csv')}
 inputs=read('pre/private/extra.json');dev=md()
 assert len(train)==len(inputs)==128 and not set(train)&set(dev)
 count=0;data={};discarded=0
 for u,d,o in engines('collectB',partial):
  k=u['key'];count+=1
  assert d['input_sha']==ids(inputs[k])==train[k]['ling_sha256'] and train[k]['role']=='train'
  assert d['n']<=d['cap']==192
  for t in d['trace']['rounds']:
   a=t['before'];y=d['ids'];assert t['before0']==a and t['candidate'][0]==y[a-1]
   assert len(t['state'])==64 and len(t['prob'])==t['k']==15 and all(0<=p<=1 for p in t['prob'])
   assert t['pred'][:t['N']]==y[a:a+t['N']]
   L=sum(np.cumprod(np.array(t['pred'][:15])==t['candidate'][1:]))
   assert L==t['L']
   if a+16>len(y):discarded+=1;continue
   assert (k,a) not in data
   data[k,a]=dict(key=k,anchor=a,state=t['state'],prob=t['prob'],L=int(L),labels=[int(L>=j) for j in range(1,16)])
 return data,dict(prompts=count,kept=len(data),omitted=discarded)
def fixed(partial=False):
 history=labels();x=read(AZ/'private/inputs.json')
 data={};check=Counter()
 for u,d,op in engines('collectA',partial):
  k=u['key']
  for (key,a),z in history.items():
   if key!=k:continue
   p=op/f'{k}-{a}';s=read(str(p)+'-15.seal');v=read(str(p)+'.inc');ok=read(str(p)+'.ok')
   assert ids(x[k]+d['ids'][:a])==z['prefix_sha']==s['prefix_sha'] and v['chain']==ids(s['ids'])==z['candidate_sha']
   target=d['ids'][a:a+15];L=int(np.cumprod(np.array(target)==s['ids']).sum())
   assert ok['restored'] and v['L']==L==int(z['L15']) and v['labels']==[int(i<L) for i in range(15)]
   assert len(v['prob'])==15 and all(0<=q<=1 for q in v['prob']) and v['ref']['rel_l2']<1e-4
   check['anchors']+=1;check['full']+=int(ok['full'])
   for j in ([1,3,5,15] if ok['full'] else [15]):
    n=min(j,L)+1;h=read(str(p)+f'-{j}.check')
    assert h['emitted']==d['ids'][a:a+n] and h['accepted']==n-1 and h['proposal_sha']==ids(s['ids'][:j])
    assert h['graph']['w']==j+1 and h['graph']['ext_split']==16
    check['reject_first' if n==1 else 'all' if n==j+1 else 'reject_middle']+=1
   data[k,a]=v
 return data,dict(check)
def audit_freeze():
 a,checks=fixed();e,covered=external()
 assert len(a)==246 and covered['prompts']==128
 dev=md();old=read(Y/'results/models.json');models=read(Z/'models.json')
 oof=rows(P/'oof.csv');ao=read(Z/'panel.json');eo=read(Z/'train.json')
 assert len(a)==len(ao) and len(e)==len(eo) and all(e[r['key'],r['anchor']]==r for r in eo)
 assert len(oof)==984 and read(Z/'ready.json')['model']==sha(Z/'models.json')
 for r in ao:
  v=a[r['key'],r['anchor']]
  assert r['ns']==[v['timing'][str(j)] for j in range(1,16)] and v['prob']==r['prob'] and v['L']==r['L']
  assert int(dev[r['key']]['fold'])==r['fold'] and band(dev[r['key']])==r['band']
 def reflect(M,x,m):
  z=M['heads'][str(m)];mu,sd,w,b=[np.array(z[t],'f') for t in ('mean','std','w','b')]
  logits=(np.clip((x[:m]-mu)/sd,-12,12)@w+b)
  return np.minimum.accumulate(1/(1+np.exp(-np.clip(logits,-40,40))))
 tab=rows(P/'T3.csv')
 ps=defaultdict(list)
 for r in oof:
  f=r['fold'];v=a[r['key'],int(r['anchor'])];M=models[r['method']][f];b=r['band']
  x=np.array(v['prob'],'f');fees=np.array(M['cost'][b]['charge'],'f')
  actions=[]
  for m in range(1,15):
   s=reflect(M,x,m)
   ps[r['method'],b,m].append((s,v['L']))
   if actions and actions[-1][2]>0:continue
   j=m+int(np.argmax((1+s.cumsum()-fees)[m-1:]))
   actions.append([m,j,m+1 if j<=m+1 else -1])
  assert actions==json.loads(r['actions'])
 for r in tab:
  j=int(r['j']);arr=ps[r['method'],r['band'],int(r['m'])]
  y=np.array([L>=j for t,L in arr],int);x=np.array([float(t[j-1]) for t,L in arr]);u=np.clip(x,1e-7,1-1e-7)
  assert np.float32(r['freq'])==np.float32(np.mean(y))
  eq(r['pred'],np.mean(x));eq(r['Brier'],np.mean((u-y)**2))
  eq(r['BCE'],-np.mean(np.log(np.where(y,u,1-u))))
  if y.min()!=y.max():
   diff=u[y==1,None]-u[y==0]
   eq(r['AUROC'],np.mean((diff>0)+.5*(diff==0)))
  else:assert r['AUROC']==''
 for f in map(str,range(4)):
  M=[models['C'+str(i)][f] for i in range(4)]
  assert M[0]['heads']==M[2]['heads']==old[f]['heads'] and M[1]['heads']==M[3]['heads']
  assert M[0]['cost']==M[1]['cost']==old[f]['cost'] and M[2]['cost']==M[3]['cost']
  train=[t for t in ao if str(t['fold'])!=f]
  for model in M:
   assert sorted(model['test'])==sorted(k for k in dev if dev[k]['fold']==f)
   assert set(model['train'])=={v['key'] for v in train} and set(model['external'])=={k for k,t in e}
   assert not set(model['test'])&set(model['train']+model['external'])
  x=np.asarray([t['prob'] for t in train+eo],'f')
  for m in range(1,15):
   head=M[1]['heads'][str(m)]
   assert np.allclose(x[:,:m].mean(0,dtype=np.float64),head['mean'],atol=1e-5) and np.allclose(x[:,:m].std(0,dtype=np.float64),head['std'],atol=1e-5)
  for b in ('8K','32K'):
   w=[r for r in train if r['band']==b];ns=np.array([r['ns'] for r in w]);t=ns.sum((0,2))*1e-9/(len(w)*3)
   ks=np.arange(1,16);speed=np.mean([1+np.minimum(r['L'],ks) for r in w],0)/t
   slope=(t@(ks-8))/((ks-8)@(ks-8));line=t.mean()+slope*(ks-8)
   cost=M[3]['cost'][b];eq(cost['rho'],speed.max())
   assert np.allclose(line*speed.max(),cost['charge'],rtol=1e-10)
   z=next(r for r in rows(P/'T4.csv') if r['price']=='R8' and r['band']==b and r['fold']==f)
   eq(z['ref_k'],1+np.argmax(speed));eq(z['rmse_fit_ms'],np.mean((line-t)**2)**.5*1e3)
 return dict(**checks,training=covered,**verify(P,False))
def verify_all():
 assert sha(WT)==R8SHA and sha(Y/'results/models.json')==OLD
 assert all(sha(k)==v for k,v in read('manifest.json')['inputs'].items())
 assert sha('jobs.csv')==read('manifest.json')['jobs'] and sha('protocol.json')==read('manifest.json')['protocol']
 freeze=audit_freeze()
 cost=0
 for u,d,op in engines('cost'):
  key=u['key'];p=read(D/'collectA/receipts'/f'{key}.json')
  for f in op.glob(key+'-*.cost'):
   z=read(f);a=z['anchor']
   inc=read(D/'collectA/ops'/p['op']/f'{key}-{a}.inc')
   chain=read(D/'collectA/ops'/p['op']/f'{key}-{a}-15.seal')['ids']
   assert z['seed']==inc['seed'] and z['restored']
   for tag,j in z['variants'].items():
    v=j['live'];k=v['k']
    assert v['chain']==ids(chain[:k]) and v['n']==min(k,inc['L'])+1
    assert all(v[field]==j['preset'][field] for field in ('chain','score_sha','n','raw_hash','state','target_kv','draft_kv','conv','next_seed'))
    assert len(v['parts'])==len(v['actions'])==k-1
    cost+=1
 assert cost==984
 idx={int(r['seq']):r for r in rows(P/'requests.csv')}
 for c,n in [('A',576),('B',288)]:
  count=0
  for u,d,o in engines('natural'+c):
   r=idx[u['seq']];count+=1
   assert all(str(d[k])==r[k] for k in ('n','input_sha','output_sha','decode_ns','total_ns','first_n','ttft_ns'))
   assert d['finish']['type']==r['stop'] and r['method']==u['method']
   assert d['trace']==read(o/('trace-'+d['rid']+'.json'))
   assert u['model']==read(Z/'ready.json')['model']
  assert count==n
 res=dict(ok=True,raw=freeze,**verify(P),cost=cost,source_run=D.name,model=sha(Z/'models.json'),prompt_count=32,private_receipts=True)
 if '--write' in sys.argv or not (P/'verification.json').exists():
  put(P/'verification.json',res)
  atom(P/'CHECKSUMS.sha256',''.join(sha(x)+'  '+x.name+'\n' for x in sorted(P.iterdir()) if x.is_file() and x.name!='CHECKSUMS.sha256'))
 else:
  assert res==read(P/'verification.json')
  for line in (P/'CHECKSUMS.sha256').read_text().splitlines():
   h,f=line.split('  ',1);assert h==sha(P/f)
 print('VERIFIED',res)
if __name__=='__main__':verify_all()
