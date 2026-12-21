"""Readbacks and timing are from the real execution. No A1 tokens used by generation."""
from math4 import *
from runner import dest
def check_live(d,key,method,meta):
 first=d['trace']['rounds'][0]
 assert first['group']==method
 expected='C' if method in S else 'Q' if method=='Segmented3' else None
 assert first['controller']==expected
 if expected=='C':assert first['bound']==[key,method,meta[key]['fold'],band(meta[key])]
 else:assert first['preset']==(3 if expected=='Q' else None)
 for r in d['trace']['rounds']:
  assert r['draft']==1 and r['extend']==1
  if expected=='C':
   assert len(r['actions'])==r['k']-1>0
   for j,(m,b,v) in enumerate(r['actions'],1):
    assert j==m and m<=b<=15
    assert (v==-1 and b>=m+2 and j<r['k']-1) or (v==r['k']==m+1 and b<=m+1)
   if method=='C0':assert r['k']==2
  else:
   assert not r.get('actions') and r['k']==3 and ('actions' in r)==(method=='Segmented3')
def check_cost(key,d,inputs,ref,model,mm,g):
 p=read(D/'collectA/receipts'/(key+'.json'))
 op=D/'collectA/ops'/p['op']
 prior=read(D/p['doc'])
 assert [(r['before'],r['k'],r['N']) for r in prior['trace']['rounds']]==[(r['before'],r['k'],r['N']) for r in d['trace']['rounds']]
 files=[]
 sec=mm[key];b=band(sec);fold=sec['fold']
 for (q,a),label in labels().items():
  if q!=key:continue
  f=dest/f'{key}-{a}.cost';z=read(f);files.append(f)
  seed=read(op/f'{key}-{a}.inc')
  chain=read(op/f'{key}-{a}-15.seal')['ids']
  assert z['prefix_sha']==label['prefix_sha']==ids(inputs[key]+d['ids'][:a])
  assert z['seed']==seed['seed'] and z['restored'] and len(z['wall'])==36
  assert z['fixed']['chain']==ids(chain[:3])
  assert z['fixed']['L']==min(3,seed['L'])
  for tag in S:
   v=z['variants'][tag]['live'];row=ref[key,a,tag]
   assert v['bound']==[key,tag,fold,b]
   assert v['chain']==ids(chain[:v['k']]) and v['L']==min(v['k'],seed['L'])
   assert max(abs(x-y) for x,y in zip(v['seen'],seed['prob']))<1e-5
   assert v['actions']==json.loads(row['actions']) and v['k']==int(row['k'])
   assert actions(v['seen'],model[tag][fold],b)==(v['k'],v['actions'])
   assert len(v['parts'])==v['k']-1
   for step in ['fixed','live','preset']:
    x=[i for i in z['wall'] if i['method']==tag and i['step']==step]
    t=z['fixed'] if step=='fixed' else v
    assert sorted(w['rep'] for w in x)==[1,2,3]
    assert all(w['wall_ns']>0 and w['raw_hash']==t['raw_hash'] and w['k']==t['k'] and w['graph']==g[str(t['k'])] for w in x)
 return files
def run_all(stage,todo,g,run,inputs,meta):
 m=md();spec=read(D/'frozen/ready.json');f=D/'frozen/models.json'
 assert spec['model']==sha(f) and spec['decisions']==sha(D/'public/oof.csv')
 model=read(f)
 ref={(r['key'],int(r['anchor']),r['method']):r for r in rows(D/'public/oof.csv')}
 assert len(ref)==984
 warm=min(m,key=lambda k:len(inputs[k]))
 for k in range(1,16):
  d=run(warm,str(k),'heat',24);trace(d,g)
  assert all(r['k']==k for r in d['trace']['rounds'])
  if k>=2:
   x=run(warm,'warmseg',f'w{k}',24);trace(x,g)
   assert x['ids']==d['ids'] and all(r['k']==k for r in x['trace']['rounds'])
 methods=['Native3','Segmented3',*S] if stage!='naturalB' else ['Native3','Segmented3','C3']
 for t in methods:
  d=run(warm,t,'heat',48);trace(d,g);check_live(d,warm,t,m)
  assert d['ids']==read(FZ/'raw/AR'/(warm+'.json'))['ids'][:48]
 for l,key in enumerate([max([k for k in m if band(m[k])==b],key=lambda k:len(inputs[k])) for b in BANDS]):
  d=run(key,'C3','long'+str(l),48);trace(d,g);check_live(d,key,'C3',m)
 put(dest/'hot.json',dict(frozen=spec['model'],depths=list(range(1,16)),methods=methods,end=time.time()))
 for i,j in enumerate(todo):
  key=j['key'];name=j['method'];rep=int(j['rep'])
  unit=key if stage=='cost' else f'{key}-{name}-{rep}'
  if sealed(stage,unit):continue
  d=run(key,'probe' if stage=='cost' else name,f'r{rep}',4096)
  trace(d,g);match(d,key)
  if stage=='cost':files=check_cost(key,d,inputs,ref,model,m,g)
  else:check_live(d,key,name,m);files=[]
  path=dest/(d['rid']+'.json')
  seal(stage,unit,dest,[path,dest/('trace-'+d['rid']+'.json'),*files],key=key,method=name,rep=rep,model=spec['model'],doc=str(path.relative_to(D)),n=d['n'],rounds=len(d['trace']['rounds']),seq=int(j['seq']))
  print('P4 SEALED',stage,i+1,unit,round(d['decode_n']*1e9/d['decode_ns'],3),flush=True)
