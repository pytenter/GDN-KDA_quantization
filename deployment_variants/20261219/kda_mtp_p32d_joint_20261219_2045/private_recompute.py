"""Second, independent pass over the private seals. No model or runner imports."""
import sys,hashlib,csv,json,tarfile,array,math,gzip
from collections import defaultdict,Counter
from pathlib import Path
def data(path):return json.loads(Path(path).read_bytes())
def digest(x):return hashlib.sha256(x).hexdigest()
def ids(x):return digest(array.array('I',x).tobytes())
def fingerprint(path):return digest(Path(path).read_bytes())
def match(x,y):
 assert x==y,(str(x)[:32],str(y)[:32])
def audit(phase):
 band='8K' if phase=='8K' else '32K'
 methods=['DF0','OF1','P2','Joint']
 replay=phase=='replay'
 ctrl=data('frozen/short.json')
 rows={x['key']:x for x in csv.DictReader(open('results/inputs.csv')) if x['group']=='speed'+band[:-1]}
 out=Path('results')
 assert len(rows)==16
 logs=Counter();totals=defaultdict(Counter);seen=set();exits=[]
 inputs=data('private/inputs.json')
 assert len(inputs)==32
 reqs=0;branches=0
 for seal in sorted(Path('raw').glob('opt-*.sha' if replay else 'closed-*.sha')):
  path=seal.with_suffix('.json')
  x=data(path)
  key=x['rid'].split(':')[1]
  if key not in rows:continue
  assert x['rid'].startswith('p2:'+key+':Q:')
  rec=data(seal)
  match(rec['sha'],fingerprint(path))
  tag=rec['dir'] if replay else rec['job']
  dest=Path('ops')/tag
  if not logs[tag]:
   with tarfile.open(dest/'source.tgz') as archive:
    for line in Path('source.sha').read_text().splitlines():
     code,name=line.split()
     match(digest(archive.extractfile(name).read()),code)
   assert all(u['split']==16 and u['causal'] and u['mla'] for u in data(dest/'draft-route.json')['captures'].values())
   assert data(dest/'state.json')['cache_len']==32
   exits.append(dict(job=tag,exit=int((dest/'exit.rc').read_text()),owner=int(dest.with_suffix('.rc').read_text()),archive=fingerprint(dest/'source.tgz'),log=fingerprint(dest/'engine.log')))
  logs[tag]+=1
  ref=data('private/reference/r1-'+key+'-A1.json')
  assert x['ids']==ref['ids'] and x['finish']==ref['finish']
  match(ids(x['ids']),x['output_sha']);match(ids(inputs[key]),x['input_sha'])
  match(ref['input_sha'],rows[key]['ling_sha256']);match(ref['input_sha'],x['input_sha'])
  pos=x['first_n'];assert pos==1
  rs=x['trace']['rounds']
  for j,r in enumerate(rs):
   k=r['k']
   match(r['before'],pos)
   assert k+1==r['w']==r['target_launch']==r['ext_w'] and r['ext_split']==16
   assert r['fold']==r['extend']==r['draft']==1
   assert r['N']==min(len(x['ids'])-pos,r['L']+1) and 0<=r['L']<=k
   pos+=r['N']
  match(pos,len(x['ids']));reqs+=1
  if replay:
   for i,h in rec['receipts'].items():
    z=dest/(seal.stem+'-'+i+'.json')
    match(fingerprint(z),h)
    a=data(z);q=ids(inputs[key]+ref['ids'][:int(i)])
    match(a['prefix_sha'],q)
    assert a['ok'] and int(i)==rs[a['turn']]['before']
    for v in a['branches']:
     if v['kind']!='wall':continue
     assert pos-int(i)>4
     item=q,v['policy'],v['rep']
     assert item not in seen;seen.add(item)
     assert v['n']==v['N']==v['L']+1 and v['launched']==v['k']+1
     match(ids(ref['ids'][int(i):int(i)+v['N']]),v['raw_hash'])
     totals[v['policy']].update(ns=v['wall_ns'],N=v['N'],rounds=1)
     branches+=1
  else:
   m=x['method'];assert m in methods and x['rep'] in (1,2)
   label=key,m,x['rep'];assert label not in seen;seen.add(label)
   totals[m].update(ns=x['total_ns']-x['ttft_ns'],N=pos-1,requests=1,rounds=len(rs),
                    total=x['total_ns'],all_tokens=pos,accepted=sum(r['L'] for r in rs),checks=sum(len(r['actions']) for r in rs))
 assert reqs==(16 if replay else 128)
 assert len(seen)==(2232 if replay else 128)
 assert all(v['rounds']==372 if replay else v['requests']==32 for v in totals.values())
 failures=[]
 for f in Path('ops').glob('*.rc'):
  if int(f.read_text()):
   failures.append(dict(tag=f.stem,rc=int(f.read_text()),log=fingerprint(f.with_suffix('')/'engine.log') if (f.with_suffix('')/'engine.log').exists() else None))
 doc=dict(phase=phase,requests=reqs,timings=len(seen),totals=dict(totals),jobs=exits,failures=failures)
 (out/(phase+'_independent.json')).write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
 print(phase,reqs,len(seen),[(k,round(1e9*t['N']/t['ns'],4)) for k,t in totals.items()])
if __name__=='__main__':audit(sys.argv[1])
