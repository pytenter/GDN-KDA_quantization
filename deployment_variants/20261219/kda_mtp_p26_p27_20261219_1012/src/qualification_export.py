"""Private, self-contained recomputation of the P2.7 gate."""
from tables import *
def export(base):
 gate=read(base/'frozen/gate.json');ref=base/'ops'/gate['tags']['ar'];out=[];deps=[];methods={}
 for name,tag in gate['tags'].items():
  p=base/'ops'/tag
  assert int((p/'exit.rc').read_text())==0
  doc=read(p/'manifest.json')
  state=read(p/'state.json')
  records=read(p/'loaded.json')
  live={k:x['sha256'] for k,x in records['sources'].items() if k.startswith('sglang.')}
  methods[name]=live
  deps.append(dict(adapter=name,imports=len(live),sha256=hashlib.sha256(json.dumps(live,sort_keys=True).encode()).hexdigest(),state=state['buffers']['temporal']['dtype'],layers=state['buffers']['temporal']['shape'][0],weights=records['dtype'],activated_splits=doc['splits'],ring=state['cache_len'] if name!='ar' else None,commit_fold=state['fold_on_commit'],tag=tag,backend=doc['sglang'],compute=doc['gpu'],source=sha(p/'source.sha')))
  for f in sorted(p.glob('p2:*.json')):
   r=read(f);_,key,k,label=r['rid'].split(':')
   a=read(ref/f"p2:{key}:0:{'long' if label=='long' else 'test'}.json")
   assert all(r[t]==a[t] for t in ('ids','finish','output_sha','n','input_sha'))
   v=r['trace']['rounds']
   if name!='ar':
    assert all(i['ext_w']==i['w']==i['k']+1 and i['ext_split']==doc['splits'] and i['fold']==i['extend']==1 for i in v)
   else:assert v==r['n']-1==r['trace']['graph']
   out.append(dict(key=key,adapter=name,k=k,case=label,n=r['n'],finish=r['finish']['type'],rounds=v if name=='ar' else len(v),equal=1,signature=gate['signature'],input_sha=r['input_sha'],output_sha=r['output_sha'],receipt=sha(f)))
 assert len(out)==178 and methods['old']==methods['new']
 write('qualifications.csv',out);write('versions.csv',deps)
 jsonfile('runtime_fingerprint.json',methods['new'])
if __name__=='__main__':export(Path(sys.argv[1]))
