"""Second pass over original receipts, independent of unpack, stats and gate."""
import json,hashlib,array,tarfile,sys
from pathlib import Path
from collections import Counter,defaultdict
def rd(p):return json.loads(Path(p).read_bytes())
def sh(x):return hashlib.sha256(x).hexdigest()
def hashseq(l):return sh(array.array('I',l).tobytes())
def recheck(out):
 q=rd('private/inputs.json')
 assert len(q)==32
 jobs=[];fans=Counter();unique=set();totals=defaultdict(Counter)
 failure=[]
 for log in sorted(Path('ops').glob('*.rc')):
  f=log.with_suffix('');tag=f.name
  rc=int(log.read_text());assert int((f/'exit.rc').read_text())==rc
  status=dict(tag=tag,rc=rc,log=sh((f/'engine.log').read_bytes()),archive=sh((f/'source.tgz').read_bytes()))
  if rc:
   failure.append(dict(status,pass_exists=(f/'pass.json').exists(),plan_exists=(f/'plan.json').exists()))
   continue
  check=rd(f/'pass.json')
  assert check['ok'] and (f/'warm.json').is_file()
  with tarfile.open(f/'source.tgz') as tf:
   for s in (f/'source.sha').read_text().splitlines():
    h,src=s.split()
    assert sh(tf.extractfile(src).read())==h
  jobs.append(dict(status,requests=check['n']))
 for file in sorted(Path('raw').glob('*.json')):
  receipt=rd(file.with_suffix('.sha'));doc=rd(file)
  assert sh(file.read_bytes())==receipt['sha']
  _,key,label,tag=doc['rid'].split(':')
  assert key in q
  ar=rd('private/reference/r1-'+key+'-A1.json')
  assert ar['ids']==doc['ids'] and ar['finish']==doc['finish'] and hashseq(ar['ids'])==doc['output_sha']
  assert hashseq(q[key])==doc['input_sha']==ar['input_sha'] and len(q[key])==doc['input_len']
  seq=doc['trace']['rounds']
  pos=1
  for row in seq:
   assert row['before']==pos and row['fold']==row['extend']==1
   assert row['rows']==row['ext_w']==row['w']==row['k']+1 and row['ext_split']==16
   assert row['N']<=row['L']+1<=row['k']+1
   pos+=row['N']
  assert pos==doc['n']==len(doc['ids']) and doc['first_n']==1
  phase=file.name.split('-')[0];fans[phase]+=1
  if phase in ['natural','closed']:
   label=doc['method'];rep=doc['rep']
   ident=phase,key,label,rep;assert ident not in unique;unique.add(ident)
   if phase=='closed':
    for x in seq:
     if label=='P2':assert x['k']==2 and not x['actions']
     elif label=='DF0':assert x['actions']==[[1,x['k']-1,x['k']]]
     else:assert x['actions']==[[2,x['k']-2,x['k']]] and x['decision_at']=='O'
     assert x['target_launch']==x['k']+1
   c=totals[phase+'_'+('32K' if 'speed32' in key else '8K')+'_'+label]
   c.update(dict(N=pos-1,ns=doc['total_ns']-doc['ttft_ns'],requests=1,rounds=len(seq)))
  else:
   assert phase in ('probe','opt')
   f=Path('ops')/receipt['dir']
   for k,v in receipt['receipts'].items():
    p=f/(file.stem+'-'+k+'.json');assert sh(p.read_bytes())==v
    a=rd(p);assert a['ok'] and a['prefix_sha']==hashseq(q[key]+doc['ids'][:int(k)])
    if a['remaining']<=4:continue
    for x in a['branches']:
     if x['kind']!='wall':continue
     if phase=='opt':
      t=totals['opt_'+x['policy']]
      assert x['launched']==x['k']+1
     else:t=totals['probe_'+x['policy']+'_'+x['arm']+'_'+str(x['k'])]
     t.update(dict(N=x['N'],ns=x['wall_ns'],rounds=1))
 for x in ('OF1','OF2','P2'):
  rec=rd('frozen/decision.json')['metrics'][x];t=totals['opt_'+x]
  assert rec==[t['N'],t['ns'],t['rounds']]
 assert fans==dict(natural=128,probe=16,opt=16,closed=32*(2+len(rd('frozen/eligible.json'))))
 assert sum(x['requests'] for x in jobs)==sum(fans.values())
 out.write_text(json.dumps(dict(jobs=jobs,failed=failure,counts=fans,totals=totals,files=sum(fans.values()),unique_natural=len(unique)),indent=2,sort_keys=True)+'\n')
 print(fans,len(jobs),len(failure))
if __name__=='__main__':recheck(Path(sys.argv[1]))
