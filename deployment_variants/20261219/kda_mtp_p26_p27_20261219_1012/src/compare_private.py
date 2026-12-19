"""Private re-audit from scratch, not from the existing flat tables."""
import csv,json,sys,gzip,hashlib,array,os
from pathlib import Path
from collections import Counter
def h(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(d):
 jobs=list(csv.DictReader(open(d/'frozen/online.csv')))
 assert len(jobs)==512 and len(set(x['job_id'] for x in jobs))==512
 split=read(d/"frozen/winner.json")["new"];sig=read(d/'frozen/gate.json')['signature']
 baseline={};trace={}
 for j in jobs:
  arm=j['arm'];key=j['key']
  p=d/'raw'/('r'+j['repeat']+'-'+key+'-'+arm+'.json')
  assert h(p.read_bytes())==read(p.with_suffix('.sha'))['sha']
  x=read(p)
  assert x['job']==j and x['signature']==sig
  assert x['output_sha']==h(array.array('I',x['ids']).tobytes())
  if key not in baseline:baseline[key]=(x['ids'],x['finish'],x['input_sha'])
  assert (x['ids'],x['finish'],x['input_sha'])==baseline[key]
  if arm=='B03' and j['repeat']=='1':trace[key]=x['trace']['rounds']
  if j['k']=='0':assert x['n']-1==x['trace']['graph']
  else:
   pos=1
   for v in x['trace']['rounds']:
    assert v['before']==pos and v['ext_w']==int(j['k'])+1 and v['ext_split']==(0 if j['route']=='old' else split)
    pos+=v['N']
   assert pos==x['n']
 n=b=feats=eligible=0
 for key,t in trace.items():
  refs=baseline[key][0]
  rec=[p for p in (d/'ops').glob('*/'+key+'.validated.json') if read(p)['signature']==sig]
  p,=rec
  for filename,digest in read(p)['files'].items():assert h((p.parent/filename).read_bytes())==digest
  baseline_run=read(p.parent/(read(p)['receipt']+'.json'))
  assert baseline_run['ids']==refs
  expected=[(x['before'],x['L'],x['N']) for x in t]
  assert [(x['before'],x['L'],x['N']) for x in baseline_run['trace']['rounds']]==expected
  anchors={next((x['before'] for x in t if x['before']>=a),None) for a in [0,32,64,128,256,512,1024,2048]}
  anchors|={t[((2*j+1)*len(t))//16]['before'] for j in range(8)}
  anchors.discard(None)
  for ix in anchors:
   z=read(p.parent/(key+'.'+str(ix)+'.snapshot.json'))
   assert z['pass_restore'] and z['anchor']==ix;n+=1
   entries=z['branches'];u=[r for r in entries if r['kind']=='wall']
   assert len(u)==len({(x['k'],x['repeat']) for x in u})==45
   assert entries[0]['score_sha']==entries[-1]['score_sha']
   for x in entries:
    emitted=x['raw'][:4096-ix]
    if 156895 in emitted:emitted=emitted[:emitted.index(156895)+1]
    assert emitted==refs[ix:ix+len(emitted)] and len(emitted)==x['N']
    if x['kind']=='features':
     assert len(x['argmax_equal'])==15 and all(x['argmax_equal']);feats+=15
    if x['kind']=='wall':b+=1
   if len(refs)-ix>16 and all(r['N']==r['logical'] for r in entries):eligible+=45
 return dict(formal=len(jobs),starts=n,wall=b,eligible=eligible,features=feats,keys=len(trace))
if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1]))))
