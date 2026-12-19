"""Serial, fail-closed gate, no duplicate job ids and no hidden retries."""
import itertools,json,csv,time,subprocess,sys,os,hashlib,fcntl
from pathlib import Path
from runner import read,put,rows,h
from queuecheck import valid,lockid
def run(block,mode,args):
 tag=time.strftime('auto-%m%d-%H%M%S-')+block+'-'+mode
 cmd=['bash','src/single.sh',tag,block,mode,*list(map(str,args))]
 print(time.ctime(),cmd,flush=True)
 r=subprocess.run(cmd)
 if r.returncode or not Path('ops/'+tag+'/exit.rc').exists() or Path('ops/'+tag+'/exit.rc').read_text().strip()!='0':raise RuntimeError((tag,r.returncode))
 return tag
def specqual(d,ar):
 f=Path('ops')/d;ref=Path('ops')/ar
 assert (f/'exit.rc').read_text().strip()==(ref/'exit.rc').read_text().strip()=='0'
 g=read(f/'graphs.json');assert len(g['states'])==len(set(g['states'].values()))==15 and len(g['grouped'])==90
 n=0
 for p in ref.glob('p2:*:0:*.json'):
  x=read(p)
  tests=list(f.glob('p2:'+p.name.split(':')[1]+':*:'+('long' if x['cap']==4096 else 'test*')+'.json'))
  assert len(tests)==(1 if x['cap']==4096 else 17)
  for t in tests:
   y=read(t);n+=1
   assert x['ids']==y['ids'] and x['finish']==y['finish'] and x['input_sha']==y['input_sha'],(t,x['n'],y['n'])
   ks=t.name.split(':')[2].split('-')
   for i,z in enumerate(y['trace']['rounds']):
    assert z['fold']==1 and int(ks[i%len(ks)])==z['k'] and z['rows']==z['w']==z['k']+1
 assert n==86
def check_audit(audit):
 f=Path('ops')/audit
 assert (f/'exit.rc').read_text().strip()=='0'
 z=[read(p) for p in f.glob('*.snapshot.json')]
 assert len({q['key'] for q in z})==5
 for q in z:
  assert q['pass_restore'] and q['history_aligned'] and q['ar_match']
  assert q['ar_n'] and q['ar_scores']['neq']==0
  if q['turn']==0:
   assert q['all']['logical']==16
   assert all(all(x['invariance'].values()) for x in q['branches'] if 'invariance'in x)
  tests=[x for x in q['branches'] if 'delta' in x]
  assert len(tests)==15
  for v in tests:
   assert v['delta']['neq']==0 and v['argmax_match'] and v['independent']['rel_l2']<1e-4
   if 'same_post' in v:assert v['same_post']['state']
def gate(audit,tags):
 check_audit(audit);specqual(tags['B'],tags['A1'])
 for b,d in tags.items():
  f=Path('ops')/d
  assert (f/'exit.rc').read_text().strip()=='0'
  assert read(f/'manifest.json')['block']==b
  assert read(f/'manifest.json')['mode']=='qual'
  assert len(list(f.glob('p2:*.json')))==(86 if b=='B' else 6)
  for line in (f/'source.sha').read_text().splitlines():
   dig,name=line.split()
   if name.split('/')[-1] in ('runner.py','worker.py','numeric.py','numeric_mla.py','grouped.py','evidence.py','execution.py','single.sh','queuecheck.py'):assert h(Path(name).read_bytes())==dig,name
  if b=='N3T':
   for p in f.glob('p2:*.json'):
    key=p.name.split(':')[1];x=read(p)
    y=read(Path('ops')/tags['A1']/p.name.replace(':3:',':0:'))
    assert x['ids']==y['ids'] and x['finish']==y['finish']
 put('frozen/gate.json',dict(audit=audit,qual=tags,signature=lockid(),issued=time.time()))
def formal():
 sig=lockid();assert read('frozen/gate.json')['signature']==sig
 jobs=rows('frozen/online.csv')
 assert len(jobs)==1152 and read('frozen/protocol.json')['queue_sha']==h(Path('frozen/online.csv').read_bytes())
 for b,seq in itertools.groupby(jobs,key=lambda j:j['block']):
  batch=list(seq)
  for j in batch:
   if valid(j,sig):continue
   d=Path('raw')/('r'+j['repeat']+'-'+j['key']+'-'+j['method']+'.json')
   if d.exists():raise RuntimeError('incomplete SHA receipt, preserve '+str(d))
  if not all(valid(j,sig) for j in batch):
   run(b,'formal',[batch[0]['seq'],int(batch[-1]['seq'])+1]);time.sleep(3)
  for j in batch:
   assert valid(j,sig)
   if b not in ('B','A1'):continue
   prefix=Path('raw')/('r'+j['repeat']+'-'+j['key'])
   a=Path(str(prefix)+'-A1.json')
   if a.exists():
    ref=read(a)
    for f in prefix.parent.glob(prefix.name+'-B*.json'):
     y=read(f)
     if ref['ids']!=y['ids'] or ref['finish']!=y['finish']:
      pos=next((i for i,(u,v) in enumerate(zip(ref['ids'],y['ids'])) if u!=v),min(ref['n'],y['n']))
      put('ops/divergence-'+f.name,dict(pos=pos+1,a1=ref['ids'][pos:pos+1],b=y['ids'][pos:pos+1]))
      raise RuntimeError(('divergence',f,pos+1))
 put('ops/formal-complete.json',dict(signature=sig,requests=1152))
def forks():
 assert read('ops/formal-complete.json')['signature']==lockid()
 plan=rows('frozen/panel.csv');pending=[]
 for r in plan:
  ok=False
  for p in Path('ops').glob('*/'+r['key']+'.validated.json'):
   if read(p).get('signature')==lockid() and read(p).get('key')==r['key']:
    assert all(h((p.parent/n).read_bytes())==s for n,s in read(p)['files'].items());ok=True
  if not ok:pending.append(r['key'])
 if pending:run('B','fork',pending)
def main():
 fd=open('ops/supervisor.lock','w');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if sys.argv[1]=='complete':
  cfg=read(sys.argv[2]);tags=cfg['tags']
  check_audit(cfg['audit'])
  for b in cfg['order']:
   if b not in tags:
    tags[b]=run(b,'qual',[]);put(sys.argv[2],cfg);time.sleep(3)
  gate(cfg['audit'],tags)
 if sys.argv[1] in ('complete','formal','all'):formal()
 if sys.argv[1] in ('complete','fork','all'):forks()
if __name__=='__main__':main()
