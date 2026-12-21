from lib4 import *
from summarize_gpu import aggregate
from summarize7 import run
origin=Path(os.environ['NX']);p=D/'public'
def collect():
 assert read(D/'probe/closed.json')['rc']==0
 h=read('manifest.json')
 assert h['package']==sha(origin/'bundle/models.json')==read('ops/cpu.json')['sha']
 assert sha('protocol.json')==h['protocol']
 for name,stage in [('placeholder','price'),('frozen','panel')]:
  fee=[]
  for f in (origin/stage/'receipts').glob('*.json'):
   for path in read(f)['files']:
    if path.endswith('.cost'):
     for r in read(origin/path)['fees']:
      fee.append(dict(key=f.stem,band=band(md()[f.stem]),suffix=0,**r))
  assert len(fee)==2418
  table(p/(name+'.csv'),fee)
 elapsed=read(origin/'ops/gpu_done.json')
 assert all(elapsed[stage]==[864,864] for stage in ('naturalA','naturalB'))
 closed=max(read(origin/stage/'closed.json')['end'] for stage in ('naturalA','naturalB'))
 durations=[];events=[];engines={};seen=set()
 for f in paths('probe'):
  u=read(f);assert sealed('probe',f.stem)
  assert u['package']==h['package'] and u['key']==f.stem
  op=D/'probe/ops'/u['op']
  if op not in engines:
   attempt=read(op.with_suffix('.json'))
   assert attempt['rc']==0 and attempt['start']>closed
   engines[op]=verify_engine(op,'A',True)
  d=read(D/u['doc']);trace(d,engines[op]);match(d,u['key'])
  z,=[read(D/path) for path in u['files'] if path.endswith('.cost')]
  assert z['restored'] and z['key']==f.stem
  for block in ['ticks','profile']:
   for w in z[block]:
    assert sorted((w['off'],w['on']))[0]>0 and w['k']==w['m']+w['b']+w['suffix']
    rec=dict(key=f.stem,band=band(md()[f.stem]),anchor=z['anchor'],**{k:w[k] for k in ('rep','b','m','k','suffix','n','order','on','off')})
    if block=='profile':
     assert w['on_probe']['cpu_wait_us']>0 and w['off_probe']['cpu_wait_us']==0
     assert w['on_probe']['gpu_judge_us']>0 and w['off_probe']['gpu_judge_us']==0
     for side in ('off','on'):
      for name,v in w[side+'_probe'].items():rec[side+'_'+name]=v
     events.append(rec)
    else:durations.append(rec)
  seen.add(f.stem)
 assert len(seen)==31 and len(durations)==len(events)==4650
 table(p/'timing.csv',durations);table(p/'probe.csv',events)
 aggregate(p);run(p)
 shutil.copyfile('protocol.json',p/'protocol.json')
 put(p/'verified.json',dict(diagnostic_after_formal=True,heads=h['package'],prompts=len(seen),timing_pairs=len(durations),event_pairs=len(events),
  cpu_fit_cells=len(rows(p/'refits.csv')),training_gain_checks=sum(int(r['checks']) for r in rows(p/'refits.csv')),diagnostic_terms=len(rows(p/'net_check.csv'))))
 print('MATCHED',read(p/'verified.json'))
if __name__=='__main__':
 from report7 import work
 collect()
 work(p)
