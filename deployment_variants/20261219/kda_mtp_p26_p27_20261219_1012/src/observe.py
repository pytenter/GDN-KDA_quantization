"""Print current counts and the last short progress marker. CPU only, no mutation."""
from pathlib import Path
import csv,sys,json,time,datetime,statistics
def rd(p):return json.loads(Path(p).read_bytes())
def main():
 t=time.time()
 def wall(x):return datetime.datetime.fromtimestamp(x,datetime.timezone(datetime.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
 ds=sorted(Path('ops').glob('*/engine.log'),key=lambda p:p.stat().st_mtime)
 d=ds[-1].parent
 rounds=sum(1 for p in Path('raw').glob('*.sha'))
 forks=list(Path('ops').glob('*/*.validated.json'))
 print(wall(t),d.name,'micro',len(list(Path('ops').glob('*/*.micro.json'))),'panel',rounds,'fork',len(forks),'extra',len(list(Path('extra').glob('*.sha'))))
 last=ds[-1].read_bytes()[-500000:].decode(errors='replace').splitlines()
 print([x[:170] for x in last if x.startswith(('END p2:','BEGIN p2:','P2 CAPTURE','P2 READY','AssertionError','RuntimeError'))][-1:])
 print('age',round(t-max(i.stat().st_mtime for i in d.iterdir())),'exit',(d/'exit.rc').read_text().strip() if (d/'exit.rc').exists() else 'running')
 controls=sorted(Path('ops').glob('*.control'),key=lambda p:p.stat().st_mtime)
 if controls:
  f=controls[-1];rc=f.with_suffix('.rc')
  if rc.exists():print('controller',rc.read_text().strip(),f.read_text()[-240:])
  v=f.with_suffix('.system.jsonl')
  if v.exists() and v.stat().st_size:print('device',rdline(v)['device'])
 if not rounds:return
 jobs=list(csv.DictReader(open('frozen/online.csv')))
 stats={}
 for p in Path('raw').glob('*.sha'):
  r=rd(p.with_suffix('.json'));j=r['job'];k=j['arm'],j['key']
  stats.setdefault(k,[]).append([r['total_ns']/1e9,r['n'],r['input_len'],r['decode_ns']/1e9,r['decode_n']])
 if rounds==512:return
 estimate=0;prev=None
 for j in jobs[rounds:]:
  if prev!=j['route']:estimate+=45 if j['route']=='ar' else 91
  prev=j['route'];arm=j['arm'];key=j['key'];long='speed32' in key
  if (arm,key) in stats:estimate+=statistics.mean(r[0] for r in stats[arm,key]);continue
  ref=rd(Path('private/reference')/(key+'.json'))
  others=[r for (a,q),v in stats.items() if a==arm and long==('speed32' in q) for r in v]
  if others:
   rate=sum(x[4] for x in others)/sum(x[3] for x in others)
   pre=statistics.mean(x[0]-x[3] for x in others)
  else:
   rate=ref['decode_n']*1e9/ref['decode_ns']
   pre=ref['ttft_ns']/1e9
  estimate+=pre+(ref['n']-1)/rate
 print('estimated end of natural panel only',wall(t+estimate),'remaining_minutes',round(estimate/60))
def rdline(p):return json.loads(p.read_text().splitlines()[-1])
if __name__=='__main__':main()
