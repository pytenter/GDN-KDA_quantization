"""Low cost observation. Completed means checked data with a matching SHA sidecar."""
import os,time,json,csv,datetime,glob,hashlib,subprocess,collections
from pathlib import Path
from runner import read,put,rows,h
def stats():
 t=time.time();z=[]
 for p in sorted(Path('ops').glob('*/engine.log'),key=lambda f:f.stat().st_mtime):
  d=p.parent;rc=d/'exit.rc'
  stamp=int(rc.read_text()) if rc.exists() else None
  m=d/'manifest.json';x=read(m) if m.exists() else {}
  log=p.read_text(errors='replace').splitlines()
  fails=[l[:350] for l in log if ('Error:' in l or 'Exception:' in l or 'OutOfResources:' in l) and len(l)<1500]
  z.append(dict(tag=d.name,block=x.get('block'),mode=x.get('mode'),begin=x.get('start'),last=p.stat().st_mtime,exit=stamp,reason=fails[-1] if fails else '',n=sum(l.startswith('END p2:') for l in log),rows=sum(l.startswith('BEGIN p2:') for l in log)))
 fails=[r for r in z if r['exit'] not in (None,0)]
 Path('failures.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in fails))
 plan=rows('frozen/online.csv');panel=rows('results/inputs.csv')
 finished={d.stem for d in Path('raw').glob('*.sha') if d.with_suffix('.json').exists()}
 done=[q for q in plan if 'r'+q['repeat']+'-'+q['key']+'-'+q['method'] in finished]
 keys={x['key'] for x in done}
 cmd=['nvidia-smi','-i',os.environ['P2_GPU_UUID'],'--query-gpu=uuid,power.draw,temperature.gpu,clocks.sm,memory.used,utilization.gpu','--format=csv,noheader,nounits']
 gpu=subprocess.check_output(cmd,text=True).strip()
 with open('ops/gpu.log','a') as f:f.write(str(t)+','+gpu+'\n')
 sig=read('frozen/gate.json')['signature'] if Path('frozen/gate.json').exists() else None
 estimated={}
 if done:
  rec=[read(Path('raw')/('r'+q['repeat']+'-'+q['key']+'-'+q['method']+'.json')) for q in done]
  seen={r['job']['job_id'] for r in rec}
  groups={r['key']:(r['group'],r['entropy']) for r in panel}
  times=collections.defaultdict(list)
  for r in rec:
   key=r['job']['key'];m=r['job']['method'];b=r['job']['block']
   for k in [(groups[key],m),(groups[key],b),groups[key],b,None]:
    times[k].append(r['total_ns']/1e9)
  tail=[j for j in plan if j['job_id'] not in seen]
  sec=0
  for j in tail:
   g=groups[j['key']];m=j['method'];b=j['block']
   v=next(times[k] for k in [(g,m),(g,b),g,b,None] if times[k])
   sec+=sum(v)/len(v)
  sec+=sum(75 if j['block']=='B' else 48 for i,j in enumerate(tail) if i==0 or j['block']!=tail[i-1]['block'])
  estimated={'online_s':sec,'unique_groups_methods':len(times),'asof':t,'includes_diagnostics':False}
 d=dict(time=t,local=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(t)),gpu=gpu,completed=len(done),expected=1152,keys=len(keys),latest=z[-1] if z else None,failed=len(fails),exit_records=z,signature=sig,ETA=estimated,branches=len(list(Path('ops').glob('*/*.validated.json'))))
 put('status.json',d)
 Path('progress.md').write_text('# Ling P2\n\n'+d['local']+' CST\n\n自然请求 %d/1152，覆盖 %d/32 题，完成回放 %d 题。\n\n'%(len(done),len(keys),d['branches'])+'\n'.join('- %s 退出码 %s，收到 %s 条。'%(x['tag'],x['exit'],x['n']) for x in z)+'\n')
 return d
if __name__=='__main__':
 import sys
 while True:
  z=stats()
  if '--watch' not in sys.argv:print(z['latest'],z['completed']);break
  if Path('ops/CLOSE_MONITOR').exists():break
  time.sleep(45)
