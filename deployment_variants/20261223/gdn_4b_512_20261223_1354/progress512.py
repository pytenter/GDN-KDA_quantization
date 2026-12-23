from pathlib import Path
import json,time,csv,os,subprocess,fcntl
from collections import Counter
def rd(p):return json.loads(Path(p).read_bytes())
def csvrows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
last=Path(os.environ['LAST'])
stages=['qual','pre','formal','post']
jobs=csvrows('plan/jobs_512.csv')+csvrows('plan/controls_24.csv')
old=csvrows(last/'delivery/data/4B/requests.csv')
refs={r['key']:r for r in old if r['method']=='ar'}
def status():
 data={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'errors':len(list(Path('out').glob('*/*.divergence.json'))),'frozen':Path('binding512.json').exists(),'gate':Path('gate512.json').exists(),'done':Path('COMPLETE.json').exists()}
 data['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True).splitlines()
 for i in (0,1):
  v={}; data['card'+str(i)]=v
  v['train']=len(list(Path('collect/out/collect-'+('speed8'if i==0 else 'speed32')+'/requests').glob('*.json')))
  sec=[];toks=[];tt=[];counts=[]
  for tag in stages:
   d=Path('out')/(tag+str(i));items=list((d/'requests').glob('early:*.json'))
   v[tag]=len(items)
   if tag=='qual':continue
   for p in items:
    x=rd(p);r=refs[x['key']]
    assert (x['output_sha256'],x['input_sha256'],x['limit'],x['finish']['type'])==(r['output_sha256'],r['input_sha256'],4096,r['stop'])
    toks.append(x['decode_tokens']);tt.append(x['ttft']);sec.append(x['decode_seconds']);counts.append((tag,x['key'],x['method']))
  rem=[r for r in jobs if int(r['gpu'])==i and (r['stage'],r['key'],r['method'])not in counts]
  v['remaining']=len(rem)
  if sec:
   v['decode_tps']=sum(toks)/sum(sec)
   v['eta_min']=round((sum(int(refs[r['key']]['decode_tokens'])for r in rem)/v['decode_tps']+sum(float(refs[r['key']]['ttft']) for r in rem)+sum(65 for t in ('pre','formal','post') if not Path('out',t+str(i),'physical.json').exists()))/60,1)
 return data
if __name__=='__main__':
 f=open('ops/status.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  x=status()
  print(json.dumps(x),flush=True)
  if x['done'] or (not Path('ops/supervise.lock').exists() or subprocess.run(['tmux','has-session','-t','=q512server'],capture_output=True).returncode!=0):break
  time.sleep(60)
