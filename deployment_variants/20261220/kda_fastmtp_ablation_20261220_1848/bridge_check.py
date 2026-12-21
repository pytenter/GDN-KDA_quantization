"""GPU preflights only, before timing blocks. Output contains no tokens."""
from pathlib import Path
import os,sys,shutil,hashlib,json,csv,statistics
import adapter
from runner import read,rows,put,ids
from rank_native import get_models, reference
from score import table
def main():
 mods,u=get_models(Path('private/train/to_native.json'));obs=[]
 ref=reference(Path('fixed/natural.csv'))
 assert u==os.environ['SPARE_UUID']
 for m in mods:
  tag=m['tag'];runid=read('private/probes/'+tag+'.json')['id']
  op=Path('ops')/runid
  assert (op/'exit.rc').read_text().strip()=='0'
  w=(Path('models')/tag/'model-mtp.safetensors').resolve()
  sh,gpu,g=adapter.loaded(op,tag,w)
  assert sh==m['sha'] and gpu==u
  for p in sorted(op.glob('p2:*:events.json')):
   d=read(p);_,key,k,_=d['rid'].split(':')
   ar=read('raw/AR/'+key+'.json')
   assert d['ids']==ar['ids'][:192] and d['first_n']==1 and d['decode_n']==191
   assert d['input_sha']==ref[key]['input_sha'] and d['ttft_ns']+d['decode_ns']==d['total_ns']
   tr=d['trace']['rounds']; assert sum(r['N'] for r in tr)==191
   assert all(r['graph']==g[k] and r['rows']==int(k)+1 and r['ext_split']==16 and r['fold']==1 for r in tr)
   times={s+'_ms':statistics.mean(t['gpu'][s]['ms'] for t in tr) for s in ('proposal','target','accept','commit','extend','whole')}
   assert all(x>=0 for x in times.values()) and times['target_ms']>0
   obs.append(dict(tag=tag,k=k,band=ref[key]['band'],key=key,rounds=len(tr),**times))
 assert len(obs)==len({(x['tag'],x['k'],x['band']) for x in obs})==30
 table('profiles.csv',obs)
 print('Timing probe gate PASS',len(obs))
if __name__=='__main__':main()
