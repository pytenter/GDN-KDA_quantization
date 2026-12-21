from runner import put,read,rows,h,ids
from pathlib import Path
from functools import lru_cache
from policy import stop
import json,os,math,time
MAP={'A':'0','B':'2','C':'Q','D':'dv','E':'specpp','F':'svip','G':'C'}
def file_sha(p):return h(Path(p).read_bytes())
def hash_obj(v):return h(json.dumps(v,sort_keys=True,separators=(',',':')).encode())
def signature(mode):
 paths=[*sorted(Path('src').glob('*.py')),Path('src/single.sh'),Path('one.sh'),Path('env.sh'),Path('ling.source.sha')]
 paths+=[Path('results')/name for name in ('models.json','isolation.json','inputs.csv','extra_inputs.csv','assets.json','fit.json','panel.csv','runtime_check.json')]
 paths+=[Path('frozen/grid.json'),Path('fixed/main.csv'),Path('private/host.json')]
 if mode!='calibration':paths+=[Path('frozen/selected.json')]
 return hash_obj(dict(files={str(p):file_sha(p) for p in paths},mapping=MAP,stage=mode,cap=192 if mode=='calibration' else 4096))
def path_for(j,stage):return Path('raw')/stage/(j['id']+'.json')
@lru_cache(None)
def sources(stage):return {r['key']:r for r in rows('results/'+('extra_' if stage=='calibration' else '')+'inputs.csv')}
@lru_cache(None)
def config(stage):
 return read('frozen/grid.json')['grid'] if stage=='calibration' else read('frozen/selected.json')['selection']
def context(j,stamp,stage):
 meta=sources(stage)[j['key']]
 return hash_obj(dict(signature=stamp,job=j,input_sha=meta['ling_sha256'],device=read('private/host.json')['gpu'][int(j['gpu'])],method=j.get('label') or MAP[j['method']]))
def check(d,method,label,stage):
 assert ids(d['ids'])==d['output_sha'] and len(d['ids'])==d['n']<=d['cap'] and d['first_n']==1
 assert d['n']>=1 and d['finish']['type'] in ('length','stop') and (d['finish']['type']!='length' or d['n']==d['cap'])
 assert d['total_ns']==d['ttft_ns']+d['decode_ns']==d['end_ns']-d['start_ns'] and d['first_ns']-d['start_ns']==d['ttft_ns']>0 and d['decode_ns']>0 and d['decode_n']==d['n']-d['first_n']
 trace=d['trace']
 if method=='A':
  assert trace['graph']==trace['rounds']==trace['rows']==d['n']-1 and label=='0'
  return
 conf=config(stage)[label] if method in 'DEF' else None
 pos=1;gamma=.6;r=None
 for x in trace['rounds']:
  k=x['k'];l=x['L'];n=x['N']
  assert x['before']==pos and 1<=n<=l+1==x['logical']<=k+1<=16 and (n==l+1 or pos+n==d['n'])
  pos+=n
  assert x['rows']==x['w']==x['ext_w']==k+1 and x['draft']==x['fold']==x['extend']==1 and x['ext_split']==16
  a=x.get('actions',[])
  if method in 'BC':
   assert k==2 and not a and ('actions' in x)==(method=='C')
  else:
   assert a
   for idx,(m,value,decision) in enumerate(a):
    assert m==idx+1+(method=='E') and m<=14
    if method=='G':expected=stop(m,value,15,1)
    else:
     if method=='D':fire=value<gamma;assert 0<=value<=1.000001
     if method=='E':fire=value;assert type(value)==bool
     if method=='F':fire=value>conf['H'];assert math.isfinite(value) and value>=-1e-5
     expected=m if fire else (15 if m==14 else -1)
    assert decision==expected==(k if idx+1==len(a) else -1),(d['rid'],pos,m,value,decision,expected)
   if method=='D':
    r=l/k if r is None else (r+l/k)*.5
    gamma=.9*gamma+.1*(gamma+(.01 if r<=conf['alpha'] else -.01))
 assert pos==d['n']
def validate(d,j,stamp,stage):
 assert d['job']==j and d['signature']==stamp and d['receipt_id']==context(j,stamp,stage)
 src=sources(stage)[j['key']]
 assert (d['input_sha'],d['input_len'])==(src['ling_sha256'],int(src['ling_tokens']))
 cal=stage=='calibration'
 lab=j['label'] if cal else MAP[j['method']]
 a={'dv':'D','specpp':'E','svip':'F'}[lab.split('_')[0]] if cal else j['method']
 assert d['rid']=='p2:%s:%s:%s'%(j['key'],lab,'cal' if cal else 'r'+j['rep']) and d['cap']==(192 if cal else 4096)
 check(d,a,lab,stage)
 if cal:
  ref=read('private/extra/'+j['key']+'.json')
  assert d['ids']==ref['ids'] and d['finish']==ref['finish'],d['rid']
def valid(j,stamp,stage):
 path=path_for(j,stage);seal=path.with_suffix('.sha')
 if not path.exists() or not seal.exists():return False
 info=read(seal);assert info['sha']==file_sha(path)
 d=read(path);assert info['dir']==d['attempt']
 validate(d,j,stamp,stage)
 return True
def persist(d,j,stamp,stage,dest):
 path=path_for(j,stage);seal=path.with_suffix('.sha')
 assert not seal.exists()
 if path.exists():
  old=path.with_suffix('.incomplete-%d'%time.time_ns());path.rename(old)
 d.update(job=j,signature=stamp,receipt_id=context(j,stamp,stage),attempt=dest.name)
 try:validate(d,j,stamp,stage)
 except Exception:
  put(dest/('INVALID-'+j['id']+'.json'),d);raise
 put(path,d);put(seal,dict(sha=file_sha(path),dir=dest.name))
 assert valid(j,stamp,stage)
 print('SEALED',stage,j['id'],d['n'],flush=True)
