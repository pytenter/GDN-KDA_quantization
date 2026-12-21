"""Second computation from sealed request and per-prefix records. No imports from report33."""
import numpy as np,collections as co
import hashlib,sys,os,csv,gzip,json,math,time
from pathlib import Path
from runner import ids,read,put,rows
import ledger as a
out=Path('results')
meta={r['key']:r for r in rows(out/'inputs.csv') if r['group']=='speed32'}
stage_oks={}
def ok(stage):
 if stage not in stage_oks:
  q=read('ops/ok/'+stage);d=Path('ops')/q['attempt']
  assert read(d/'pass.json')['ok'] and (d/'exit.rc').read_text().strip()=='0' and d.with_suffix('.rc').read_text().strip()=='0'
  assert (d/'source.sha').read_bytes()==Path('source.sha').read_bytes()
  sig=read(d/'manifest.json');base=read('private/parent/manifest.json')
  assert all(sig[x]==base[x] for x in 'argv gpu uuid numeric sglang splits torch cuda triton route'.split())
  graphs=read(d/'graphs.json');assert graphs['splits']==16 and len(graphs['states'])==15
  assert read(d/'state.json')['fold_on_commit'] and read(d/'loaded.json')['same_head']
  stage_oks[stage]=d
 return stage_oks[stage]
def raw(g,name):
 assert a.sealed(g,name,True)
 d=Path('ops')/read(a.root(g,name)/'seal.json')['attempt']
 assert read(d/'manifest.json')['uuid']==read('private/parent/manifest.json')['uuid']
 assert (d/'source.sha').read_bytes()==Path('source.sha').read_bytes()
 return a.load(g,name)
def check_request(d,z):
 k=z['key'];m=z['method']
 assert d['task']==z and d['method']==m and d['key']==k
 ref=read('private/reference/r1-'+k+'-A1.json')
 assert d['ids']==ref['ids'] and d['output_sha']==ids(d['ids']) and d['finish']==ref['finish'] and d['n']==len(d['ids'])
 assert d['input_sha']==meta[k]['ling_sha256']==ref['input_sha'] and d['cap']==4096 and d['first_n']==1
 pos=1;rounds=d['trace']['rounds']
 assert d['total_ns']-d['ttft_ns']==d['decode_ns']>0
 q3=np.float32(bank[z['fold']]['cost']['32K']['q3'])
 for u in rounds:
  j=u['k'];assert u['fold']==u['draft']==u['extend']==1 and u['target_launch']==u['ext_w']==u['w']==j+1 and u['ext_split']==16
  assert u['before']==pos and 0<u['N']<=u['L']+1<=j+1
  pos+=u['N'];assert u['N']==u['L']+1 or pos==d['n']
  if m=='P2':assert j==2 and not u['actions']
  elif m=='DF0':assert j in (1,2) and u['actions']==[[1,j-1,j]]
  else:
   assert j in (2,3) and u['actions']==[[2,j-2,j]] and u['decision_at']=='O'
   assert j==2+int(u['values'][0]>q3)
 assert pos==d['n'] and pos-1==d['decode_n']
 return pos-1,d['total_ns']-d['ttft_ns'],len(rounds)
def cross(g):
 if g=='replay':
  seen=set();frozen=read(out/'prior_anchors.json')
  with gzip.open(out/'oof.jsonl.gz','rt') as f:
   oof={(x[0],x[3]):(x[4],x[5]) for l in f if (x:=json.loads(l))[3] in frozen}
  assert len(oof)==124*25
  errors=[]
 else:
  times={}
 data=co.defaultdict(lambda:co.defaultdict(lambda:np.zeros(3,dtype=np.int64)))
 for z in a.plan(g):
  key=z['key'];m=z.get('arm_label',z['method']);blo=z.get('block','AA')
  if g=='replay':
   ok('replay_'+blo)
   name=blo+'-'+key+'-'+z['pos']
   if name not in seen:
    seen.add(name);d=raw(g,name)
    p=d['prefix_sha'];assert p==z['prefix_sha'] and frozen[p]['key']==key and d['ok'] and d['remaining']>4
    ref={b['policy']:b for b in d['branches'] if b['kind']=='check'}
    vals={b['task_id']:b for b in d['branches'] if b['kind']=='wall'}
    assert len(vals)==27 and len(ref)==9
    for t,b in ref.items():
     if t in ('P2','P3'):continue
     target=ref['P'+str(b['k'])]
     assert all(target[s]==b[s] for s in ('raw_hash','score_sha','target_kv','draft_kv','state','conv','next_seed'))
     score,pick=oof[t,p];err=abs(b['values'][0]-score)
     assert err<5e-5 and pick==b['k']-2,(p,t,err)
     errors.append(err)
   r=vals[z['task_id']]
   assert r['policy']==m and int(z['rep'])==r['rep'] and int(z['slot'])==r['slot'] and r['N']==r['L']+1 and r['raw_hash']==ref[m]['raw_hash'] and r['wall_ns']>0
   u=(r['L']+1,r['wall_ns'],1)
  else:
   ok(('aa_'+z['session']) if g=='aa' else ('wave_'+z['wave']))
   doc=raw(g,z['task_id']);u=check_request(doc,z)
   q=(blo,m,key)
   trajectory=tuple((t['before'],t['L'],t['N'],t['k']) for t in doc['trace']['rounds'])
   assert times.setdefault(q,trajectory)==trajectory
   if g=='aa' and m in 'AB':
    assert times.setdefault((blo,'A/B',key),trajectory)==trajectory
    data[blo,'P2pool'][key]+=u
  data[blo,m][key]+=u
 folder=out/'aa' if g=='aa' else out
 matrix=rows(folder/(g+'_matrix.csv'));assert len(matrix)=={'aa':5,'natural':32,'replay':36}[g]
 rng=np.random.default_rng(321219);multi={}
 for e in ('high','low'):
  kk=[k for k in sorted(meta) if meta[k]['entropy']==e]
  multi.update(zip(kk,rng.multinomial(8,[.125]*8,10000).T))
 rates={};boot={}
 for r in matrix:
  k=(r['block'],r['method']);v=data[k]
  assert len(v)==16 and set(v)==set(meta)
  n,t,count=sum(v.values())
  assert [n,t,count]==[int(r[x]) for x in ['N','ns','rounds']]
  rates[k]=float(n)/t
  assert math.isclose(rates[k]*1e9,float(r['tps']),abs_tol=1e-8)
  boot[k]=sum(multi[j]*i[0] for j,i in v.items())/sum(multi[j]*i[1] for j,i in v.items())
 pairs=rows(folder/(g+'_paired.csv'))
 for r in pairs:
  x=(r['block'],r['method']);y=(r['block'],r['control'])
  assert abs(100*(rates[x]/rates[y]-1)-float(r['gain_pct']))<1e-8
  values=(boot[x]/boot[y]-1)*100
  for label,t in [('95',.025)]+([('_adj',.025/3)] if r['low_adj'] else []):
   lo,hi=np.quantile(values,[t,1-t])
   assert abs(lo-float(r['low'+label]))<1e-8 and abs(hi-float(r['high'+label]))<1e-8
 return dict(matrix=len(matrix),pairs=len(pairs),max_oof_error=max(errors) if g=='replay' else None,ok=True)
bank=read('frozen/short.json')
def main():
 result={}
 for g in sys.argv[1:] or ['replay','natural','aa']:
  try:
   result[g]=cross(g)
  except Exception as e:
   import traceback
   traceback.print_exc();result[g]=dict(ok=False,error=str(e))
  put(out/'independent.json',result)
 print(result)
 assert all(r['ok'] for r in result.values())
if __name__=='__main__':main()
