"""Rebuild both clocks from streams and paired rates independently, without model inputs."""
import csv,gzip,json,os,sys,math,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
def read(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
def rd(p):return json.loads(p.read_bytes())
def run(base):
 stats=base/'stats';pack=base if (base/'rounds.csv.gz').exists() else base/'public'
 raw=read(base/'gpu0.csv')+read(base/'gpu1.csv')
 assert len(raw)==len(set(r['job_id']for r in raw))==2880 and len({r['raw_sha']for r in raw})==2880
 if (base/'jobs.csv').exists():
  assert all(all(y[k]==v for k,v in j.items()) for j,y in zip(read(base/'jobs.csv'),raw,strict=True))
 byid={r['job_id']:r for r in raw}
 t=defaultdict(lambda:[0,0.,0.]);npack=nr=0
 with gzip.open(pack/'packets.csv.gz','rt')as f:
  for r in csv.DictReader(f):
   n,a,b=t[r['job_id']];y=int(r['n']);s=float(r['offset'])
   assert y>n and s>=b and (n or y==1)
   t[r['job_id']]=[y,a if n else s,s];npack+=1
 totals=defaultdict(Counter)
 with gzip.open(pack/'rounds.csv.gz','rt')as f:
  for r in csv.DictReader(f):
   q=totals[r['job_id']];a,b,k,l,h=map(int,[r['before'],r['after'],r['k'],r['accepted'],r['width']])
   assert a==1+q['delivered'] and 0<b-a<=l+1<=h==k+1 and r['graph']=='1'
   assert r['round']==str(q['rounds']+1) and int(r['draft_steps'])==k-1
   q.update(delivered=b-a,accepted=l,proposed=k,rounds=1,decisions=len(r['decisions'].split()),wall_ns=int(r['wall_ns']),sync_ns=int(r['wait_ns']),feedback_reads=int(r['feedback_read']),one_more=int(r['one_more']))
   nr+=1
 unique={};mt={}
 for j,r in byid.items():
  count,fst,last=t[j]
  assert r['fresh']==r['ids_equal']=='1' and count==int(r['output_tokens'])==int(r['decode_tokens'])+1 and int(r['first_tokens'])==1
  assert fst==float(r['ttft']) and last<=float(r['seconds']) and abs(float(r['seconds'])-fst-float(r['decode_seconds']))<1e-9
  if r['method']!='ar':
   ex=totals[j];assert ex['delivered']==count-1
   for k,v in ex.items():
    if k!='delivered':assert int(r[k])==v
  id0=(r['model'],r['unit'],r['turn'])
  chk=tuple(r[k] for k in ['input_sha256','output_sha256','stop','output_tokens','input_tokens','gpu','fold'])
  assert unique.setdefault(id0,chk)==chk
  if r['turn']=='2':assert r['history_sha256']==unique[(id0[0],id0[1],'1')][1]
 assert len(unique)==192
 cv='Fixed-CV1-8';tau='linearTau11'
 methods=['fixed'+str(i)for i in range(1,9)]+['ar','dv','specpp','svip-tuned','svip-h16','v3',tau]
 rates={(r['dataset'],r['model'],r['arm']):r for r in read(stats/'rates.csv')}
 folds={(r['dataset'],r['model'],int(r['fold'])):int(r['k']) for r in read(stats/'folds.csv')}
 ef={(r['dataset'],r['model'],r['metric'],r['baseline']):r for r in read(stats/'effects.csv')}
 assert (len(rates),len(folds),len(ef))==(96,24,180)
 def diff(x,y):
  delta=abs(float(x)-float(y));assert delta<1e-8,(x,y);return delta
 errors=[];rng=np.random.default_rng(446)
 for ds in ['MT','GSM','HE']:
  units=sorted(set(r['unit'] for r in raw if r['dataset']==ds))
  meta={r['unit']:(int(r['gpu']),int(r['fold']))for r in raw if r['dataset']==ds}
  gpu=np.array([meta[u][0]for u in units]);fold=np.array([meta[u][1]for u in units])
  mult=np.ones((10001,len(units)))
  for g in range(2):
   for f in range(4):
    mask=(gpu==g)&(fold==f);n=int(mask.sum());assert n==(2 if ds=='MT' else 4)
    mult[1:,mask]=rng.multinomial(n,np.ones(n)/n,10000)
  for model in ['9B','4B']:
   subset=[r for r in raw if r['dataset']==ds and r['model']==model]
   assert len(subset)==480
   # Recalculate decode duration from final endpoint and reconstructed first packet.
   times=np.zeros((len(units),15,2));nouts=np.zeros((len(units),2))
   for r in subset:
    ix=units.index(r['unit']);j=methods.index(r['method']);sec=float(r['seconds'])
    n,fst,_=t[r['job_id']];times[ix,j]+=[sec-fst,sec]
    if r['method']=='ar':nouts[ix]+=[n-1,n]
   chosen=np.empty((10001,4),dtype=int)
   for f in range(4):
    train=fold!=f
    chosen[:,f]=(mult[:,train]@times[train,:8,0]).argmin(axis=1)
    assert 1+chosen[0,f]==folds[ds,model,f]
   # Accumulate in independent blocks. Estimate token ratios explicitly on each card.
   for a,cname in enumerate(['decode','e2e']):
    secs=times[:,:,a]
    den=np.zeros((10001,2,16));num=np.zeros((10001,2))
    for g in range(2):
     ix=gpu==g;den[:,g,:15]=mult[:,ix]@secs[ix];num[:,g]=mult[:,ix]@nouts[ix,a]
     for f in range(4):
      mask=ix&(fold==f)
      den[:,g,15]+=(mult[:,mask]@secs[mask,:8])[np.arange(10001),chosen[:,f]]
    assert np.all(den>0) and np.all(num>0)
    speed=num[:,:,None]/den
    for j,arm in enumerate(methods+[cv]):
     r=rates[ds,model,arm]
     errors.append(diff(r[cname+'_tps'],num[0].sum()/den[0,:,j].sum()))
     errors.append(diff(r[cname+'_xAR'],np.sqrt(np.prod(speed[0,:,j]/speed[0,:,8]))))
     if arm==tau:continue
     e=ef[ds,model,cname,arm]
     q=speed[:,:,14]/speed[:,:,j]
     gain=(np.sqrt(q[:,0]*q[:,1])-1)*100
     lo,hi=np.percentile(gain[1:],[2.5,97.5])
     for k,v in zip(['gain_pct','lo95','hi95','gpu0_pct','gpu1_pct'],[gain[0],lo,hi,100*(q[0,0]-1),100*(q[0,1]-1)]):errors.append(diff(e[k],v))
     test=secs[np.arange(len(units)),chosen[0,fold]] if arm==cv else secs[:,j]
     delta=test-secs[:,14]
     assert list(map(int,[e['wins'],e['ties'],e['losses']]))==[sum(delta>0),sum(delta==0),sum(delta<0)]
 return dict(run_id=raw[0]['run_id'],stats_match=True,n=2880,rounds=nr,packets=npack,outputs=sum(int(r['output_tokens'])for r in raw),fixed_selections=len(folds),rates=len(rates),effect_rows=len(ef),comparisons=len(errors),max_absolute_error=max(errors),bootstrap=10000,seed=446,check='packet clocks, round accounting, output hashes, throughput ratios by GPU, out-of-fold reselection in each draw, confidence bounds, W/T/L')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
