import os,json,gzip,csv,hashlib,collections,itertools,numpy as np,array
from pathlib import Path
d=Path(__file__).resolve().parent;root=d.parents[2];w=root/'run'/d.name;y=root/'results'/d.name
id0='gdn_mtp_v3_decision_audit_20261217_1031';r=y.parent/id0;z=w.parent/id0
def read(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'),default=lambda v:v.tolist())+'\n')
def csvout(p,rows):
 with p.open('w')as f:
  out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');out.writeheader();out.writerows(rows)
def main():
 assert read(y/'R0_verified.json')['status']=='PASS'
 fields={};rows=[];stats=[]
 for g,expected,nums in [('speed32', [7.455,-.594,1.209,1.565],[(57,158,133),(111,144,93)]),('speed8',[5.587,.468,3.053,7.031],[(59,143,155),(107,144,106)])]:
  for (which,b),v in zip([('prefix','svip-tuned'),('prefix','svip-plus'),('prefix','noadd'),('natural','svip-plus')],expected):
   item,=[a for a in csv.DictReader((r/(which+'_pairs.csv')).open()) if a['group']==g and a['a']=='lean'and a['b']==b and a.get('scope','primary')=='primary' and a.get('device','both')=='both']
   assert round(float(item['change']),3)==v
   stats.append(dict(band=g,scope=which,A_over=b,change=item['change'],expected=v))
  obs=collections.defaultdict(dict)
  with gzip.open(r/(g+'_points.csv.gz'),'rt')as f:
   for t in csv.DictReader(f):
    if int(t['plan'])<=1024:obs[t['key'],t['plan']][t['source'],t['rep'],t['arm']]=t
  for method,exp in zip(['lean','linear'],nums):
   q=collections.Counter()
   for key,dct in obs.items():
    if len(dct)!=210:continue
    for source in ('lean','v3','svip-tuned'):
     a,b=[dct[source,i,method] for i in ['0','1']]
     assert all(a[t]==b[t] for t in ('k','moves','observed','last_check','candidate','output','prefix','state'))
     k,m=int(a['k']),int(a['last_check']);assert k-m in (0,1)
     q['first'if m==1 and m==k else 'later'if m==k else 'plus']+=1
     q['at14']+=int(m==14 and k==15)
   assert (q['first'],q['later'],q['plus'])==exp,(q,exp)
   rows.append(dict(group=g,method=method,**q,plus_excluding_forced=q['plus']-q['at14']))
 csvout(y/'R0_actions.csv',rows);csvout(y/'R0_rates.csv',stats)
 j=read(next((z/'out').glob('speed32-highref-*/cross/speed32-he-speed32-23-svip-tuned-256.json')))
 diff=[]
 for i in (0,1):
  a,b=[next(t for t in j['rows'] if t['method']==m and t['repeat']==i)for m in ('fixed2','fixed3')]
  assert a['n']==3 and b['n']==1 and a['cand']==b['cand'][:3] and a['output'][0]!=b['output'][0]
  diff.append(dict(repeat=i,shared_draft=2,first_different=1,absolute=j['generated']+1,widths=[3,4],delta_N=-2,
    prefix=j['prefix'],state=j['state'],snapshot=j['snapshot'],pages=j['prefix_pages'],ring=j['ring0'],post_ring=[a['ring'],b['ring']],output_hashes=[sha(array.array('I',q['output']))for q in (a,b)]))
 put(y/'R0_width.json',diff)
 train=w/'training';train.mkdir(exist_ok=True)
 npz=np.load(w.parent/'gdn_mtp_v3_component_ablation_20261216/input/strict.npz')
 trainkeys=npz['key'][:2852];selected=sorted(set(trainkeys));assert len(selected)==128
 p=read(w.parent/'gdn_mtp_early_decision_20261213T0734Z/input-tokens.json')
 dev=read(z/'new-test.json');dt=read(z/'input-tokens.json')
 folds=read(z/'folds.json')
 assert len(dev['prompts'])==len(dt)==len(folds)==64
 traincases=[];inputs={}
 for k in selected:
  ix=np.flatnonzero(trainkeys==k);i=ix[0]
  item=p[k];h=sha(array.array('I',item['input_ids']));ident=str(npz['prompt_id'][i])
  assert np.all(npz['input_hash'][ix]==h)and len(set(npz['fold'][ix]))==1
  traincases.append(dict(key=str(k),input_sha256=h,prompt_id=ident,group=str(npz['group'][i]),role='train',fold=int(npz['fold'][i]),text_sha256=item['text_sha256'],prompt_tokens=len(item['input_ids'])))
  inputs[str(k)]=dict(input_ids=item['input_ids'],input_sha256=h)
 overlap={}
 for k in ('input_sha256','text_sha256','prompt_id'):
  overlap[k]=sorted({v[k] for v in traincases}&{v[k]for v in dev['prompts']})
 assert not any(overlap.values()),overlap
 for t in dev['prompts']:
  k=t['key'];assert sha(array.array('I',dt[k]['input_ids']))==folds[k]['input_sha256']==t['input_sha256']
 put(y/'overlap.json',dict(training=len(traincases),development=len(dt),overlap=overlap))
 csvout(y/'training.csv',traincases)
 dev['prompts']=traincases;put(train/'new-test.json',dev);put(train/'input-tokens.json',inputs)
 print(rows,overlap,diff[0]['absolute'])
if __name__=='__main__':main()
