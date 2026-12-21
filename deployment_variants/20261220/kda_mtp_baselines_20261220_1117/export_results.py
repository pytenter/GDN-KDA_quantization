"""Private CPU pass. Release only digests, small non-text measurements and manifests."""
import sys,json,csv,os,hashlib,gzip,re,time,shutil,collections
from pathlib import Path
sys.path.insert(0,'src')
from runner import rows,read,h,put
from plan import MAP,valid,signature,path_for,file_sha
from calibrate import schedule
from functools import lru_cache
R=Path('release')
def save(file,table):
 with (R/file).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
def copy(src,name=None):
 dst=R/(name or Path(src).name)
 assert not any(p in Path(src).read_bytes() for p in [b'/root/',b'/Users/',b'/home/',b'gpuhome.',b'/tmp/',b'password=',b'@10.'])
 shutil.copyfile(src,dst)
def run():
 R.mkdir(exist_ok=True)
 both=[read(f'ops/verified{i}.json') for i in range(2)]
 proto=read('frozen/protocol.json')
 assert both==[dict(signature=proto['signature'],count=896)]*2
 for f in ('results/fit.json','results/inputs.csv','results/extra_inputs.csv','results/assets.json','results/models.json','results/panel.csv','results/isolation.json','results/runtime_check.json','frozen/protocol.json','frozen/grid.json','frozen/selected.json','frozen/cal_ready.json','ling.source.sha'):copy(f)
 sign=signature('formal');assert sign==proto['signature']
 panel=rows('results/panel.csv')
 ar={r['key']:r for r in rows('fixed/a1.csv') if r['method']=='A1' and int(r['repeat'])==1}
 assert len(ar)==32,len(ar)
 save('historical_a1.csv',[{k:x[k] for k in ('key','n','input_sha','output_sha','end')} for x in ar.values()])
 device=read('private/host.json')['gpu']
 ledger=[json.loads(x) for x in Path('ops/ledger.jsonl').read_text().splitlines() if x]
 failed=[d for d in ledger if d['event'] in ('failure','error')]
 put(R/'failures.json',[dict(ts=d['ts'],event=d['event'],attempt=d.get('tag',''),gpu=d.get('g')) for d in failed])
 starts={x['cmd'][3]:x for x in ledger if x['event']=='start'}
 ends={x['tag']:x for x in ledger if x['event']=='exit'}
 env={}
 @lru_cache(None)
 def engine(tag,slot,stage,kind):
  p=Path('ops')/tag;m=read(p/'manifest.json')
  assert m['mode']==stage and m['block']==kind and m['numeric']=='aligned'
  assert m['uuid'].removeprefix('GPU-')==device[int(slot)].removeprefix('GPU-')
  assert m['gpu']=='NVIDIA GeForce RTX 4090' and m['sglang']=='0.5.19'
  assert int((p/'exit.rc').read_text())==0 and read(p/'pass.json')['ok']
  assert tag in starts and ends[tag]['rc']==0 and int((Path('ops')/(tag+'.rc')).read_text())==0
  loaded=read(p/'loaded.json');state=read(p/'state.json')
  assert state['buffers']['temporal']['dtype']=='torch.float32'
  entry=dict(gpu_slot=int(slot),mode=stage,block=kind,**{k:m[k] for k in ('route','splits','numeric','torch','sglang','triton','cuda','python','gpu')},
     uuid_sha=h(device[int(slot)].encode()),sources=file_sha(p/'source.sha'),loaded_modules={k:v['sha256'] for k,v in loaded['sources'].items()},state=state,
     argv=[('<private>' if '/' in v and v.startswith('/') else v) for v in m['argv']])
  if kind=='B':
   gr=read(p/'graphs.json')
   assert gr['splits']==m['splits']==16 and len(gr['grouped'])==90 and len(gr['states'])==15
   assert loaded['same_embed'] and loaded['same_head'] and state['cache_len']==32
   entry.update(captured=gr['kda_captures'],width_layers=gr['grouped'],extend=read(p/'draft-route.json'))
  env[tag]=entry
  return read(p/'graphs.json')['states'] if kind=='B' else {}
 pairs=[];requests=[];training=[]
 st=read('frozen/selected.json')['training_signature']
 for j in schedule():
  assert valid(j,st,'calibration')
  d=read(path_for(j,'calibration'));engine(d['attempt'],j['gpu'],'calibration','B')
  v=d['trace']['rounds']
  training.append(dict(**j,**{k:d[k] for k in ('n','first_n','input_sha','output_sha','decode_n','decode_ns','total_ns','attempt')},k=sum(x['k'] for x in v),rounds=len(v),reads=sum(len(x['actions']) for x in v),end=d['finish']['type']))
 save('calibration.csv',training)
 pre=[]
 for i,tag in enumerate(read('frozen/cal_ready.json')['passed']):
  engine(tag,i,'precheck','B')
  for f in sorted((Path('ops')/tag).glob('p2:*abs.json')):
   d=read(f);x=d['trace']['rounds'][:3]
   pre.append(dict(gpu=i,rid=d['rid'],output_sha=d['output_sha'],checks=sum(u['cpu_action_checks'] for u in x),**{n:max(u[n] for u in x) for n in ['cpu32_p64','gpu32_p64','gpu32_e64','max_delta']}))
 put(R/'precheck.json',pre)
 audit=[]
 for i,pair in enumerate(proto['gate']):
  for kind,tag in zip(('A1','B'),pair):
   engine(tag,i,'gate',kind)
   if kind!='B':continue
   for f in sorted((Path('ops')/tag).glob('audit-*.json')):
    z=read(f);assert z['ok']
    q=z['branches'];assert set(range(1,16))<={v['k'] for v in q}
    audit.append(dict(gpu=i,key=z['key'],turn=z['turn'],branches=len(q),prefix=z['prefix'],snapshot=z['snapshot'],max_kda=max(v['ref']['rel_l2'] for v in q),negative=z.get('negative',[]),
       actions=sum(v.get('cpu_action_checks',0) for v in q),max_delta=max(v.get('max_delta',0.) for v in q)))
 assert len(audit)==12
 put(R/'audit.json',audit)
 assert len(panel)==len({j['id'] for j in panel})==1792
 assert len(list(Path('raw/formal').glob('*.sha')))==len(panel)
 import io
 with open(R/'rounds.csv.gz','wb') as ff,gzip.GzipFile(fileobj=ff,mode='wb',mtime=0,compresslevel=5) as gg,io.TextIOWrapper(gg,newline='') as f:
  out=csv.writer(f);out.writerow('id round before k w L N reads'.split())
  for j in panel:
   a=j['method'];key=j['key'];stage='formal';path=path_for(j,stage)
   assert valid(j,sign,stage)
   d=read(path);tr=d['trace'];vv=tr['rounds']
   graphs=engine(d['attempt'],j['gpu'],stage,'A1' if a=='A' else 'B')
   if a=='A':vv=[]
   for ix,x in enumerate(vv):
    assert x['graph']==graphs[str(x['k'])] and x['ext_graph']=='p26-16-wall'
    out.writerow([j['id'],ix,x['before'],x['k'],x['w'],x['L'],x['N'],len(x.get('actions',[]))])
   ref=read(path.with_name(key+'-A-r'+j['rep']+'.json'))
   assert ref['input_sha']==d['input_sha'] and ref['job']['gpu']==j['gpu']
   same=d['ids']==ref['ids'] and d['finish']==ref['finish']
   diff='' if same else 1+next((idx for idx,(x,y) in enumerate(zip(d['ids'],ref['ids'])) if x!=y),min(ref['n'],d['n']))
   old=''
   if key in ar:
    r=ar[key];assert r['input_sha']==ref['input_sha']
    old=int(ref['output_sha']==r['output_sha'] and ref['finish']['type']==r['end'] and int(r['n'])==ref['n'])
   c=collections.Counter(x['k'] for x in vv)
   requests.append(dict(**j,method_id=MAP[a],receipt_sha=file_sha(path),**{k:d[k] for k in ('receipt_id','attempt','n','first_n','input_sha','input_len','output_sha','ttft_ns','decode_n','decode_ns','total_ns')},
     finish=d['finish']['type'],equal_ar=int(same),first_difference=diff,historical_ar=old,rounds=tr['rounds'] if a=='A' else len(vv),
     proposed=sum(x['k'] for x in vv),L=sum(x['L'] for x in vv),N=d['decode_n'] if a=='A' else sum(x['N'] for x in vv),k1=c[1],k2=c[2],k3=c[3],k4p=sum(v for k,v in c.items() if k>=4),
     reads=sum(len(x.get('actions',[])) for x in vv),peak=tr['peak'],reserved=tr['reserved'],clipped=sum(x['N']<x['L']+1 for x in vv)))
   if len(requests)%128==0:print('checked',len(requests),flush=True)
 save('requests.csv',requests)
 put(R/'engines.json',env)
 put(R/'collection.json',dict(artifacts=[dict(gpu=i,script_hash=file_sha('ops/collect1g%d/source.sha'%i),rc=int(Path('ops/collect1g%d.rc'%i).read_text())) for i in range(2)],model_files=len(Path('ling.source.sha').read_text().splitlines()),draft_sha256=Path('private/mtp.sha').read_text().split()[0]))
 for p in R.iterdir():
  if p.suffix in ['.json','.csv']:
   text=p.read_text()
   assert not any(token in text for token in ('/root/','/Users/','/home/','gpuhome.','/tmp/','password=','@10.',*device)),p
 print('exported',len(requests),'matching',sum(x['equal_ar'] for x in requests))
if __name__=='__main__':run()
