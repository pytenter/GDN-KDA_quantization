import os,sys,json,hashlib,csv,time,array,subprocess as sp,statistics as st,shutil
from pathlib import Path
from collections import Counter,defaultdict
D=Path(os.environ['E4'])
Y,FZ,AZ=map(lambda k:Path(os.environ[k]),['Y','FZ','AZ'])
Q='R8_b08_lr2e-05'
WT=AZ/'private/selected'/Q/'model-mtp.safetensors'
R8SHA='662eb90fd74764784f0a84e5d3873b9dc71ccb8c3e4578af94bc0722188da3e5'
OLD='7c9c48ea190be2762e4eeffe19f734f93c86cdf0b38c380f10c9c251dd7b6980'
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hs(b):return hashlib.sha256(b).hexdigest()
def ids(t):return hs(array.array('I',t).tobytes())
def sig(x):return hs(json.dumps(x,sort_keys=True,allow_nan=False,default=str).encode())
def atom(p,s):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_name('.'+p.name+str(os.getpid()))
 with tmp.open('w') as f:f.write(s);f.flush();os.fsync(f.fileno())
 tmp.replace(p)
def put(p,obj):atom(p,json.dumps(obj,allow_nan=False,ensure_ascii=False,default=str,sort_keys=True)+'\n')
def table(p,data):
 import io
 a=list(data);s=io.StringIO()
 w=csv.DictWriter(s,list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a);atom(p,s.getvalue())
def out(cmd):return sp.check_output(cmd,text=True).strip()
def md():return {r['key']:r for r in rows(AZ/'fixed/inputs.csv')}
def band(r):return {'speed8':'8K','speed32':'32K'}[r['group']]
def labels():return {(r['key'],int(r['anchor'])):r for r in rows(D/'historical.csv') if r['arm']==Q}
def first(stage):return D/stage
def paths(stage):return sorted((D/stage/'receipts').glob('*.json'))
def sealed(stage,tag):
 p=D/stage/'receipts'/(tag+'.json')
 if not p.is_file():return False
 d=read(p)
 return d['protocol']==sha(D/'protocol.json') and all((D/x).is_file() and sha(D/x)==h for x,h in d['files'].items())
def seal(stage,tag,op,files,**kwargs):
 files={str(Path(p).relative_to(D)):sha(p) for p in files}
 put(D/stage/'receipts'/(tag+'.json'),dict(protocol=sha(D/'protocol.json'),op=op.name,files=files,time=time.time(),**kwargs))
def verify_engine(op,role,ended=False):
 man=read(op/'manifest.json');g=read(op/'graphs.json');e=read(op/'loaded.json');s=read(op/'sidecar.json')
 expected=read(D/'manifest.json')['cards'][role]
 assert ('GPU-'+man['uuid'].removeprefix('GPU-'))==expected and man['gpu']=='NVIDIA GeForce RTX 4090'
 assert (man['route'],man['splits'],man['numeric'],man['sglang'])==('split16',16,'aligned','0.5.19')
 args=man['argv'];get=lambda name:args[args.index('--'+name)+1]
 assert get('tp-size')==get('max-running-requests')==get('speculative-eagle-topk')==get('random-seed')=='1'
 assert get('dtype')=='bfloat16' and get('mamba-ssm-dtype')=='float32' and get('speculative-algorithm')=='NEXTN'
 assert '--disable-radix-cache' in args and get('linear-replayssm-cache-len')=='32'
 assert Path(get('model-path')).samefile(os.environ['P2_TARGET'])
 weight=Path(get('speculative-draft-model-path'))/'model-mtp.safetensors'
 assert weight.samefile(WT) and read(op/'physical.json')['sha']==R8SHA
 assert e['same_embed'] and e['same_head'] and e['dtype']=='torch.bfloat16'
 assert s['q']==Q and len(s['raw'])==403 and not s['not_seen']
 assert sorted(s['translated'])==sorted(read(D/'pre/mappings.json')) and len(set(s['translated']))==18
 assert s['raw']=={k:v[2] for k,v in read(AZ/'results/tensor_hashes.json')[Q].items()}
 stt=read(op/'state.json')
 assert stt['buffers']['temporal']['dtype']=='torch.float32' and stt['buffers']['temporal']['shape'][0]==18
 assert stt['cache_len']==32 and stt['fold_on_commit'] and len(g['states'])==15 and g['splits']==16
 cap=read(op/'draft-route.json')['captures'];assert cap and all(v['dtype']=='torch.bfloat16' and v['split']==16 and v['causal'] for v in cap.values())
 if ended:assert int((op/'exit.rc').read_text())==0
 return g['states']
def trace(d,g):
 assert d['output_sha']==ids(d['ids']) and d['n']==len(d['ids']) and d['decode_n']==d['n']-1 and d['first_n']==1
 assert d['decode_ns']+d['ttft_ns']==d['total_ns'] and d['decode_ns']>0
 n=1
 for r in d['trace']['rounds']:
  k=r['k']
  assert r['before']==n and 0<=r['L']<=k<=15 and r['N']==min(1+r['L'],d['n']-n)
  assert r['graph']==g[str(k)] and r['w']==r['rows']==r['ext_w']==k+1 and r['fold']==1 and r['ext_split']==16 and r['ext_graph']=='p26-16-wall'
  n+=r['N']
 assert n==d['n']
def match(d,key):
 a=read(FZ/'raw/AR'/(key+'.json'))
 assert d['cap']==4096 and d['input_sha']==md()[key]['ling_sha256']==a['input_sha']
 assert a['ids']==d['ids'] and a['finish']==d['finish'] and a['output_sha']==d['output_sha'],key
