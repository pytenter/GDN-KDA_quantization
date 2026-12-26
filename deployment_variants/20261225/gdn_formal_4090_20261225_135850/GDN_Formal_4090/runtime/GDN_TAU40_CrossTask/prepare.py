import hashlib, io, csv, json, copy
def check(b,msg):
    if not b:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):return sha(p.read_bytes())
def validsha(s):return isinstance(s,str) and len(s)==64 and not set(s)-set('0123456789abcdef')
def tag(s):return sha(('446|'+s).encode())
def dump(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def csvbytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()

MODELS=('9B','4B')
PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816','4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
BANDS={'8K':'speed8','32K':'speed32'}
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
QUEUE=json.loads((ROOT/'queue.json').read_bytes()) if (ROOT/'queue.json').exists() else {}
LIMIT=int(QUEUE.get('limit',1024))
ARMS=('ar','fixed','dv','specpp','svip-tuned','owo','ucbspec','linearTau11','ucb4')
FIXED={'9B':{'MT':3,'GSM':5,'HE':8,'8K':5,'32K':4},'4B':{'MT':3,'GSM':5,'HE':7,'8K':5,'32K':5}}
def name(a):return 'fixed' if a.startswith('fixed') else a
def band(key):return 'speed32' if '-speed32-' in key or key=='q32' else 'speed8'
def key_for(j):return j['unit'] if j['dataset']in BANDS else j['unit']+'-t'+j['turn']
def sd_for(m,g):
 depths=sorted({FIXED[m][t]for t in (['32K'] if g=='speed32' else ['MT','GSM','HE','8K'])})
 return ['fixed'+str(k)for k in depths]+list(ARMS[2:])
def engine_sd(m):return list(dict.fromkeys(sd_for(m,'speed8')+sd_for(m,'speed32')))
def qual_sd(m,g):return sd_for(m,g)
def qual_methods(m):return engine_sd(m)
def configure(m,x):
 cfg=copy.deepcopy(x)
 assert cfg['cap']==15
 for g in BANDS.values():
  q=cfg['live'][g]['linearTau11']
  assert q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps'] and not q.get('static')
  assert 'svip-tuned' in cfg['bounds'][g]
  cfg['methods'][g]=[a for a in sd_for(m,g) if a not in ('owo','ucbspec','ucb4')]
 return cfg
