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
ARMS=('AR','Fixed','Draft & Verify','SpecDec++','SVIP','S-fast','Utility-V3','TAU40')
def band(key):return 'speed32' if '-speed32-' in key or key=='q32' else 'speed8'
def sd_for(m,g):
    check(m in MODELS and g in BANDS.values(),'model/group')
    return ['fixed4' if (m,g)==('9B','speed32') else 'fixed5','dv','specpp','svip-tuned',
            'svip-h16' if g=='speed8' else 'svip-h24','v3','linearTau11']
def engine_sd(m):
    return list(dict.fromkeys(sd_for(m,'speed8')+sd_for(m,'speed32')))
def configure(m,x):
    cfg=copy.deepcopy(x)
    assert cfg['cap']==15
    for g in BANDS.values():
        q=cfg['live'][g]['linearTau11']
        assert q['feature']=='F1b' and q['p12_tau']==.4 and q['schedule']==list(range(1,15)) and not q['steps'] and not q.get('static')
        assert 'svip-tuned' in cfg['bounds'][g] and 'v3' in cfg['v3'][g]
        assert cfg['bounds'][g][sd_for(m,g)[4]]==(1.6 if g=='speed8' else 2.4)
        cfg['methods'][g]=sd_for(m,g)
    return cfg
