"""Shared by the queue, the offline audit and the private controller builder."""
from copy import deepcopy
from hashlib import sha256
import json
VALUES=tuple(range(20,61,5))
TAUS={f'T{v:02d}':v/100 for v in VALUES}
ARMS={'AR':'ar',**{a:('linearTau11' if a=='T40' else 'linearTau'+a[1:]+'_11') for a in TAUS}}
SD=list(TAUS)
METHODS=[ARMS[a] for a in SD]
PRICE={ARMS[a]:TAUS[a] for a in SD}
REF='T40'
BANDS=('speed8','speed32')
PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816','4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
REFERENCE='linearTau11'
def signature(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def check(cfg):
    assert cfg['cap']==15
    for g in BANDS:
        assert cfg['methods'][g]==METHODS
        q=cfg['live'][g][REFERENCE]
        assert q['feature']=='F1b' and q['schedule']==list(range(1,15)) and not q['steps']
        assert q['p12_tau']==.4 and not q.get('static')
        for name,t in PRICE.items():
            assert name.startswith('linear') and name.endswith('11')
            assert cfg['live'][g][name]==dict(q,p12_tau=t)
            assert cfg['groups'][g].get('starts',{}).get(name,1)==cfg.get('kmin',{}).get(name,1)==1
            assert name not in cfg['v3'][g]
def configure(original):
    cfg=deepcopy(original)
    for g in BANDS:
        assert original['methods'][g]==['linearTau11','linearStatic11','linear','linno']
        q=original['live'][g][REFERENCE]
        assert q['p12_tau']==.4
        cfg['methods'][g]=METHODS.copy()
        for name,t in PRICE.items():
            assert name==REFERENCE or name not in original['live'][g]
            # Keep the dormant legacy charge table untouched. The deployed FP32 kernel
            # reads p12_tau and computes cumsum(survival - price), as in FULL40.
            cfg['live'][g][name]=dict(deepcopy(q),p12_tau=t)
        assert cfg['live'][g][REFERENCE]==q
    check(cfg)
    return cfg
def cpu_step(p,m,t):
    import numpy as np
    v=np.asarray(p,np.float32)
    assert 1<=m<=15 and v.shape==(15,) and np.isfinite(v).all() and (v[:-1]>=v[1:]).all()
    assert min(v)>=0 and max(v)<=1
    if m==15:return 15,15,False
    k=m+int(np.argmax(np.r_[np.float32(0),np.cumsum(v[m:]-np.float32(t),dtype=np.float32)]))
    return k,(m+1 if k<=m+1 else -1),k==m
