"""Frozen protocol. All numbers and lineages here are independent of new measurements."""
from pathlib import Path
import csv, json, os, hashlib, struct, collections, itertools, math, io
HERE=Path(__file__).resolve().parent
REV='1a8b1a713a327bfa47b5356f184cdaacecff4d1e'
MODELS=('9B','4B')
DEVICE={'9B':0,'4B':1}
OUTPUT_LIMIT=2048
CONTEXT=8192
TASKS=('MT','GSM','HE','8K','32K')
SPEED=TASKS[-2:]
TAU='linearTau11'
FIXED={'9B':dict(zip(TASKS,[3,5,8,5,4])),'4B':dict(zip(TASKS,[3,5,7,5,5]))}
PINS={'9B':'7e36b8b6cdfa27d21170196c86ba734c4af0648349749062892dfae7679d6816','4B':'054a4ec4162978d96052dadd67fe9d8f567bd0cb23ad3068aefe3f34e578a9f1'}
ORIG={'short':'ae050a235f668dd97c6a1ca0cdeb92a24197b441e00f55b0e1a22230090c4822','speed':'db9efac0272f8683e4b516f15040ac800107e181a9853cb6575a24a8065aaee2'}
ENGINE='14e6a7badd0090a9ef9c70ef4d2e93048ef540fb24e682f3bd51ad27d68c9ea1'
DEPTHS=['fixed'+str(i) for i in range(1,16)]
B=50000
def raw(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
def h(b):return hashlib.sha256(b).hexdigest()
def ih(xs):return h(struct.pack('<%dI'%len(xs),*xs))
def sha(f):return h(Path(f).read_bytes())
def rd(f):return json.loads(Path(f).read_bytes())
def rows(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def csvb(items):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader();w.writerows(items)
    return f.getvalue().encode()
def save(p,x,replace=False):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    data=x if isinstance(x,bytes) else raw(x)
    if not replace and p.exists():
        assert p.read_bytes()==data,'changed file '+str(p)
        return
    t=p.with_name(p.name+'.part.%d'%os.getpid());t.write_bytes(data);t.replace(p)
def rank(x):return h(('P0-446|'+x).encode())
def band(k):return 'speed32' if '-speed32-' in k or k=='q32' else 'speed8'
def cap(stage):
    assert stage=='short'
    return OUTPUT_LIMIT
