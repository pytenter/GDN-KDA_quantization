"""Read-only archive adapter. Run from any directory in the local experimental checkout."""
import os, json, csv, gzip, hashlib, sys, platform, subprocess, time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
SRC=Path(__file__).resolve().parent
PORTABLE=(SRC.parent/'data'/'panel.npz').exists()
ROOT=SRC.parent if PORTABLE else SRC.parents[2]
RUN=ROOT/'run'
Z=Path(os.getenv('LOCK_RUN', RUN/'gdn_mtp_oracle_lock_20261216'))
O=Path(os.getenv('LOCK_RESULT', ROOT/'results/gdn_mtp_oracle_lock_20261216'))
U=RUN/'gdn_mtp_utility_v3'
J=RUN/'gdn_mtp_target_feedback_v4'
R=J/'repriced'
E=RUN/'gdn_mtp_cost_aware_extended_20261213T1346Z'/'results/scan-32'
V2=RUN/'gdn_mtp_cost_aware_dual_20261214T0810Z/final_20261215T0142Z/bundle/fit/k15'
PROBE=RUN/'publication_mtp_20261214/current/results/probe-15/costs'
if PORTABLE:
    Z=SRC.parent/'recalculated/data';O=SRC.parent/'recalculated/results'
for p in [Z,O,Z/'logs',Z/'cache',O/'figures']:p.mkdir(exist_ok=True,parents=True)
os.environ.setdefault('MPLCONFIGDIR',str(Z/'mpl'))
sys.path.insert(0,str(U/'src'))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scalar(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=scalar,allow_nan=False)+'\n')
def rows(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return list(csv.DictReader(f))
def write(p,lines):
    lines=list(lines)
    assert lines,p
    with (gzip.open(p,'wt',newline='') if str(p).endswith('.gz') else open(p,'w',newline='')) as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in lines for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(lines)
def arrays(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
protocol=read(SRC/'protocol.json')
G=('speed8','speed32')
cfg={} if PORTABLE else read(U/'fit/final-controller.json')
def rate(n,t):return np.sum(n)/np.sum(t)
def legacy():
    import torch
    torch.set_num_threads(1)
    return torch
def clock(g):return read(SRC.parent/'data'/f'{g}-cost.json') if PORTABLE else read(U/f'results/cost1/costs/{g}.json')
def mean(x):return np.mean(x) if len(x) else None
def qid(g):return g.replace('speed','')+'K'
def xy(x):
    a=np.zeros((len(x),15,8),np.float32)
    a[:,:,[0,1,3,4,6,2]]=x
    return a
def position(z,k):
    for i,t in enumerate(z):
        if t in (248044,248046):return i+1
    return k
