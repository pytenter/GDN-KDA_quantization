"""Independent standard-library checks of all three panels of artifacts. No PyTorch."""
import csv,hashlib,math,gzip,sys
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
if (here.parent/'data').is_dir():
    root=here.parent
    z=root/'data';o=root/'results'
    if (root/'SHA256SUMS').is_file():
        for line in (root/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
else:
    z=here.parents[2]/'run/gdn_mtp_oracle_lock_20261216'
    o=here.parents[2]/'results/gdn_mtp_oracle_lock_20261216'
if not __debug__:raise RuntimeError('Run without -O')
def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        yield from csv.DictReader(f)
def near(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)
raw=defaultdict(list)
for r in rows(z/'raw-clocks.csv.gz'):
    raw[r['panel'],r['prefix'],int(r['k'])].append((int(r['N']),int(r['wall_ns'])))
q=defaultdict(lambda:[0.,0.,0])
known=set()
for r in rows(z/'counterfactuals.csv.gz'):
    a,g,h,m=r['panel'],r['group'],r['prefix_id'],r['method']
    assert (a,h,m) not in known
    known.add((a,h,m))
    n,k,L=int(r['N']),int(r['k']),int(r['L'])
    assert n==min(L,k)+1 and 1<=k<=15 and 0<=L<=15
    samples=raw[a,h,k]
    assert len(samples)==(3 if a=='V3' else 1) and all(u==n for u,t in samples)
    dt=sum(t for u,t in samples)*1e-9/len(samples)
    near(dt,float(r['base_s']))
    sec=dt+sum(float(r[x]) for x in ['split_s','fee_s','monitor_s'])
    near(sec,float(r['sec']))
    z0=q[a,g,m]
    z0[0]+=n;z0[1]+=sec;z0[2]+=1
assert len(known)==3579*30
for source in ['table1','table4']:
    for r in rows(o/(source+'.csv')):
        n,t,length=q[r['panel'],r['group'],r['method']]
        assert length==int(r['prefixes'])
        near(n/t,float(r['tok_s']))
for source,var in [('table2','loss_share_pct'),('table3','loss_share_pct'),('utility_partition','pct')]:
    sums=defaultdict(float)
    for r in rows(o/(source+'.csv')):sums[r['panel'],r['group']]+=float(r[var] or 0)
    assert len(sums)==4
    for v in sums.values():near(v,100.)
for r in rows(o/'table5.csv'):
    term=lambda m:q[r['panel'],r['group'],m]
    n,t,count=term(r['method'])
    n0,t0,_=term('B0')
    near(n/t,float(r['current']))
    near(n/(t+count*float(r['B0_us_round'])*1e-6),n0/t0)
print('OK. 107370 policy rows checked against width-specific clocks. All five core tables verified.')
for a,g,m in sorted(q):
    if m in ['B0','B3','A2','A3','A9']:
        n,t,count=q[a,g,m]
        print(a,g,m,int(count),f'{n/t:.3f}')
