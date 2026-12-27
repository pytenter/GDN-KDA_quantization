"""Independent check of anonymous P0-D archives. Run in the directory containing rates.csv."""
import csv, json, hashlib, gzip, math, sys
from pathlib import Path
from collections import defaultdict, Counter
def table(fn):
    with (gzip.open(fn,'rt') if fn.endswith('.gz') else open(fn)) as f: return list(csv.DictReader(f))
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
for row in Path('SHA256SUMS').read_text().splitlines():
    h,f=row.split('  ',1)
    assert h==sha(f),f
p=json.loads(Path('panel.json').read_text())['panel']
assert len(p['test'])==256 and len(p['dev'])==104
assert not {x['id'] for x in p['dev']} & {x['id'] for x in p['test']}
g=table('batches.csv.gz')
req=table('requests.csv.gz')
def key(x):return (x['stage'],int(x['B']),x['arm'],int(x['gpu']),int(x['rep']),int(x['group']))
def tot(xs,col):return sum(int(x[col]) for x in xs)
cells=defaultdict(list)
records=defaultdict(list)
ar={}
counts=Counter()
for r in req:
    t,b,a,d,rep,j=key(r)
    if t not in ('dev','test'):continue
    ix=int(r['index'])
    assert (r['source'],r['input_hash'])==(p[t][ix]['id'],p[t][ix]['input_sha256_uint32le'])
    assert d==j%2 and ix//b==j and r['output']=='256' and r['stop']=='length'
    records[key(r)].append(r)
    counts[t,'ar' if a=='A0' else 'sd']+=1
    if a=='A0':
        u=t,b,d,rep,ix
        assert u not in ar
        ar[u]=r['output_hash']
seen=set()
for v in g:
    t,b,a,d,rep,j=key(v)
    if t not in ('dev','test'): continue
    assert key(v) not in seen
    seen.add(key(v))
    xs=records[key(v)]
    assert len(xs)==int(v['initial'])
    assert [int(r['index']) for r in xs]==list(range(j*b,min((j+1)*b,len(p[t]))))
    for r in xs:assert ar[t,b,d,rep,int(r['index'])]==r['output_hash']
    hist={int(k):x for k,x in json.loads(v['depth']).items()}
    assert sum(hist.values())==int(v['active_rounds'])==tot(xs,'rounds')
    assert sum(k*x for k,x in hist.items())==int(v['proposed'])==tot(xs,'proposed')
    assert int(v['accepted'])==tot(xs,'accepted') and int(v['emissions'])==tot(xs,'delivered')
    assert int(v['padding'])+int(v['valid_rows'])==int(v['graph_rows'])
    assert 0<int(v['decode_n'])<=int(v['emissions']) and 0<int(v['decode_ns'])<int(v['wall_ns'])
    if a.endswith('tau'):
        assert min(hist)>=2 and max(hist)<=15 and int(v['decisions'])>0
    else:
        assert set(hist)=={int(a[1:])} and int(v['padding'])==0
    cells[t,b,a].append(v)
assert set(records)==seen
def rate(z,metric):
    n,t=('decode_n','decode_ns') if metric=='decode' else ('total_n','wall_ns')
    return 1e9*tot(z,n)/tot(z,t)
def choose(x,z):
    return [v for v in z if (x['subset']=='all' or v['B']==v['initial']) and (x['card']=='both' or x['card']==v['gpu']) and (x['repeat']=='all' or x['repeat']==v['rep'])]
def near(x,y):
    assert abs(float(x)-y)<0.000501,(x,y)
complete={u for u,z in cells.items() if len(z)==math.ceil(len(p[u[0]])/u[1])*(3 if u[0]=='test' else 1)}
rates=table('rates.csv')
assert {(a['stage'],int(a['B']),a['arm']) for a in rates}==complete
for x in rates:
    xs=choose(x,cells[x['stage'],int(x['B']),x['arm']])
    for m in ['decode','e2e']:near(x[m],rate(xs,m))
    for dest,src in (('k','proposed'),('N','emissions'),('L','accepted')):
        near(x[dest],tot(xs,src)/tot(xs,'active_rounds'))
    near(x['ms'],tot(xs,'decode_ns')/tot(xs,'hardware_rounds')/1e6)
    near(x['active'],tot(xs,'active_rounds')/tot(xs,'hardware_rounds'))
freeze=json.loads(Path('freeze.json').read_text()) if Path('freeze.json').exists() else None
if freeze:
    for b,x in freeze['scan'].items():
        for arm,info in x.items():
            ds={k:rate(cells['dev',int(b),arm+str(k)],'decode') for k in range(1,16) if ('dev',int(b),arm+str(k)) in complete}
            assert info['best']==max(ds,key=ds.get,default=None)
effects=table('effects.csv')
for x in effects:
    b=int(x['B']);s=x['stage'];name=x['contrast']
    if ' ' in name:
        mode,contr=name.split()
        fix={a:a+str(freeze['scan'][str(b)][a]['best'] if mode=='best' else 3) for a in 'RS'}
        arms={'interaction':['Rtau',fix['R'],'Stau',fix['S']],'S-TAU/S-Fixed':['Stau',fix['S']],'R-TAU/R-Fixed':['Rtau',fix['R']],'R-TAU/S-TAU':['Rtau','Stau']}[contr]
    else:arms=name.split('/')
    def pair(rep='all'):
        out=[]
        for i in [0,1]:
            z=[choose(dict(x,card=str(i),repeat=rep),cells[s,b,a]) for a in arms]
            assert all(set((v['rep'],v['group']) for v in z[0])==set((v['rep'],v['group']) for v in h) for h in z[1:])
            a=[rate(h,x['metric']) for h in z]
            out.append((a[0]/a[1])*(a[3]/a[2] if len(a)==4 else 1))
        return 100*(math.sqrt(out[0]*out[1])-1),[100*(t-1) for t in out]
    v,c=pair()
    near(x['delta'],v)
    for i,ci in enumerate(c):near(x['card'+str(i)],ci)
    if s=='test':
        for rep in range(3):near(x['rep'+str(rep+1)],pair(str(rep))[0])
print('Validated',dict(counts),'rates',len(rates),'effects',len(effects),'incomplete cells',sorted(set(cells)-complete))

