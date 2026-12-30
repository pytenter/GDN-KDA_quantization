"""Frozen protocol. All numbers and lineages here are independent of new measurements."""
from pathlib import Path
import csv, json, os, hashlib, struct, collections, itertools, math, io
HERE=Path(__file__).resolve().parent
REV="8cee6eda6b91598b894d2e509201af7c1daf0707"
MODELS=('9B','4B')
PHYSICAL={'9B':0,'4B':1}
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
PACK=HERE
BANDS={'8K':'speed8','32K':'speed32'}
csvread=rows
digest=sha
sha_bytes=h
# The frozen holdout adapter uses sha(bytes) and digest(path).
def need(ok,msg):
    if not ok: raise ValueError(msg)
def order(key):return h(('446|speed-holdout-446-v1|'+key).encode())
def slot(d,j):return dict(unit=f'ho-{BANDS[d]}-{j:02d}',dataset=d,gpu=str(j%2),stratum='Q'+str(j//8+1))
def fixed(m,d):return 'fixed'+str(FIXED[m][d])
MAIN=['fixed','cap4','cap5','cap8','cap12',TAU,'single104','rawU','raw2','eq7','refit1','refit15','linno','jointOLS','jointNo','joint1']
KS=(3,5,8,12)
COST=['lock','feat','device','read']
PROF=['trace']
NAMES={TAU:'K15', 'linno':'NoOLS'}
def normal(a):return 'fixed' if a.startswith('fixed') else NAMES.get(a,a)
def rid(key,a,r=0):return f'early:{band(key)}:{key}:{a}:{r}.json'
def panels(stage,g):
    if stage=='qual':
        return [dict(unit=u,dataset=d,stratum='qual',gpu=str(g)) for u,d in [('qchain','8K'),('qual-speed32-warm','32K')]]
    base=rows(HERE/'data'/('speed.csv' if stage=='main' else 'dev.csv'))
    by=collections.Counter();chosen=[]
    for x in sorted(base,key=lambda x:rank('cost-pick|'+x['unit'])):
        if int(x['gpu'])!=g:continue
        y=x['dataset'],x['stratum']
        by[y]+=1
        if stage not in ('cost','profile') or by[y]<=2:chosen.append(x)
    return chosen
def schedule(stage,g,model,ar):
    assert stage in ('main','cost','qual','profile','collect')
    jobs=[]
    ix=collections.Counter()
    def put(x,a,r=0):
        jobs.append(dict(model=model,gpu=PHYSICAL[model],shard=g,stage=stage,dataset=x['dataset'],stratum=x['stratum'],key=x['unit'],
                         method=a,rep=r,job_id=f'{model}.{g}.{stage}.{"ar" if ar else "sd"}.{len(jobs):04d}'))
    for x in sorted(panels(stage,g),key=lambda x:rank(stage+model+x['unit'])):
        d=x['dataset']
        if ar:put(x,'ar');continue
        if stage=='collect':put(x,'force15');continue
        if stage in ('main','qual'):
            a=[fixed(model,d) if k=='fixed' else k for k in MAIN]
            shift=(ix[d]+int(rank(d+model+str(g))[:4],16))%16;ix[d]+=1
            for z in [0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8]:put(x,a[(shift+z)%16])
            if stage=='main':continue
        for k in sorted(KS,key=lambda k:rank(x['unit']+str(k))):
            a=sorted(COST,key=lambda a:rank(x['unit']+str(k)+a))
            if stage=='profile':put(x,'trace'+str(k))
            else:
                for arm in a:put(x,arm+str(k))
                if stage=='cost':
                    for arm in reversed(a):put(x,arm+str(k),1)
    return jobs
def phases(stage):
    return [('AR',True),('SD',False)] if stage!='profile' else [('SD',False)]
def tag(stage,g,ar):return stage+('AR' if ar else 'SD')+str(g)
def ref(stage,g):return tag('cost' if stage=='profile' else stage,g,True)
def mode(stage,ar):return 'ar' if ar else {'qual':'p1check','profile':'p1profile'}.get(stage,'m1formal')
def limit(stage):return dict(qual=128,collect=4096,main=4096,cost=512,profile=512)[stage]
def inventory(collect=False):
    for stage in (['collect'] if collect else [])+['qual','main','cost','profile']:
        for m in (['9B'] if stage=='collect' else MODELS):
            for g in (0,1):
                for _,a in phases(stage):
                    yield from schedule(stage,g,m,a)
def history():
    data=[]
    for r in rows(HERE/'data/depth.csv'):
        if r['arm']==TAU and r['dataset'] in SPEED:
            n=int(r['rounds'])
            assert n==sum(int(r['k'+str(j)]) for j in range(1,16))
            data.append(dict(model=r['model'],dataset=r['dataset'],rounds=n,mean_k=r['avg_k'],
                **{'ge'+str(j):100*sum(int(r['k'+str(k)]) for k in range(j,16))/n for j in [8,12,15]}))
    assert len(data)==4
    return data
if __name__=='__main__':
    print(collections.Counter(j['stage'] for j in inventory()))
    print(*history(),sep='\n')
