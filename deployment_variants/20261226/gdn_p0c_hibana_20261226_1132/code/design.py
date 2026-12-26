"""Frozen protocol. All numbers and lineages here are independent of new measurements."""
from pathlib import Path
import csv, json, os, hashlib, struct, collections, itertools, math, io
HERE=Path(__file__).resolve().parent
REV='1a8b1a713a327bfa47b5356f184cdaacecff4d1e'
MODELS=('9B','4B')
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
def gpus(site):
    assert site in ('sh','local')
    return [0,1] if site=='sh' else [0]
def scope(site):
    return ('qual','diag','dev','test') if site=='sh' else ('qual','dev','hqual','short','long')
def panel(site,stage,i,m):
    assert i in gpus(site)
    if stage in ('qual','hqual'):
        return [dict(key=u,unit=u,dataset='32K' if band(u)=='speed32' else '8K',stratum='qual',turn=1)
                for u in ('qchain','qzero','qmix','q32','qual-speed8-warm','qual-speed32-warm')]
    short=stage=='short'
    file='dev' if stage in ('dev','diag') else ('short' if short else 'speed')
    src=rows(HERE/'data'/(file+'.csv'))
    if site=='sh':src=[r for r in src if int(r['gpu'])==i]
    if file=='dev' and (site=='local' or stage=='diag'):
        # LOCAL: one of each source GPU x entropy per length. SH diag: one per card x length.
        pick={}
        for x in sorted(src,key=lambda r:rank('small'+r['unit'])):
            key=(x['dataset'],x['gpu'],x['stratum'] if site=='local' else '')
            pick.setdefault(key,x)
        src=list(pick.values())
    out=[]
    for x in sorted(src,key=lambda r:rank(m+'|'+stage+'|'+r['unit'])):
        d=x['dataset'];u=x['unit']
        for t in ([1,2] if d=='MT' else [1]):
            out.append(dict(key=u+('-t'+str(t) if short else ''),unit=u,turn=t,dataset=d,
                            stratum=x['category'] if short else x['stratum']))
    assert len(out)==dict(diag=2,dev=16 if site=='sh' else 8,test=32,long=64,short=384)[stage]
    return out
def cap(stage):return dict(qual=128,hqual=128,dev=4096,diag=256,test=4096,short=1024,long=4096)[stage]
def blocks(site,stage,m,i,freeze=None):
    group=panel(site,stage,i,m)
    code=stage+m+str(i)
    ar=code+'A'
    def batch(b,rep):
        tag=code+b+str(rep) if b!='A' else ar
        jobs=[];idx=collections.Counter()
        for x in group:
            d=x['dataset'];j=idx[d];idx[d]+=1
            if b=='A':seq=['ar']
            elif stage=='qual':
                seq=(DEPTHS if x['key'] in ('qchain','qual-speed32-warm') else ['fixed1','fixed5','fixed15'])+[TAU]
                if site=='local':seq+=['svip-tuned']
            elif stage=='hqual':seq=['hibana',TAU,'svip-tuned','fixed'+str(FIXED[m][d])]
            elif stage in ('dev','diag'):
                # Identical permutations on both backends, complementary offsets across cards.
                first=(j+8*i)%15
                seq=[DEPTHS[(first+v)%15] for v in [0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7]]
                if j%2:seq=seq[::-1]
            elif stage=='test':
                k=freeze[m][d][b]
                seq=list(dict.fromkeys(['fixed'+str(k),TAU,'fixed5']))
                off=j%len(seq)
                seq=seq[off:]+seq[:off]
                if rep:seq=seq[::-1]
            else:
                arms=['fixed'+str(FIXED[m][d]),'svip-tuned','hibana',TAU]
                seq=[arms[(j+v)%4] for v in (0,1,3,2)]
            for pos,a in enumerate(seq):
                jobs.append(dict(**x,model=m,gpu=i,stage=stage,backend=b,repeat=rep,method=a,order=pos,
                    limit=cap(stage),tag=tag,job_id=tag+'-'+str(len(jobs))))
        return dict(tag=tag,ar=ar,model=m,gpu=i,stage=stage,backend=b,rep=rep,jobs=jobs)
    yield batch('A',0)
    if site=='local':yield batch('R',0)
    else:
        for r in range(2 if stage=='test' else 1):
            order='SR' if (r+i+MODELS.index(m))%2==0 else 'RS'
            for b in order:yield batch(b,r)
def grid(site,stage,freeze=None):
    return [b for i in gpus(site) for m in MODELS for b in blocks(site,stage,m,i,freeze)]
def calibrate(site,data):
    """All tuning uses dev timings only. Equal card weight for each backend."""
    sums=collections.defaultdict(lambda:[0,0.,0])
    for x in data:
        if x['stage']!='dev' or x['backend']=='A':continue
        z=sums[x['model'],x['dataset'],x['backend'],int(x['gpu']),int(x['method'][5:])]
        z[0]+=int(x['decode_tokens']);z[1]+=float(x['decode_seconds']);z[2]+=int(x['rounds'])
    out={}
    for m in MODELS:
        vals=[];out[m]={}
        for d in SPEED:
            out[m][d]={}
            for b in ('SR' if site=='sh' else 'R'):
                times=[];score=[]
                for k in range(1,16):
                    part=[sums[m,d,b,i,k] for i in gpus(site)]
                    assert all(n>0 and s>0 and r>0 for n,s,r in part)
                    score.append(sum(math.log(n/s) for n,s,r in part)/len(part))
                    times.append(sum(s/r for n,s,r in part)/len(part))
                out[m][d][b]=1+max(range(15),key=score.__getitem__)
                vals.append(sum(j*(times[j]/times[0]-1) for j in range(1,15))/1015)
        if site=='local':
            c=sum(vals)/len(vals)
            assert 0<c<1,('invalid slope',m,c)
            out[m]={'c':c,'slopes':vals,'q0':.75,'alpha':.2,'fixed':FIXED[m]}
    return out
