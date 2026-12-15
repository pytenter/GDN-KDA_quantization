"""Independent standard-library integrity, prompt isolation, device crossover and rate check.
Usage in the experiment directory: python3 -B src/verifyLocalS.py dev test
"""
from pathlib import Path
import sys,hashlib,struct,math,csv,json,itertools
from collections import Counter,defaultdict
from functools import lru_cache
if not __debug__:raise RuntimeError("Checks require Python without -O")
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def encode(x):return sha(struct.pack('<%dI'%len(x),*x))
def rows(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(Path(p).read_text())
@lru_cache(None)
def proofs(root):
    a=load(root/'verified.json')
    assert a['passed'] and a['controller']==digest(root/'controller.json')
    assert a['manifest']==digest(root/'manifest.json')
    m=load(root/'manifest.json')
    assert m['gpu_uuid']==cards[a['device']] and m['controller']==a['controller']
    assert m['cap']==4096 and m['natural_stop'] and m['ring']==32
    return a
cards=[r[' uuid'].strip() for r in rows('ops/hardware.csv')]
assert len(set(cards))==2
meta=load('panel2/metadata.json')
for attr in ['sha','text','id']:
    parts=defaultdict(set)
    for v in meta.values():parts[v['role']].add(v[attr])
    for role,other in itertools.combinations(parts,2):
        assert not parts[role]&parts[other],(role,other,attr)
for f,h in load('panel2/seal.json').items():assert digest('panel2/'+f)==h
inputs=load('panel2/input-tokens.json')
print('manifest',Counter(x['role'] for x in meta.values()))
for phase in sys.argv[1:]:
    assert phase in ('dev','test')
    folder=Path('report')/phase
    audit=load(folder/'audit.json')
    total=768 if phase=='dev' else load('fit/freeze.json')['expected']
    methods=12 if phase=='dev' else 13
    reps=2 if phase=='dev' else 3
    rr=rows(folder/'requests.csv')
    assert len(rr)==total==audit['unique']==audit['requests']
    agg=defaultdict(list);same=defaultdict(dict);uniq=set()
    for q in rr:
        k=q['key'];r=int(q['repeat']);m=q['method'];gpu=int(q['device'])
        assert meta[k]['role']==phase and meta[k]['group']==q['group']
        assert meta[k]['sha']==q['input_sha256']==encode(inputs[k]['input_ids'])
        assert q['gpu_uuid']==cards[gpu] and (meta[k]['idx']+r)%2==gpu
        f=Path(q['file']);p=proofs(f.parent.parent)
        assert p['device']==gpu and p['receipts'][f.stem]==digest(f)
        a=load(f)
        assert a['rid']==q['rid'] and a['key']==k and a['repeat']==r
        assert a['output_sha256']==q['output_sha256']==encode(a['ids'])
        assert len(a['ids'])==a['output_tokens']==int(q['output_tokens'])
        if m!='ar':assert digest(f.parent.parent/'rounds'/f.name)==a['rounds_sha256']
        if phase=='test':assert p['controller']==audit['controller']
        assert a['input_sha256']==q['input_sha256']
        assert a['output_tokens']-a['first_tokens']==a['decode_tokens']==int(q['decode_tokens'])
        assert math.isclose(a['seconds']-a['ttft'],a['decode_seconds'],abs_tol=1e-5)
        assert a['finish']['type']==q['finish'] and q['finish'] in ('stop','length')
        if q['finish']=='length':assert len(a['ids'])==4096
        assert (k,m,r) not in uniq;uniq.add((k,m,r))
        same[k,r][m]=gpu
        agg[q['group'],m].append(a)
    for k,r in same:
        assert set(range(reps))=={j for key,j in same if key==k}
        assert len(same[k,r])==methods and len(set(same[k,r].values()))==1
    points=rows(folder/'T1.csv')
    assert len(points)==len(agg)==2*methods
    for z in points:
        use=agg[z['group'],z['method']]
        assert len(use)==int(z['n'])==reps*audit['prompts'][z['group']]
        for metric,n,t in [('tok_s','decode_tokens','decode_seconds'),('end_tok_s','output_tokens','seconds')]:
            rate=sum(v[n] for v in use)/math.fsum(v[t] for v in use)
            assert math.isclose(float(z[metric]),rate,rel_tol=1e-8)
    print(phase,'PASS',len(uniq),'requests',len(agg),'cells',len(same),'paired prompt-repeat blocks')

