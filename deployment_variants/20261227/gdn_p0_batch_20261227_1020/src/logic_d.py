from pathlib import Path
import os,json,time,hashlib,struct,gzip,collections
def sig(data):return hashlib.sha256(data).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def receipt(f,x,overwrite=False):
    f=Path(f)
    d=canonical(x) if not isinstance(x,bytes) else x
    if f.suffix=='.gz':d=gzip.compress(d,compresslevel=2,mtime=0)
    if f.exists() and not overwrite:
        assert f.read_bytes()==d,('changed',f)
        return
    f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_name(f'.{f.name}.{os.getpid()}.{time.time_ns()}')
    with t.open('xb') as stream:stream.write(d);stream.flush();os.fsync(stream.fileno())
    t.replace(f)
def read(f):
    f=Path(f)
    raw=f.read_bytes()
    obj=json.loads(gzip.decompress(raw) if f.suffix=='.gz' else raw)
    # Numeric histogram keys are serialized in integer order. JSON readers
    # produce strings, so 10..13 sort before 2 on read unless retyped.
    if f.name.startswith('batch') and f.name.endswith('.json.gz') and isinstance(obj,dict) and 'summary' in obj:
        for name in ('schedule','alive','depth'):
            hist=obj['summary'][name]
            assert all(str(int(k))==k and 0<=int(k)<=15 and type(v) is int and v>=0 for k,v in hist.items())
            obj['summary'][name]={int(k):v for k,v in hist.items()}
        # Exact byte-level roundtrip guarantees neither values nor keys were lost.
        assert canonical(obj)==gzip.decompress(raw)
        if obj['protocol']==PRIOR:
            assert inherited()['batches'][str(f.resolve().relative_to(ROOT))]==sig(raw)
        if obj['protocol']==PARENT_ID:
            assert f.resolve().is_relative_to(ROOT/'raw') or f.resolve().is_relative_to(ROOT/'history')
            assert legacy()['batches'][str(f.resolve().relative_to(ROOT))]==sig(raw)
    return obj

ROOT=Path(__file__).resolve().parents[1]
PARENT_ID='06fe6a9697ef66706e0baabce8cd92a75aa50d2f336804002e486c0ec7fde310'
from functools import lru_cache
@lru_cache(None)
def legacy():
    info=json.loads((ROOT/'data/parent_seal.json').read_bytes())
    assert info['protocol']==PARENT_ID and info['source']=='46bc108fa31b703f782cde4694895eff42c2d6256c8add18a42a3a143165e47b'
    return info
PRIOR='8960ffeecdee1b2784397a170fca61688e2fff3e15de17fbffc1d5e852abdb71'
@lru_cache(None)
def inherited():
    m=json.loads((ROOT/'data/prev_seal.json').read_bytes())
    assert m['protocol']==PRIOR and m['engine']=='30b2d911643941db9b05a19be5d53d4294dc231be4f9e08e1546532fcd66b73d'
    return m
def check_block(ok,actual,profile):
    if actual==PRIOR:
        assert profile==sig((ROOT/'ops/protocol.json').read_bytes())
        assert inherited()['blocks'][str(ok.relative_to(ROOT))]==sig(ok.read_bytes())
        return
    if actual==profile:return
    assert actual==PARENT_ID and profile==sig((ROOT/'ops/protocol.json').read_bytes())
    assert legacy()['blocks'][str(ok.relative_to(ROOT))]==sig(ok.read_bytes())
def digest(ids):return sig(struct.pack('<%dI'%len(ids),*ids))
def groups(n,b):
    return [dict(gpu=(i//b)%2,group=i//b,indices=list(range(i,min(i+b,n)))) for i in range(0,n,b)]
def jobs(split,b,gpu,rep):
    if split in ('test','dev'):
        work=[x for x in groups(256 if split=='test' else 104,b) if x['gpu']==gpu]
        if rep==1:work.reverse()
        return work
    if split=='warm':return [dict(gpu=gpu,group=0,indices=list(range(b)))]
    assert split in ('proof','qual','diag')
    # A padded batch of fictitious requests is never used. Exercise reversed order and a real short tail.
    seqs=[list(range(b))] if split=='diag' else [list(range(b)),list(reversed(range(b))),list(range(13,13+max(1,b-1)))]
    return [dict(gpu=gpu,group=i,indices=v) for i,v in enumerate(seqs)]
def check_trace(rec):
    requests=rec['requests'];B=len(requests);N=rec['batch']
    first=[r['first'] for r in requests]
    done=[0]*B
    obs=[0]*B;issued=[0]*B;votes=[0]*B
    assert len(set(r['id'] for r in requests))==B
    for item in requests:
        assert item['stop']=='length' and len(item['tokens'])==rec['limit'] and item['sha']==digest(item['tokens'])
        assert item['first']==1
    packets=rec['packets']; seen={};cut=None
    for i,n,t in packets:
        assert 0<=i<B and 0<n<=rec['limit'] and n>=seen.get(i,0) and 0<t<=rec['wall_ns']
        seen[i]=n
        if cut is None and len(seen)==B:cut=t;early=sum(seen.values())
    assert cut==rec['cut_ns'] and rec['wall_ns']>cut
    assert rec['decode_n']==B*rec['limit']-early and rec['decode_ns']==rec['wall_ns']-cut
    h=collections.Counter();hist=collections.Counter();kh=collections.Counter()
    merges=exposed=mixed=0;useful=0;padq=validq=0;decisions=0;hw=0;wasted=0;prepared=0
    mixed_k=0;issued_k=0;readbacks=0;full=0;sim=0;times=collections.Counter();stall=sw=0
    slots={};s_slots={};prev={}
    for it in rec['rounds']:
        ids=it['indices'];z=len(ids);phys=it['physical'];graph=it['graph_b']
        assert graph==z and it['query_rows']==z*(phys+1)
        assert len(set(ids))==z and 1<=z<=B
        assert len(set(it['slots']))==z and all(x is not None and x>=0 for x in it['slots'])
        assert phys==rec['k'] or (rec['k']=='tau' and phys in [3,7,11,15])
        assert len(it['accepted'])==len(it['before'])==len(it['k'])==len(it['delivered'])==z
        alive=sum(t>0 for t in it['delivered'])
        hist[z]+=1;h[alive]+=1
        hw+=1
        if not alive:wasted+=1
        if alive==B:full+=1
        if alive==N:sim+=1
        if len(set(it['k']))>1:mixed_k+=1
        stall+=it.get('sync_ns',0);sw+=it.get('switch_ns',0)
        if rec['k']=='tau':
            readbacks+=max(it['k'])-1
            assert max(it['k'])==it['proposal_width'] and it['masked']
        assert it['proposal_width']<=phys
        if phys:
            assert it['commit_calls']==1 and it['extend_graph'] and (phys==1 or it['draft_graph'])
        for j,i in enumerate(ids):
            k=it['k'][j];accepted=it['accepted'][j];n=it['delivered'][j]
            assert (1<=k<=phys or k==phys==0) and 0<=accepted<=k and 0<=n<=accepted+1
            assert slots.setdefault(i,it['slots'][j])==it['slots'][j]
            if 'independent_slots' in it:
                assert len(set(it['independent_slots']))==z and min(it['independent_slots'])>=0
                assert s_slots.setdefault(i,it['independent_slots'][j])==it['independent_slots'][j]
            if 'state_slots' in it:
                assert s_slots.setdefault(i,it['state_slots'][j])==it['state_slots'][j]
                assert accepted+1==it['commits'][j]
            validq+=k+1;padq+=phys-k
            issued_k+=k;prepared+=it['proposal_width']-k
            if rec['k']=='tau':
                a=it['judged'][j];decisions+=len(a)
                assert len(a)==k-1 and all(m<=x<=15 for m,x in enumerate(a,1))
                assert all(x>m+1 for m,x in enumerate(a[:-1],1)) and a[-1]<=k
            if n:
                assert it['before'][j]==first[i]+done[i]
                assert n==min(accepted+1,rec['limit']-it['before'][j])
                done[i]+=n;obs[i]+=1;issued[i]+=k;votes[i]+=accepted
                useful+=1;kh[k]+=1
        if 'ring0' in it:
            exposed+=z
            fs=[x[-1] for x in it['ring0']];merges+=sum(fs);mixed+=int(min(fs)!=max(fs))
            for i,start,end in zip(ids,it['ring0'],it['ring1'],strict=True):
                if i in prev:assert start[:2]==prev[i][:2]
                prev[i]=end
        for k,t in it['ms'].items():times[k]+=t
    assert min(obs)>0 and all(t+s==rec['limit'] for t,s in zip(done,first,strict=True)),(done,first)
    for j,r in enumerate(requests):
        if rec['backend']!='A':
            assert r['verify']==obs[j],(r['verify'],obs[j])
        r.update(round_count=obs[j],proposed=issued[j],accepted=votes[j],delivered=done[j],
            request_slot=slots[j],state_slot=s_slots.get(j))
    return dict(decode_n=rec['decode_n'],decode_ns=rec['decode_ns'],wall_ns=rec['wall_ns'],initial=B,nominal=N,
        total_n=B*rec['limit'],emissions=sum(done),active_rounds=useful,hardware_rounds=hw,idle_rounds=wasted,full=full,nominal_full=sim,
        schedule=dict(hist),alive=dict(h),depth=dict(kh),proposed=sum(issued),accepted=sum(votes),graph_rows=validq+padq,
        valid_rows=validq,padding=padq,proposal_padding=prepared,mixed_k=mixed_k,decisions=decisions,readbacks=readbacks,
        sync_ns=stall,switch_ns=sw,checks=exposed,merges=merges,mixed_flush=mixed,times=dict(times),issued=issued_k)
def compare(rec,ref):
    fields=('batch','model','gpu','group','limit','split','rep')
    if rec['protocol']!=ref['protocol']:
        # Only the original same-device A0 with a verified immutable digest may be reused.
        assert rec['protocol'] in (PRIOR,sig((ROOT/'ops/protocol.json').read_bytes()))
        assert ref['protocol'] in (PRIOR,PARENT_ID) and ref['backend']=='A'
        assert ref['model']==('9B' if os.environ['D_SITE']=='sh' else '4B')
        path=ROOT/'raw'/key(ref['model'],ref['batch'],ref['gpu'],ref['split'],'A',0,ref['rep'])/("batch%04d.json.gz"%ref['group'])
        assert canonical(read(path))==canonical(ref)
    assert all(rec[f]==ref[f] for f in fields)
    for a,b in zip(rec['requests'],ref['requests'],strict=True):
        assert a['id']==b['id'] and a['input_sha']==b['input_sha']
        if a['tokens']!=b['tokens'] or a['stop']!=b['stop']:
            j=next((j for j,(u,v) in enumerate(zip(a['tokens'],b['tokens'])) if u!=v),min(len(a['tokens']),len(b['tokens'])))
            return dict(id=a['id'],first=j+1,slot=a.get('request_slot'),group=rec['group'],
                round=next((t for t,r in enumerate(rec['rounds']) if rec['requests'].index(a) in r['indices']
                   and r['before'][r['indices'].index(rec['requests'].index(a))]+r['delivered'][r['indices'].index(rec['requests'].index(a))]>j),None))
def arm(backend,k):return backend+str(k)
def key(model,b,gpu,split,backend,k,rep):
    return f'{model}/b{b:02d}/gpu{gpu}/{split}/{arm(backend,k)}_r{rep}'

