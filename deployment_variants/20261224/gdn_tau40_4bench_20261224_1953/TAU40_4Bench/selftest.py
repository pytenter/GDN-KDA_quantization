"""CPU-only fixtures; synthetic receipts are generated in a throwaway directory, never in a run."""
from plan import *
from bridge import render,ENGINE
from score import summarize,report,validate_records,audit_phase
import numpy as np, sys, tempfile, ast, shutil, gzip
def reject(fn):
    try:fn()
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError("bad fixture accepted")
def policy(files):
    env={'__name__':'reference'}
    exec(compile(files['long/policy_reference.py'],'repository_policy_reference.py','exec'),env)
    step=env['step']
    tests=0
    for m in range(1,16):
        for k in range(m,16):
            p=np.r_[np.ones(k),np.zeros(15-k)]
            for a in SD:
                if m==15 or (a in ('NOLOCK40','NOEXT40') and k==m):v=('verify',m)
                elif m==14 or (k<=m+1 and a!='NOLOCK40'):v=('lock',m+1)
                else:v=('recheck',m+1)
                need(step(a,'8K',m,p,p)==(k,)+v,'policy mismatch')
                tests+=1
    for tag,x in json.loads(files['static.txt'])['curves'].items():
        p=x['survival']
        need(all(n/x['n']==v for n,v in zip(x['counts'],p,strict=True)),'static source')
        for m in range(1,15):
            k,act,j=step('STATIC40','8K' if tag=='speed8' else '32K',m,p,p)
            if act!='recheck':break
        need((m,k,act,j)==(4,5,'lock',5),'static depth')
    u=np.float32(.4)
    for v,k in [(np.nextafter(u,np.float32(0)),2),(u,2),(np.nextafter(u,np.float32(1)),15)]:
        need(step('FULL40','8K',2,[v]*15)[0]==k,'tie rule')
    return tests
def fixture(folder0,scope):
    d=folder0/('synthetic-'+scope);p=d/'public';p.mkdir(parents=True)
    put(d/'protocol.json',{'synthetic':True})
    protocol=digest(d/'protocol.json')
    panel={x['unit']:x for x in csvread(PACK/'panel.csv')}
    data=[];packets=[];rounds=[];hashes={}
    for j in csvread(PACK/'jobs.csv'):
        if j['scope']!=scope:continue
        t=j['turn'];u=j['unit'];m=j['model'];a=j['arm'];tag=j['job_id']
        ref=sha((u+m+t).encode());hist=sha((u+m+'1').encode()) if t=='2' else ''
        row=dict(**j,raw_sha=sha(tag.encode()),protocol=protocol,run_id=d.name,fresh='1',ids_equal='1',
                 input_sha256=panel[u]['fingerprint'],input_tokens=panel[u]['length'] or '17',output_sha256=ref,
                 first_tokens='1',decode_tokens='3',output_tokens='4',history_sha256=hist,stop='stop')
        dt={'AR':3.,'STATIC40':2.,'FULL40':1.,'NOLOCK40':1.5,'NOEXT40':1.25}[a]
        row.update(ttft='0.25',seconds=str(dt+.25),decode_seconds=str(dt))
        packets.extend([dict(job_id=tag,packet=1,n=1,offset=.25),dict(job_id=tag,packet=2,n=4,offset=dt+.25)])
        z=dict.fromkeys('rounds proposed accepted decisions verify_count non_emitting depth_hist one_more wall_ns sync_ns switch_ns'.split(),'')
        if a!='AR':
            k=5 if a=='STATIC40' else 3
            ms=list(range(1,k+int(a in ('NOLOCK40','NOEXT40'))))
            z.update(rounds='1',proposed=str(k),accepted='2',decisions=str(len(ms)),verify_count='1',non_emitting='0',
                depth_hist=' '.join(str(int(i==k)) for i in range(1,16)),one_more='0',wall_ns='20',sync_ns='1',switch_ns='2')
            rounds.append(dict(job_id=tag,round=1,before=1,after=4,k=k,accepted=2,width=k+1,graph=1,draft_steps=k-1,
                        decisions=' '.join(map(str,ms)),actions=' '.join(map(str,[-1]*(len(ms)-1)+[k])),one_more=0,wall_ns=20,wait_ns=1,switch_ns=2))
        row.update(z);data.append(row)
    for g in '01':
        fn='gpu'+g+'.csv';put(d/fn,csvbytes([r for r in data if r['gpu']==g]));hashes[fn]=digest(d/fn)
    for name,x in [('packets',packets),('rounds',rounds)]:put(p/(name+'.csv.gz'),gzip.compress(csvbytes(x)))
    put(d/'audit_raw.json',dict(run_id=d.name,physical=len(data),protocol=protocol,sha256=hashes,a1_ok=True,identity_ok=True,timing_ok=True,
                               policy_ok=True,coverage_ok=True,graph_ok=True,counts=dict(packets=len(packets),rounds=len(rounds))))
    reject(lambda:validate_records(data[:-1],scope,d.name,protocol))
    for field,val in [('protocol','old'),('output_sha256','mismatch'),('arm','wrong'),('history_sha256','wrong'),('ids_equal','0'),('seconds','-1')]:
        bad=list(data);bad[-1]={**bad[-1],field:val}
        reject(lambda:validate_records(bad,scope,d.name,protocol))
    return audit_phase(d,scope)
def patchtest(code,source):
    # Parse the build script without importing the GPU stack.
    a={v.name:v for v in ast.parse(code).body if isinstance(v,ast.FunctionDef)}
    with tempfile.TemporaryDirectory() as td:
        w=Path(td);(w/'src').mkdir();(w/'code').mkdir()
        put(w/'code/turn2.py',b'# cpu test\n')
        put(w/'src/online3.py',source)
        env=dict(Path=Path,shutil=shutil,hashlib=hashlib,R=w)
        exec(compile(ast.Module(body=[a[x] for x in ['sha','patch','adapt']],type_ignores=[]),'build.py','exec'),env)
        env['adapt'](w,'9B')
        need(digest(w/'src/online3.py')=='bdd2f2c73fb442fe490cfcb2231e4ebc1d71e9636d79e5eea2f6893b7ecd900b','online result differs')
def main(repo):
    need(__debug__,'Python assertions required')
    files=verify(repo)
    checks=policy(files)
    old=os.environ.get('PREVIOUS')
    for scope in SCOPES:
        src=render(files,scope)
        if old:
            for m in MODELS:patchtest(src['code/build.py'],(Path(old)/'deploy/P2'/m/'src/online3.py').read_bytes())
    with tempfile.TemporaryDirectory() as td:
        rows=fixture(Path(td),'short')+fixture(Path(td),'speed')
        r,e,a,h=summarize(rows,B=128)
        need(all(np.isclose(x['gain_pct'],100 if x['metric']=='decode' else 80) for x in e if x['effect']=='prediction'),'direction')
        need(all(np.isclose(x['gain_pct'],50 if x['metric']=='decode' else 40) for x in a if x['effect']=='stopping'),'aggregation')
        need(all(np.isclose(x['decode_xAR'],3) for x in r if x['arm']=='FULL40'),'paired ratio')
        need(all(x['lo_family']!='' for x in e if x['metric']=='decode' and x['effect'] in ('prediction','stopping')),'family')
        need(report(r,e,a).decode().count('Qwen3.5-')==2,'report')
    print('PASS CPU ONLY | 4160 synthetic requests | 2x2080 | 480 policy states | 20 primary contrasts | pinned private patch checked:',bool(old))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
