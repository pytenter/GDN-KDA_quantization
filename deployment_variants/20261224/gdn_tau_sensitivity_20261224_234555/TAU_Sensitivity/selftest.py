"""CPU-only fixtures; synthetic receipts are generated in a throwaway directory, never in a run."""
from plan import *
from bridge import render,ENGINE
from score import summarize,validate_records,audit_phase
import numpy as np, sys, tempfile, ast, shutil, gzip
def reject(fn):
    try:fn()
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError("bad fixture accepted")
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
        dt=3. if a=='AR' else 1.+(int(a[1:])-40)**2/2000.
        row.update(ttft='0.25',seconds=str(dt+.25),decode_seconds=str(dt))
        packets.extend([dict(job_id=tag,packet=1,n=1,offset=.25),dict(job_id=tag,packet=2,n=4,offset=dt+.25)])
        z=dict.fromkeys('rounds proposed accepted decisions verify_count non_emitting depth_hist one_more wall_ns sync_ns switch_ns'.split(),'')
        if a!='AR':
            k=3
            ms=[1,2]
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
    for field,val in [('protocol','old'),('output_sha256','mismatch'),('arm','wrong'),('history_sha256','wrong'),('ids_equal','0'),('seconds','-1'),('tau','0.99'),('gpu','2'),('decisions','5'),('depth_hist','1')]:
        bad=list(data);bad[-1]={**bad[-1],field:val}
        reject(lambda:validate_records(bad,scope,d.name,protocol))
    return audit_phase(d,scope)
def patchtest(src,w0,m):
    from tau9_spec import configure
    a={v.name:v for v in ast.parse(src['code/build.py']).body if isinstance(v,ast.FunctionDef)}
    with tempfile.TemporaryDirectory() as td:
        w=Path(td);(w/'src').mkdir();(w/'code').mkdir()
        for fn in ['turn2.py','checkgpu384.py','tau9_spec.py']:put(w/'code'/fn,src['code/'+fn])
        for fn in ['online3.py','live.py','reference.py']:put(w/'src'/fn,(w0/'src'/fn).read_bytes())
        env=dict(Path=Path,shutil=shutil,hashlib=hashlib,R=w)
        exec(compile(ast.Module(body=[a[x] for x in ['sha','patch','adapt']],type_ignores=[]),'build.py','exec'),env)
        env['adapt'](w,m)
        need(digest(w/'src/online3.py')=='5a98eb90de6954f1a679612fd9e19376844300d028aa7021d2a19d47bf6b5e84','unexpected engine output')
def policy():
    from tau9_spec import cpu_step,check,configure,BANDS,REFERENCE,signature
    states=0
    for t in TAUS.values():
        for m in range(1,16):
            for k in range(m,16):
                v=np.r_[np.ones(k),np.zeros(15-k)]
                q=cpu_step(v,m,t)
                need(q==(k,15 if m==15 else m+1 if k<=m+1 else -1,k==m<15),'action grid')
                states+=1
            if m<15:
                f=np.float32(t)
                for p,k in [(f,m),(np.nextafter(f,np.float32(0)),m),(np.nextafter(f,np.float32(1)),15)]:
                    need(cpu_step([p]*15,m,t)[0]==k,'FP32 tie')
                    states+=1
    cfg=dict(cap=15,methods={},groups={},live={},v3={},kmin={})
    for g in BANDS:
        cfg['methods'][g]=[REFERENCE,'linearStatic11','linear','linno']
        cfg['live'][g]={REFERENCE:dict(feature='F1b',steps=[],schedule=list(range(1,15)),p12_tau=.4,heads={'a':[1]})}
        cfg['groups'][g]={};cfg['v3'][g]={}
    h=signature(cfg);copy=configure(cfg)
    need(h==signature(cfg),'source changed')
    copy['live'][BANDS[0]][ARMS['T20']]['p12_tau']=.4
    reject(lambda:check(copy))
    return states
def main():
    from tau9_spec import configure
    from report import outputs
    from xml.etree import ElementTree as ET
    need(__debug__,'assertions required')
    verify()
    old=os.environ.get('PREVIOUS')
    checks=policy()
    for scope in SCOPES:
        src=render(scope)
        if old:
            for m in MODELS:
                w0=Path(old)/'deploy/P2'/m
                need(digest(w0/'frozen.json')==PINS[m] and digest(w0/'src/online3.py')==ENGINE,'wrong r2 source')
                configure(rd(w0/'frozen.json'))
                patchtest(src,w0,m)
    with tempfile.TemporaryDirectory() as td:
        rows=fixture(Path(td),'short')+fixture(Path(td),'speed')
        from anchor import compare
        need(len(compare(rows))==96,'historical checksum coverage')
        ss=summarize(rows,B=256)
        need(all(np.isclose(r['decode_xAR'],3) for r in ss['rates'] if r['arm']=='T40'),'ratio')
        need(all(r['observed_best_tau']=='0.40' and r['loss_040_vs_best_pct']==0 for r in ss['best_observed']),'peak')
        for r in ss['aggregate']+ss['effects']:
            offset=(int(r['arm'][1:])-40)**2/2000.
            x=1. if r['metric']=='decode' else 1.25
            for k in ['gain_vs_040_pct','lo95','hi95']:need(np.isclose(r[k],100*(x/(x+offset)-1)),'gain direction')
        from recheck import independently
        independently(rows,ss)
        out=outputs(ss)
        for mt in ['decode','e2e']:ET.fromstring(out[mt+'.svg'])
        need(out['REPORT.md'].decode().count('### Qwen3.5-')==4,'report')
        need(sum(1 for r in rows if r['arm']=='AR')==96 and len(rows)==960,'sample size')
    print(f'PASS CPU ONLY | 960 synthetic requests | {checks} decision cases | plan, gates, negative tests, paired stats and figures | private sources checked: {bool(old)}')
if __name__=='__main__':main()
