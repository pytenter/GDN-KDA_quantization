"""Serial phases, paired GPU lanes, fail closed on missing receipts."""
import array,fcntl,hashlib,json,os,subprocess,sys,time,shutil
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
lock=open('queue.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.loads(P(p).read_text())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def ev(kind,**kw):
    s=json.dumps(dict(event=kind,utc=time.time(),**kw))
    with open('events.jsonl','a') as w:w.write(s+'\n')
    print(s,flush=True)
def preflight():
    for l in P('freeze.sha256').read_text().splitlines():
        h,k=l.split()
        assert sha(k)==h,k
    for k,h in read('sources.json').items():assert sha(P('src')/k)==h,k
    assert shutil.disk_usage('.').free>2*2**30
def audit(name):
    root=P('out')/name
    c=read(root/'complete.json');m=read(root/'manifest.json')
    assert c['passed'] and m['schedule']==name and m['ring']==32 and m['kmax']==15
    raw=read(root/'physical.json')
    assert raw['buffers']['temporal']['dtype']=='torch.float32' and raw['ring_length']==32
    result={}
    for file in (root/'requests').glob('*.json'):
        r=read(file)
        assert r['output_sha256']==hashlib.sha256(array.array('I',r['ids']).tobytes()).hexdigest()
        assert r['output_tokens']==len(r['ids']) and r['first_tokens']>0
        if r['method']!='ar':
            assert r['rounds_sha256']==sha(root/'rounds'/file.name)
        k=(r['key'],r['method'])
        assert k not in result
        result[k]=(r['output_sha256'],len(r['ids']),r['finish'])
    assert len(result)==c['requests'] and set(result)=={(q['key'],method) for q in m['cases'] for method in m['per_group'][q['group']]}
    cross=list((root/'cross').glob('*.json'))
    typ=name.split('-')[0]
    expected=dict(smoke=30,main=81,swap=81,cost=120,highref=18)
    if typ in expected or typ=='div':
        assert cross,name
        for f in cross:
            t=read(f)
            assert t['finished'] and t['epoch']==name and (t['key'],t['source']) in result
            if typ in expected:assert len(t['rows'])==expected[typ]
    if typ=='qualify':assert read(root/'native-vs-segmented.json')['passed']
    ev('checked',name=name,n=len(result),blocks=len(cross))
    return result
def launch(stage,rep):
    preflight()
    active={}
    for d in [0,1]:
        name=f'{stage}-{d}-{rep}'
        if (P('out')/name/'complete.json').exists():continue
        if stage=='qualify':raise RuntimeError(name)
        cmd=['bash','run.sh',str(d),stage,str(rep)]
        ev('launch',name=name,cmd=cmd)
        p=subprocess.Popen(cmd)
        active[name]=p
    rc={}
    while active:
        for name,p in list(active.items()):
            if p.poll() is not None:
                rc[name]=p.returncode
                ev('exit',name=name,rc=p.returncode)
                del active[name]
        if active:time.sleep(3)
    if any(rc.values()):raise RuntimeError(rc)
    data={}
    for d in [0,1]:
        r=audit(f'{stage}-{d}-{rep}')
        if stage=="qualify":r={(d,*key):v for key,v in r.items()}
        assert not (set(r)&set(data))
        data.update(r)
    return data
def go():
    while not all(P('q%d.rc'%d).exists() for d in [0,1]):time.sleep(3)
    assert all(P('q%d.rc'%d).read_text().strip()=='0' for d in [0,1])
    for ph,r in [('qualify',0),('smoke',0),('div',0),('off',0),('main',0),('swap',1),('cost',0),('hi',0),('hi',1),('ar',0),('highref',0),('gp',0),('gpar',0)]:
        if ph=='hi' and not P('pilot-exposure.json').exists():
            P('pilot-exposure.json').write_text(json.dumps(dict(utc=time.time(),pilot=sha('high/new-test.json'))))
        if ph in ('gp','gpar') and not P('quality-locked.json').exists():P('quality-locked.json').write_text(json.dumps(dict(utc=time.time(),panel=sha('gp/new-test.json'))))
        rec=launch(ph,r)
        if ph=='off':old=rec
        if ph=='hi' and not r:pilot=rec
        if ph in ('main','swap','cost','highref'):
            ref=pilot if ph=='highref' else old
            bad=[k for k,v in rec.items() if v!=ref[k]]
            ev('on_off',phase=ph,count=len(rec),mismatch=bad)
            assert not bad,bad
    ev('queue_complete')
if __name__=='__main__':
    try:go()
    except BaseException as e:
        ev('exception',reason=repr(e));raise
