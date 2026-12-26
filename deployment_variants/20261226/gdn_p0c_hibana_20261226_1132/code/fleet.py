"""Private coordinator on the user's existing SSH client, Python 3.10+.
No credentials or host defaults. Uses only configured SSH aliases.
"""
import subprocess,shlex,re,os,tempfile,sys,json,tarfile,io,hashlib,zipfile,concurrent.futures,time,argparse
from pathlib import Path,PurePosixPath
from design import HERE,sha,raw,save,h
os.umask(0o077)
def q(x):return shlex.quote(str(x))
def remote(t,script,blob=None,stream=None):
    args=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',t['host'],'bash -c '+q('set -euo pipefail; umask 077; '+script)]
    p=subprocess.run(args,input=(blob or b''),stdout=stream if stream else subprocess.PIPE,check=True)
    return None if stream else p.stdout
def path(x):
    assert isinstance(x,str) and re.fullmatch(r'/[a-zA-Z0-9_./+-]+',x) and '..' not in PurePosixPath(x).parts and x!='/'
    return x
def validate(conf):
    assert 'REPLACE' not in json.dumps(conf) and set(conf)=={'local','sh'} and conf['sh']['host']!=conf['local']['host']
    for t in conf.values():
        assert re.fullmatch('[a-zA-Z0-9_][a-zA-Z0-9_.-]*',t['host'])
        for name in ('home','previous','origin'):path(t[name])
        assert len(PurePosixPath(t['home']).parts)>=3
        assert not PurePosixPath(t['home']).is_relative_to(t['previous'])
        if t.get('formal'):path(t['formal'])
        for k,v in t.get('env',{}).items():
            assert k in ('CC','CXX','CUDAHOSTCXX','NVCC_PREPEND_FLAGS','P0_PORT','GDN_COMPACT') and isinstance(v,str) and '\n' not in v
    path(conf['sh']['formal'])
def payload():
    b=io.BytesIO()
    with tarfile.open(mode='w:gz',fileobj=b) as tar:
        for f in ['CHECKSUMS.sha256']+[x.split('  ',1)[1] for x in (HERE/'CHECKSUMS.sha256').read_text().splitlines()]:
            assert not Path(f).is_absolute() and '..' not in Path(f).parts
            tar.add(HERE/f,arcname=f,recursive=False)
    return b.getvalue()
def init(t):
    d=t['home']
    remote(t,f'test -d {q(t["previous"])}; test -f {q(t["origin"]+"/base.sh")}; mkdir -p {q(str(PurePosixPath(d).parent))}; mkdir {q(d)}; cd {q(d)}; mkdir code; cd code; tar -xzf -; sha256sum -c --quiet CHECKSUMS.sha256',payload())
def inputs(conf):
    t=conf['sh'];r=conf['local']
    if r.get('formal'):return None
    # Relay directly through a private pipe/buffer on the coordinator, never a public service.
    cmd='cd '+q(t['home'])+'; python3 -B code/panel.py '+q(t['formal'])+' ./input.gz'
    a=remote(t,cmd).decode().strip().splitlines()[-1]
    assert re.fullmatch('PANEL_SHA=[0-9a-f]{64}',a)
    sig=a.split('=')[1]
    val=remote(t,'cd '+q(t['home'])+'; cat input.gz')
    assert h(val)==sig
    remote(r,'cd '+q(r['home'])+'; set -C; cat > input.gz; test "$(sha256sum input.gz|cut -d" " -f1)" = '+q(sig),val)
    return sig
def prepare(t,site,sig):
    d=t['home']
    env=dict(PREVIOUS=t['previous'],CT_ORIGIN=t['origin'],PANEL=t.get('formal') or d+'/input.gz',RUN=d+'/run',**t.get('env',{}))
    if site=='local' and sig:env['PANEL_SHA']=sig
    settings=''.join('export '+k+'='+q(v)+'\n'for k,v in env.items())
    script='cd '+q(d)+'/code; set -C; cat > ../private-env.sh; source ../private-env.sh; sha256sum --quiet -c CHECKSUMS.sha256; bash start.sh '+site+' --prepare > ../prepare.log 2>&1'
    remote(t,script,settings.encode())
    print(site,'prepared',flush=True)
def launch(t,site):
    cmd=f'''cd {q(t['home'])}
test ! -e run/DONE.json
if test -s pid && kill -0 "$(cat pid)" 2>/dev/null; then echo active;exit 0;fi
test -s run/protocol.json
source private-env.sh
cd code
sha256sum --quiet -c CHECKSUMS.sha256
nohup setsid bash start.sh {site} --resume </dev/null >>../driver.log 2>&1 &
pid=$!
echo "$pid" > ../pid
sleep 2
kill -0 "$pid" || test -s ../run/DONE.json
echo "started $pid"'''
    print(site,remote(t,cmd).decode().strip(),flush=True)
def monitor(t,site):
    cmd=f'''cd {q(t['home'])}
python3 -B code/status.py "$PWD/run"
if test -s run/DONE.json; then echo COMPLETE
elif test -f pid && kill -0 "$(cat pid)" 2>/dev/null; then echo RUNNING
else echo STOPPED; fi'''
    info=remote(t,cmd).decode().strip()
    print(site,info,flush=True)
    return info.splitlines()[-1]
def collect(t,site,dst):
    path0=q(t['home'])+'/run';pub='P0_'+site+'_results'
    done=json.loads(remote(t,'cd '+path0+'; cat DONE.json').decode().strip().splitlines()[-1])
    assert done['verified'] and done['site']==site and done['archive']==pub+'.zip'
    dst.mkdir(parents=True,exist_ok=True)
    f=dst/(pub+'.zip')
    if not f.exists():
        tmp=f.with_suffix('.part')
        with tmp.open('wb') as stream:remote(t,'cd '+path0+'; cat '+pub+'.zip',stream=stream)
        assert sha(tmp)==done['sha256'];tmp.rename(f)
    assert sha(f)==done['sha256']
    with zipfile.ZipFile(f) as z:
        assert not z.testzip()
        names=z.namelist()
        assert len(names)==len(set(names))
        assert all(v.startswith(pub+'/') and '..' not in PurePosixPath(v).parts and '\\' not in v for v in names)
        with tempfile.TemporaryDirectory() as tmp:
            z.extractall(tmp)
            w=Path(tmp)/pub
            for p in [Path('recompute.py'),Path('design.py'),*(x.relative_to(HERE) for x in (HERE/'data').glob('*.csv'))]:assert sha(w/p)==sha(HERE/p)
            # Run the trusted local copies. Do not execute extra files from the remote archive.
            assert all(x.suffix in {'.md','.csv','.json','.tex','.gz','.sha256'} or x.name in {'recompute.py','design.py'} for x in w.rglob('*') if x.is_file())
            assert sha(w/'REPORT.md')==done['report'] and json.loads((w/'run.json').read_bytes())['package']==sha(HERE/'CHECKSUMS.sha256')
            for line in (w/'CHECKSUMS.sha256').read_text().splitlines():
                checksum,rel=line.split('  ',1)
                assert not Path(rel).is_absolute() and '..' not in Path(rel).parts and sha(w/rel)==checksum
            subprocess.run([sys.executable,'-B','recompute.py'],cwd=w,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
            for k in ['REPORT.md','paper.tex','comparisons.csv','rates.csv','run.json','stages.csv','scan.csv','calibration.csv','per_card.csv','by_repeat.csv']:
                if (w/k).exists():save(dst/pub/k,(w/k).read_bytes())
    print(site,'verified',f,done['sha256'],flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('config',type=Path);a.add_argument('action',choices=['prepare','launch','run','status','collect','watch','resume'])
    a.add_argument('--only',choices=['local','sh']);a.add_argument('--out',type=Path,default=Path('verified'))
    opt=a.parse_args();assert __debug__ and sys.version_info>=(3,10)
    conf=json.loads(opt.config.read_bytes());validate(conf)
    for line in (HERE/'CHECKSUMS.sha256').read_text().splitlines():
        hh,name=line.split('  ',1);assert sha(HERE/name)==hh,name
    sites=[opt.only] if opt.only else ['sh','local']
    def both(fn):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(fn,conf[s],s) for s in sites]
            return [f.result() for f in jobs]
    if opt.action in ['prepare','run']:
        assert not opt.only or opt.only=='sh' or conf['local'].get('formal'),'Use separate panel for isolated local staging'
        both(lambda t,s:init(t))
        sig=inputs(conf) if not opt.only else None
        both(lambda t,s:prepare(t,s,sig))
    if opt.action in ['launch','run','resume']:both(launch)
    if opt.action=='status':both(monitor)
    if opt.action in ['watch','run']:
        while True:
            state=both(monitor)
            if 'STOPPED' in state:raise SystemExit('Stopped before verification. Inspect driver.log and run/logs. Other host continues.')
            if set(state)=={'COMPLETE'}:break
            time.sleep(180)
    if opt.action in ['watch','collect','run']:both(lambda t,s:collect(t,s,opt.out))
if __name__=='__main__':main()
