"""P0-D waits for a verified, hashed archive, a stopped owner, and idle GPUs before any GPU access."""
from pathlib import Path
from contextlib import ExitStack
import sys,subprocess,os,fcntl,json,zipfile,shutil,time,signal
from logic_d import *
os.umask(0o077)
here=Path(__file__).resolve().parents[1]
ops=here/'ops'
parent=Path(os.environ['PARENT']).resolve()
assert parent!=here and parent.is_absolute() and here.name.startswith('gdn_p0_batch_')
assert __debug__
def post(code,**d):
    l=canonical(dict(event=code,ts=time.time(),**d))+b'\n'
    with (ops/'gate.jsonl').open('ab') as fd:fd.write(l)
def lock(path,stack):
    x=stack.enter_context(path.open('a'))
    fcntl.flock(x,fcntl.LOCK_EX|fcntl.LOCK_NB)
def test_owner():
    pid=int((parent/'pid').read_text().strip())
    f=Path('/proc',str(pid),'stat')
    if not f.exists():return False
    try:return f.read_text().split(') ')[1][0] not in ('Z','X')
    except FileNotFoundError:return False
def checks():
    d=read(parent/'run/DONE.json')
    assert d['site']==os.environ['D_SITE'] and d['verified'] is True
    if d['site']=='sh':
        assert d['counts']['qual']==408 and d['counts']['diag']==248 and d['counts']['dev']==1984
        assert d['counts']['test']==1408 and d['sha256']=='e749276c2ad106d94c3b8b4d5217d6087049d7cb640bf428aa836af0ea2831a1'
    else:
        assert d['site']=='local' and d['counts']==dict(dev=256,hqual=60,long=640,qual=120,short=3840)
    f=parent/'run'/d['archive']
    assert f.parent==parent/'run' and sig(f.read_bytes())==d['sha256']
    with zipfile.ZipFile(f) as z:
        assert not z.testzip()
        manifest,=[a for a in z.namelist() if a.endswith('/CHECKSUMS.sha256')]
        for ln in z.read(manifest).decode().splitlines():
            h,name=ln.split('  ',1)
            assert h==sig(z.read(str(Path(manifest).parent/name)))
    return d
def gpu(i,q,mode='gpu'):
    return subprocess.check_output(['nvidia-smi','-i',str(i),'--query-'+mode+'='+q,'--format=csv,noheader,nounits'],text=True).strip()
def site_devices():
    prev=read(parent/'run/protocol.json')['devices']
    if os.environ['D_SITE']=='sh':return prev
    assert os.environ['D_SITE']=='local'
    q=Path(os.environ['D_QUALITY'])
    assert (q/'GENERATION_OK.json').is_file()
    mapping=read(q/'dual.json')['uuids']
    ids=[mapping['9B'],mapping['4B']]
    assert ids[:1]==prev and len(set(ids))==2
    for i,model in enumerate(('9B','4B')):
        z=read(q/'lanes'/model/'private/initial_gpu.json')
        assert z['uuid']==ids[i] and z['gpu']==i
    return ids
def idle(ids):
    for i,uid in enumerate(ids):
        assert gpu(i,'uuid')==uid and gpu(i,'name')=='NVIDIA GeForce RTX 4090'
        if os.environ['D_SITE']=='local':
            from admit_d import eligible
            if not eligible(i,uid):return False
        elif gpu(i,'pid','compute-apps') or int(gpu(i,'memory.used'))>=256:return False
    return True
def main():
    os.chdir(here)
    with ExitStack() as mainstack:
        lock(ops/'owner.lock',mainstack)
        receipt(ops/'gate.pid',str(os.getpid()).encode(),True)
        post('WAIT_P0')
        while True:
            if (parent/'run/DONE.json').exists() and not test_owner():
                d=checks();break
            if not test_owner():post('P0_NEEDS_REVIEW')
            time.sleep(90)
        post('ARCHIVE_VERIFIED')
        ids=site_devices()
        assert len(set(ids))==2
        while not (ops/'armed.sha256').exists():time.sleep(45)
        subprocess.run(['sha256sum','--quiet','-c','ops/armed.sha256'],check=True)
        while True:
            with ExitStack() as stack:
                try:
                    for i in (0,1):lock(Path(f'/tmp/gdn-replay-long-gpu{i}.lock'),stack)
                except BlockingIOError:pass
                else:
                    if idle(ids):
                        post('IDLE')
                        receipt(ops/'released.json',dict(parent_sha256=d['sha256'],counts=d['counts'],verified=True))
                        os.environ['D_GO']='validated'
                        from queue_d import run
                        run()
                        post('EXIT',idle=idle(ids))
                        return
            post('WAIT_EXISTING_SLOTS')
            time.sleep(90)
if __name__=='__main__':main()

