import tarfile,os,sys,time,hashlib,shutil,json,subprocess,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sidecar
os.umask(0o077)
p=Path.cwd()
data=Path(os.environ['LING_DATA'])
origin=data/'ops'
target=data/'models'/('Ling-'+p.name)
draft=p/'private/mtp'
rest=p/'private/shards'
lock=(p/'ops/fetch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for d in [target,draft,rest]:d.mkdir(exist_ok=True)
pins=json.loads((origin/'target-download-revisions.json').read_bytes())
spec=json.loads((origin/'source-manifest.json').read_bytes())['target']
expected={v.split()[1][2:]:v.split()[0] for v in Path('ling.source.sha').read_text().splitlines()}
assert len(spec)==len(expected)==42 and all(spec[k]['sha256']==v for k,v in expected.items())
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as fd:
        for chunk in iter(lambda:fd.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def put(t,d):
    if t.exists():assert t.read_bytes()==d
    else:
        a=t.with_suffix(t.suffix+'.tmp');a.write_bytes(d);a.replace(t)
with tarfile.open(origin/'reference-meta.tgz') as f:
    for k in set(expected)-set(pins):
        b=f.extractfile('assets/models/Ling-3.0-tiny/'+k).read()
        assert hashlib.sha256(b).hexdigest()==expected[k];put(target/k,b)
    for k in ['config.json','model.safetensors.index.json']:
        put(draft/k,f.extractfile('stage0-w16-20261203/draft-ling/draft-view/'+k).read())
for k in expected:
    if k not in ('config.json','model.safetensors.index.json') and not (draft/k).is_symlink():(draft/k).symlink_to(target/k)
def download(k):
    path=target/k if int(k[6:11])>=10 else rest/k
    if not path.exists():
        tmp=path.with_suffix('.partial')
        for trial in range(7):
            if tmp.exists() and tmp.stat().st_size>=spec[k]['bytes']:
                if digest(tmp)==expected[k]:break
                tmp.rename(tmp.with_suffix('.rejected'+str(time.time_ns())))
            assert shutil.disk_usage(path.parent).free>spec[k]['bytes']+650*2**20
            rev=pins[k] if trial%2==0 else 'master'
            url='https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny/resolve/'+rev+'/'+k
            rc=subprocess.run(['curl','-fsSL','--connect-timeout','15','--speed-limit','16384','--speed-time','50','--continue-at','-','-o',str(tmp),url]).returncode
            if rc==0 and digest(tmp)==expected[k]:break
            print('retry',k,rc,trial,flush=True);time.sleep(2+trial)
        else:raise ValueError(k)
        tmp.replace(path)
    assert digest(path)==expected[k]
    if path.parent==rest and not (target/k).is_symlink():(target/k).symlink_to(path)
    print('validated',k,flush=True)
def extract():
    sidecar.TARGET=target;sidecar.OUT=p/'private/extract'
    sidecar.main()
    t=sidecar.OUT/'tiny-base-mtp.safetensors'
    assert digest(t)==json.loads((origin/'mtp-reference.json').read_bytes())['sidecar_sha256']=='43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6'
    if not (draft/'model-mtp.safetensors').is_file():os.link(t,draft/'model-mtp.safetensors')
    assert digest(t)==digest(draft/'model-mtp.safetensors')
with ThreadPoolExecutor(max_workers=5) as ex:
    futures=[ex.submit(extract)]+[ex.submit(download,k) for k in sorted(pins)]
    for j in futures:j.result()
for k,v in expected.items():assert digest(target/k)==v
assert len(list(target.iterdir()))==42
put(p/'private/model_paths.json',json.dumps(dict(target=str(target),draft=str(draft))).encode())
print('ready',len(expected),flush=True)
